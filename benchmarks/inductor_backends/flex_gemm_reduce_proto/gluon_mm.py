"""Gluon bf16 GEMM schedules on gfx950 vs hipBLASLt and the Triton mm kernel.

Kernels (256x256x64 tile, 8 warps, 2-slot LDS ring, direct-to-LDS loads):
  basic : full-tile double buffer, same structure Triton's pipeliner emits.
  hti   : FlyDSL-style half-tile interleave. 2x2 quadrant accumulators; the
          next tile's A/B halves are issued between quadrant MFMA blocks.
  hti_pp: hti with gl.amd.warp_pipeline_stage load/compute stages (two warp
          groups offset by one stage, s_setprio on the compute stage).
  hti_ppw: hti_pp with one async group per half tile, each waited on one
          stage ahead of its reader instead of all four once per iteration.

python gluon_mm.py [--kernels basic,hti,hti_pp] [--shapes 0,1,2] [--layouts NN,NT]
"""

import argparse
import functools
import itertools
import json
import statistics

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.testing import do_bench

import torch


SHAPES = ((4096, 4096, 4096), (8192, 8192, 2048), (16384, 3072, 1024))
WARPS_PER_CTA = {8: [2, 4], 4: [2, 2]}


def mfma_layouts(num_warps):
    mfma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=WARPS_PER_CTA[num_warps],
    )
    return mfma, gl.DotOperandLayout(0, mfma, 8), gl.DotOperandLayout(1, mfma, 8)


def shared_layout(dot, shape, k_contig):
    return gl.amd.cdna4.compute_efficient_padded_shared_layout(
        dot, shape, gl.bfloat16, is_k_contig=k_contig
    )


def load_layout(smem, shape, num_warps):
    # Direct-to-LDS writes 16B per lane to consecutive LDS addresses, so the
    # global-load layout has to walk the shared layout's offset order:
    # 8 elements per lane, then 64 lanes, then the warps, then repeats.
    bases = [list(b) for b in smem.offset_bases]
    n_lane, n_warp = 6, num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=bases[:3] + bases[3 + n_lane + n_warp :],
        lane_bases=bases[3 : 3 + n_lane],
        warp_bases=bases[3 + n_lane : 3 + n_lane + n_warp],
        block_bases=[],
        shape=list(shape),
    )


@gluon.jit
def _tile_ids(
    M,
    N,
    BM: gl.constexpr,
    BN: gl.constexpr,
    GROUP_M: gl.constexpr,
    REMAP_XCD: gl.constexpr,
):
    pid = gl.program_id(0)
    num_pid_m = gl.cdiv(M, BM)
    num_pid_n = gl.cdiv(N, BN)
    if REMAP_XCD:
        pids_per_xcd = (num_pid_m * num_pid_n) // 8
        pid = (pid % 8) * pids_per_xcd + pid // 8
    width = GROUP_M * num_pid_n
    first_m = (pid // width) * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % group_size
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@gluon.jit
def _offsets(stride_r, stride_c, R: gl.constexpr, C: gl.constexpr, L: gl.constexpr):
    r = gl.arange(0, R, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, C, layout=gl.SliceLayout(0, L))
    return r[:, None] * stride_r + c[None, :] * stride_c


@gluon.jit
def gl_mm_basic(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    GROUP_M: gl.constexpr,
    REMAP_XCD: gl.constexpr,
    SH_A: gl.constexpr,
    SH_B: gl.constexpr,
    LD_A: gl.constexpr,
    LD_B: gl.constexpr,
    D_A: gl.constexpr,
    D_B: gl.constexpr,
    ACC: gl.constexpr,
):
    pid_m, pid_n = _tile_ids(M, N, BM, BN, GROUP_M, REMAP_XCD)
    a_base = A + pid_m * BM * stride_am
    b_base = B + pid_n * BN * stride_bn
    a_offs = _offsets(stride_am, stride_ak, BM, BK, LD_A)
    b_offs = _offsets(stride_bk, stride_bn, BK, BN, LD_B)
    a_buf = gl.allocate_shared_memory(A.dtype.element_ty, [2, BM, BK], SH_A)
    b_buf = gl.allocate_shared_memory(B.dtype.element_ty, [2, BK, BN], SH_B)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(a_buf.index(0), a_base, a_offs)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(b_buf.index(0), b_base, b_offs)
    gl.amd.cdna4.async_copy.commit_group()
    acc = gl.zeros((BM, BN), gl.float32, ACC)
    n_iter = K // BK
    for i in range(n_iter - 1):
        cur = i % 2
        a_offs += BK * stride_ak
        b_offs += BK * stride_bk
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a_buf.index(1 - cur), a_base, a_offs
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            b_buf.index(1 - cur), b_base, b_offs
        )
        gl.amd.cdna4.async_copy.commit_group()
        a = a_buf.index(cur).load(D_A)
        b = b_buf.index(cur).load(D_B)
        acc = gl.amd.cdna4.mfma(a, b, acc)
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    last = (n_iter - 1) % 2
    acc = gl.amd.cdna4.mfma(
        a_buf.index(last).load(D_A), b_buf.index(last).load(D_B), acc
    )
    offs = _offsets(stride_cm, stride_cn, BM, BN, ACC)
    gl.store(
        C + pid_m * BM * stride_cm + pid_n * BN * stride_cn + offs,
        acc.to(C.dtype.element_ty),
    )


@gluon.jit
def _hti_iter(
    a0_buf,
    a1_buf,
    b0_buf,
    b1_buf,
    cur,
    nxt,
    a0_base,
    a1_base,
    b0_base,
    b1_base,
    a_offs,
    b_offs,
    c00,
    c01,
    c10,
    c11,
    D_A: gl.constexpr,
    D_B: gl.constexpr,
    PREFETCH: gl.constexpr,
    CD: gl.constexpr,
):
    # Quadrant order c00 -> c01 -> c11 -> c10 reuses one operand per step;
    # each next-tile half is issued once its LDS slot's last reader is done.
    a0 = a0_buf.index(cur).load(D_A)
    b0 = b0_buf.index(cur).load(D_B)
    if PREFETCH:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a0_buf.index(nxt), a0_base, a_offs
        )
    c00 = gl.amd.cdna4.mfma(a0, b0, c00, cd_regclass=CD)
    b1 = b1_buf.index(cur).load(D_B)
    if PREFETCH:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            b0_buf.index(nxt), b0_base, b_offs
        )
    c01 = gl.amd.cdna4.mfma(a0, b1, c01, cd_regclass=CD)
    a1 = a1_buf.index(cur).load(D_A)
    if PREFETCH:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            b1_buf.index(nxt), b1_base, b_offs
        )
    c11 = gl.amd.cdna4.mfma(a1, b1, c11, cd_regclass=CD)
    if PREFETCH:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a1_buf.index(nxt), a1_base, a_offs
        )
        gl.amd.cdna4.async_copy.commit_group()
    c10 = gl.amd.cdna4.mfma(a1, b0, c10, cd_regclass=CD)
    return c00, c01, c10, c11


@gluon.jit
def _hti_iter_pp(
    a0_buf,
    a1_buf,
    b0_buf,
    b1_buf,
    cur,
    nxt,
    a0_base,
    a1_base,
    b0_base,
    b1_base,
    a_offs,
    b_offs,
    c00,
    c01,
    c10,
    c11,
    D_A: gl.constexpr,
    D_B: gl.constexpr,
    CD: gl.constexpr,
    FINE_WAIT: gl.constexpr,
):
    # Next-tile halves are issued in order A0, B0, B1, A1, one commit group
    # each under FINE_WAIT. The lagging warp group runs one stage behind and
    # each warp only waits on its own copies, so a half has to be waited on
    # one stage before the stage that reads it; wait_group(2) at each of
    # those borders leaves exactly the two newest copies in flight.
    with gl.amd.warp_pipeline_stage("ld0", priority=0):
        a0 = a0_buf.index(cur).load(D_A)
        b0 = b0_buf.index(cur).load(D_B)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a0_buf.index(nxt), a0_base, a_offs
        )
        if FINE_WAIT:
            gl.amd.cdna4.async_copy.commit_group()
    if FINE_WAIT:
        gl.amd.cdna4.async_copy.wait_group(2)  # B1 for ld1
    with gl.amd.warp_pipeline_stage("mma0", priority=1):
        c00 = gl.amd.cdna4.mfma(a0, b0, c00, cd_regclass=CD)
    with gl.amd.warp_pipeline_stage("ld1", priority=0):
        b1 = b1_buf.index(cur).load(D_B)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            b0_buf.index(nxt), b0_base, b_offs
        )
        if FINE_WAIT:
            gl.amd.cdna4.async_copy.commit_group()
    if FINE_WAIT:
        gl.amd.cdna4.async_copy.wait_group(2)  # A1 for ld2
    with gl.amd.warp_pipeline_stage("mma1", priority=1):
        c01 = gl.amd.cdna4.mfma(a0, b1, c01, cd_regclass=CD)
    with gl.amd.warp_pipeline_stage("ld2", priority=0):
        a1 = a1_buf.index(cur).load(D_A)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            b1_buf.index(nxt), b1_base, b_offs
        )
        if FINE_WAIT:
            gl.amd.cdna4.async_copy.commit_group()
    with gl.amd.warp_pipeline_stage("mma2", priority=1):
        c11 = gl.amd.cdna4.mfma(a1, b1, c11, cd_regclass=CD)
    with gl.amd.warp_pipeline_stage("ld3", priority=0):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a1_buf.index(nxt), a1_base, a_offs
        )
        gl.amd.cdna4.async_copy.commit_group()
    if FINE_WAIT:
        gl.amd.cdna4.async_copy.wait_group(2)  # next A0, B0 for ld0
    else:
        gl.amd.cdna4.async_copy.wait_group(0)
    with gl.amd.warp_pipeline_stage("mma3", priority=1):
        c10 = gl.amd.cdna4.mfma(a1, b0, c10, cd_regclass=CD)
    return c00, c01, c10, c11


@gluon.jit
def gl_mm_hti(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    GROUP_M: gl.constexpr,
    REMAP_XCD: gl.constexpr,
    SH_A: gl.constexpr,
    SH_B: gl.constexpr,
    LD_A: gl.constexpr,
    LD_B: gl.constexpr,
    D_A: gl.constexpr,
    D_B: gl.constexpr,
    ACC: gl.constexpr,
    PINGPONG: gl.constexpr,
    CD: gl.constexpr,
    FINE_WAIT: gl.constexpr,
    ST: gl.constexpr,
):
    HM: gl.constexpr = BM // 2
    HN: gl.constexpr = BN // 2
    pid_m, pid_n = _tile_ids(M, N, BM, BN, GROUP_M, REMAP_XCD)
    a0_base = A + pid_m * BM * stride_am
    a1_base = a0_base + HM * stride_am
    b0_base = B + pid_n * BN * stride_bn
    b1_base = b0_base + HN * stride_bn
    a_offs = _offsets(stride_am, stride_ak, HM, BK, LD_A)
    b_offs = _offsets(stride_bk, stride_bn, BK, HN, LD_B)
    a0_buf = gl.allocate_shared_memory(A.dtype.element_ty, [2, HM, BK], SH_A)
    a1_buf = gl.allocate_shared_memory(A.dtype.element_ty, [2, HM, BK], SH_A)
    b0_buf = gl.allocate_shared_memory(B.dtype.element_ty, [2, BK, HN], SH_B)
    b1_buf = gl.allocate_shared_memory(B.dtype.element_ty, [2, BK, HN], SH_B)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(a0_buf.index(0), a0_base, a_offs)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(b0_buf.index(0), b0_base, b_offs)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(b1_buf.index(0), b1_base, b_offs)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(a1_buf.index(0), a1_base, a_offs)
    gl.amd.cdna4.async_copy.commit_group()
    c00 = gl.zeros((HM, HN), gl.float32, ACC)
    c01 = gl.zeros((HM, HN), gl.float32, ACC)
    c10 = gl.zeros((HM, HN), gl.float32, ACC)
    c11 = gl.zeros((HM, HN), gl.float32, ACC)
    n_iter = K // BK
    if PINGPONG:
        # A0 and B0 of tile 0; later tiles are waited on inside the pipeline.
        gl.amd.cdna4.async_copy.wait_group(2 if FINE_WAIT else 0)
        gl.barrier()
    for i in range(n_iter - 1):
        if not PINGPONG:
            gl.amd.cdna4.async_copy.wait_group(0)
            gl.barrier()
        cur = i % 2
        a_offs += BK * stride_ak
        b_offs += BK * stride_bk
        if PINGPONG:
            c00, c01, c10, c11 = _hti_iter_pp(
                a0_buf,
                a1_buf,
                b0_buf,
                b1_buf,
                cur,
                1 - cur,
                a0_base,
                a1_base,
                b0_base,
                b1_base,
                a_offs,
                b_offs,
                c00,
                c01,
                c10,
                c11,
                D_A,
                D_B,
                CD,
                FINE_WAIT,
            )
        else:
            c00, c01, c10, c11 = _hti_iter(
                a0_buf,
                a1_buf,
                b0_buf,
                b1_buf,
                cur,
                1 - cur,
                a0_base,
                a1_base,
                b0_base,
                b1_base,
                a_offs,
                b_offs,
                c00,
                c01,
                c10,
                c11,
                D_A,
                D_B,
                True,
                CD,
            )
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    last = (n_iter - 1) % 2
    c00, c01, c10, c11 = _hti_iter(
        a0_buf,
        a1_buf,
        b0_buf,
        b1_buf,
        last,
        0,
        a0_base,
        a1_base,
        b0_base,
        b1_base,
        a_offs,
        b_offs,
        c00,
        c01,
        c10,
        c11,
        D_A,
        D_B,
        False,
        CD,
    )
    offs = _offsets(stride_cm, stride_cn, HM, HN, ST)
    c_base = C + pid_m * BM * stride_cm + pid_n * BN * stride_cn
    dt = C.dtype.element_ty
    gl.store(c_base + offs, gl.convert_layout(c00.to(dt), ST))
    gl.store(c_base + HN * stride_cn + offs, gl.convert_layout(c01.to(dt), ST))
    gl.store(c_base + HM * stride_cm + offs, gl.convert_layout(c10.to(dt), ST))
    gl.store(
        c_base + HM * stride_cm + HN * stride_cn + offs,
        gl.convert_layout(c11.to(dt), ST),
    )


@functools.cache
def _meta(kind, b_k_contig, group_m, remap, num_warps, agpr, store):
    bm, bn, bk = 256, 256, 64
    half = kind != "basic"
    a_shape = [bm // 2 if half else bm, bk]
    b_shape = [bk, bn // 2 if half else bn]
    mfma, dot_a, dot_b = mfma_layouts(num_warps)
    sh_a = shared_layout(dot_a, a_shape, True)
    sh_b = shared_layout(dot_b, b_shape, b_k_contig)
    meta = dict(
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=group_m,
        REMAP_XCD=remap,
        SH_A=sh_a,
        SH_B=sh_b,
        LD_A=load_layout(sh_a, a_shape, num_warps),
        LD_B=load_layout(sh_b, b_shape, num_warps),
        D_A=dot_a,
        D_B=dot_b,
        ACC=mfma,
        num_warps=num_warps,
    )
    if half:
        meta["PINGPONG"] = kind.startswith("hti_pp")
        meta["FINE_WAIT"] = kind == "hti_ppw"
        # "mfma" stores straight from the accumulator layout (8B per lane);
        # "row" goes through LDS to 16B-per-lane row-contiguous stores.
        meta["ST"] = (
            mfma
            if store == "mfma"
            else gl.BlockedLayout(
                [1, 8], [64 // (bn // 2 // 8), bn // 2 // 8], [num_warps, 1], [1, 0]
            )
        )
        meta["CD"] = "a" if agpr else None
    return meta


def launch(
    kind, a, b, c, group_m=8, remap=False, num_warps=8, agpr=False, store="mfma"
):
    m, k = a.shape
    n = b.shape[1]
    meta = _meta(kind, b.stride(0) == 1, group_m, remap, num_warps, agpr, store)
    grid = ((m // meta["BM"]) * (n // meta["BN"]),)
    kernel = gl_mm_basic if kind == "basic" else gl_mm_hti
    return kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        **meta,
    )


def careful(fn):
    return statistics.median(do_bench(fn, warmup=50, rep=300) for _ in range(5))


def variants(args):
    for kind, nw, agpr in itertools.product(
        args.kernels.split(","),
        (int(w) for w in args.warps.split(",")),
        (bool(int(x)) for x in args.agpr.split(",")),
    ):
        if kind == "basic" and agpr:
            continue
        yield kind, nw, agpr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernels", default="basic,hti,hti_pp")
    p.add_argument("--warps", default="8,4")
    p.add_argument("--agpr", default="0,1")
    p.add_argument("--shapes", default="0,1,2")
    p.add_argument("--layouts", default="NN,NT")
    p.add_argument("--remap", type=int, default=0)
    p.add_argument("--group-m", type=int, default=8)
    p.add_argument("--store", default="mfma", choices=("mfma", "row"))
    args = p.parse_args()
    torch.manual_seed(0)
    for si in (int(s) for s in args.shapes.split(",")):
        m, n, k = SHAPES[si]
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        for layout in args.layouts.split(","):
            b = (
                torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
                if layout == "NN"
                else torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
            )
            c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            ref = torch.mm(a, b).float()
            hip = careful(lambda: torch.mm(a, b)) * 1e3
            for kind, nw, agpr in variants(args):
                row = {
                    "kernel": f"{kind}/w{nw}{'/agpr' if agpr else ''}/st-{args.store}",
                    "shape": f"{m}x{n}x{k}",
                    "layout": layout,
                    "hipblaslt_us": round(hip, 1),
                }

                def run():
                    return launch(
                        kind,
                        a,
                        b,
                        c,
                        args.group_m,
                        bool(args.remap),
                        nw,
                        agpr,
                        args.store,
                    )

                try:
                    err = 0.0
                    for _ in range(10):
                        c.fill_(float("nan"))
                        h = run()
                        err = max(
                            err,
                            ((c.float() - ref).abs().max() / ref.abs().max()).item(),
                        )
                    us = careful(run) * 1e3
                    isa = h.asm["amdgcn"]
                    row.update(
                        us=round(us, 1),
                        ratio=round(us / hip, 3),
                        err=err,
                        regs=h.n_regs,
                        spills=h.n_spills,
                        isa={
                            key: isa.count(key)
                            for key in (
                                "s_setprio",
                                "s_barrier",
                                "v_mfma",
                                "buffer_load",
                                "ds_read",
                                "s_waitcnt",
                                "v_accvgpr",
                            )
                        },
                    )
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:600]}"
                print("RESULT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
