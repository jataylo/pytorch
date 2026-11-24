"""Explore Triton bf16 GEMM mainloop options on gfx950 against hipBLASLt.

python mainloop_explore.py --tag NAME [--shapes 0,1,2] [--layouts NN,NT]
Env knobs (TRITON_HIP_USE_BLOCK_PINGPONG, ...) are set by the caller per process.
"""

import argparse
import itertools
import json
import os
import statistics
import sys

import triton
import triton.language as tl
from triton.testing import do_bench

import torch


SHAPES = ((4096, 4096, 4096), (8192, 8192, 2048), (16384, 3072, 1024))
NUM_XCDS = 8
EXTRA_OPTIONS = (
    {"llvm_fn_attrs": os.environ["EXPLORE_LLVM_ATTRS"]}
    if os.environ.get("EXPLORE_LLVM_ATTRS")
    else {}
)
if os.environ.get("EXPLORE_NO_OPT_EPILOGUE"):
    # Keeps the coalesced store layout (LDS shuffle, 16B stores) instead of
    # storing straight from the MFMA layout. Not part of the cache key: run
    # with a separate TRITON_CACHE_DIR.
    from triton._C.libtriton import amd as _amd

    _amd.passes.ttgpuir.add_optimize_epilogue = lambda pm: None


@triton.jit
def mm_kernel(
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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    REMAP_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    if REMAP_XCD:
        # Workgroups are dispatched round-robin over XCDs; give each XCD a
        # contiguous range of tiles so GROUP_M neighbours share its L2.
        pids_per_xcd = (num_pid_m * num_pid_n) // NUM_XCDS
        pid = (pid % NUM_XCDS) * pids_per_xcd + pid // NUM_XCDS
    width = GROUP_M * num_pid_n
    group_id = pid // width
    first_m = group_id * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % group_size
    pid_n = (pid % width) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk
    c_ptrs = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def mm_quadrant_kernel(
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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    REMAP_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    # Same tile as mm_kernel, computed as 2x2 half-tile accumulators with
    # separate half loads, in the order FlyDSL's half-tile interleaved kernel uses.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    if REMAP_XCD:
        pids_per_xcd = (num_pid_m * num_pid_n) // NUM_XCDS
        pid = (pid % NUM_XCDS) * pids_per_xcd + pid // NUM_XCDS
    width = GROUP_M * num_pid_n
    group_id = pid // width
    first_m = group_id * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % group_size
    pid_n = (pid % width) // group_size

    HM: tl.constexpr = BM // 2
    HN: tl.constexpr = BN // 2
    rm0 = pid_m * BM + tl.arange(0, HM)
    rm1 = rm0 + HM
    rn0 = pid_n * BN + tl.arange(0, HN)
    rn1 = rn0 + HN
    rk = tl.arange(0, BK)
    a0_ptrs = A + rm0[:, None] * stride_am + rk[None, :] * stride_ak
    a1_ptrs = A + rm1[:, None] * stride_am + rk[None, :] * stride_ak
    b0_ptrs = B + rk[:, None] * stride_bk + rn0[None, :] * stride_bn
    b1_ptrs = B + rk[:, None] * stride_bk + rn1[None, :] * stride_bn
    c00 = tl.zeros((HM, HN), dtype=tl.float32)
    c01 = tl.zeros((HM, HN), dtype=tl.float32)
    c10 = tl.zeros((HM, HN), dtype=tl.float32)
    c11 = tl.zeros((HM, HN), dtype=tl.float32)
    for _ in range(0, K, BK):
        b0 = tl.load(b0_ptrs)
        a0 = tl.load(a0_ptrs)
        c00 = tl.dot(a0, b0, c00)
        b1 = tl.load(b1_ptrs)
        c01 = tl.dot(a0, b1, c01)
        a1 = tl.load(a1_ptrs)
        c10 = tl.dot(a1, b0, c10)
        c11 = tl.dot(a1, b1, c11)
        a0_ptrs += BK * stride_ak
        a1_ptrs += BK * stride_ak
        b0_ptrs += BK * stride_bk
        b1_ptrs += BK * stride_bk
    dt = C.dtype.element_ty
    tl.store(C + rm0[:, None] * stride_cm + rn0[None, :] * stride_cn, c00.to(dt))
    tl.store(C + rm0[:, None] * stride_cm + rn1[None, :] * stride_cn, c01.to(dt))
    tl.store(C + rm1[:, None] * stride_cm + rn0[None, :] * stride_cn, c10.to(dt))
    tl.store(C + rm1[:, None] * stride_cm + rn1[None, :] * stride_cn, c11.to(dt))


def launch(cfg, a, b, c):
    bm, bn, bk, nw, ns, wpe, kdim, group_m, remap = cfg
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    kernel = mm_quadrant_kernel if os.environ.get("EXPLORE_QUADRANT") else mm_kernel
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
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=group_m,
        REMAP_XCD=remap,
        NUM_XCDS=NUM_XCDS,
        num_warps=nw,
        num_stages=ns,
        waves_per_eu=wpe,
        matrix_instr_nonkdim=kdim,
        **EXTRA_OPTIONS,
    )


def configs(space):
    # (BM, BN, BK, num_warps, num_stages, waves_per_eu, nonkdim, GROUP_M, remap)
    if space == "stages":
        for (bm, bn, bk, ns), nw, wpe, gm in itertools.product(
            (
                (256, 256, 32, 2),
                (256, 256, 32, 3),
                (256, 256, 32, 4),
                (256, 256, 64, 2),
                (256, 256, 128, 1),
                (256, 128, 64, 3),
                (128, 256, 64, 3),
                (256, 128, 32, 4),
                (128, 256, 32, 4),
            ),
            (4, 8),
            (0, 1, 2),
            (4, 8),
        ):
            yield (bm, bn, bk, nw, ns, wpe, 16, gm, False)
        return
    tiles = ((256, 256, 64), (256, 128, 64), (128, 256, 64), (256, 256, 32))
    if space == "small":
        tiles = ((256, 256, 64),)
    for (bm, bn, bk), nw, wpe, kdim, gm, remap in itertools.product(
        tiles, (4, 8), (0, 1, 2), (16, 32), (4, 8, 16), (False, True)
    ):
        yield (bm, bn, bk, nw, 2, wpe, kdim, gm, remap)


def quick(fn):
    return do_bench(fn, warmup=10, rep=60)


def careful(fn):
    return statistics.median(do_bench(fn, warmup=50, rep=300) for _ in range(5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--shapes", default="0,1,2")
    p.add_argument("--layouts", default="NN,NT")
    p.add_argument("--space", default="full")
    p.add_argument("--top", type=int, default=6)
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
            ref = torch.mm(a, b)
            hip = careful(lambda: torch.mm(a, b)) * 1e3
            timed = []
            for cfg in configs(args.space):
                bm, bn, bk = cfg[:3]
                if m % bm or n % bn or k % bk:
                    continue
                if cfg[8] and (m // bm) * (n // bn) % NUM_XCDS:
                    continue
                try:
                    handle = launch(cfg, a, b, c)
                    us = quick(lambda: launch(cfg, a, b, c)) * 1e3
                except Exception as e:
                    print(f"  {cfg} failed: {type(e).__name__}", file=sys.stderr)
                    continue
                timed.append((us, cfg, handle.n_regs, handle.n_spills))
            timed.sort()
            finals = []
            for _, cfg, regs, spills in timed[: args.top]:
                launch(cfg, a, b, c)
                err = (
                    (c.float() - ref.float()).abs().max() / ref.float().abs().max()
                ).item()
                us = careful(lambda: launch(cfg, a, b, c)) * 1e3
                finals.append((us, cfg, regs, spills, err))
            finals.sort()
            best_isa = launch(finals[0][1], a, b, c).asm["amdgcn"]
            best_remap = {
                remap: min((t for t in timed if t[1][8] == remap), default=None)
                for remap in (False, True)
            }
            row = {
                "tag": args.tag,
                "shape": f"{m}x{n}x{k}",
                "layout": layout,
                "hipblaslt_us": hip,
                "best_us": finals[0][0],
                "ratio": finals[0][0] / hip,
                "best_cfg": finals[0][1],
                "best_regs_spills_err": finals[0][2:],
                "top": [(round(f[0], 1), f[1]) for f in finals],
                "quick_best_by_remap": {
                    str(r): (round(v[0], 1), v[1]) if v else None
                    for r, v in best_remap.items()
                },
                "num_configs": len(timed),
                "isa": {
                    key: best_isa.count(key)
                    for key in (
                        "s_setprio",
                        "s_barrier",
                        "v_mfma",
                        "buffer_load",
                        "ds_read",
                    )
                },
            }
            print("RESULT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
