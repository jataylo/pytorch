"""Prototype: Triton GEMM with FlexGEMM-style grouped-reduction epilogues on gfx950.

Modes (epilogue applied to the fp32 accumulator tile):
  plain    store bf16                                          (mainloop baseline)
  mxquant  MXFP8 quant along N, group 32: amax -> e8m0 scale -> fp8 e4m3 + scales
  msum     main bf16 output + compressed column sums over M groups of 128 (aux)
  rmsnorm  per-head RMSNorm along N, group 128, fed back into the main output

Each fused mode is compared against the unfused path FlexGEMM TRITON takes today
(hipBLASLt torch.mm followed by an Inductor-generated reduction kernel) and against
hipBLASLt plus a pointwise kernel moving the same bytes (best-case unfused).

python proto.py [--shapes i,j] [--modes a,b] [--asm]
"""

import argparse
import json
import statistics
import sys

import triton
import triton.language as tl
from triton.testing import do_bench

import torch


SHAPES = ((4096, 4096, 4096), (8192, 8192, 2048), (16384, 3072, 1024))
MODES = ("plain", "mxquant", "msum", "rmsnorm")
GROUP = {"plain": 1, "mxquant": 32, "msum": 128, "rmsnorm": 128}
MODE_ID = {m: i for i, m in enumerate(MODES)}
FP8_EMAX = tl.constexpr(8)  # floor(log2(448))
EPS = tl.constexpr(1e-6)

# (BM, BN, BK, num_warps, num_stages, waves_per_eu, matrix_instr_nonkdim)
CONFIGS = (
    (256, 256, 64, 8, 2, 0, 16),
    (256, 256, 64, 8, 2, 2, 16),
    (256, 128, 64, 8, 2, 0, 16),
    (128, 256, 64, 8, 2, 0, 16),
    (128, 256, 64, 4, 2, 0, 16),
    (256, 128, 64, 4, 2, 0, 16),
    (128, 128, 64, 4, 2, 0, 16),
    (128, 128, 64, 8, 2, 2, 16),
    (256, 256, 32, 8, 2, 0, 16),
    (128, 128, 128, 4, 2, 0, 16),
    (256, 256, 64, 8, 2, 0, 32),
    (256, 256, 64, 8, 2, 2, 32),
    (256, 128, 64, 8, 2, 0, 32),
    (128, 256, 64, 8, 2, 0, 32),
    (128, 128, 64, 4, 2, 0, 32),
)


@triton.jit
def mm_epilogue_kernel(
    A,
    B,
    C,
    AUX,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_xm,
    stride_xn,
    MODE: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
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
    if MODE == 0:
        tl.store(c_ptrs, acc.to(C.dtype.element_ty))
    elif MODE == 1:
        g = tl.reshape(acc, (BM, BN // G, G))
        amax = tl.max(tl.abs(g), axis=2)
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 - FP8_EMAX
        e = tl.minimum(tl.maximum(e, -126), 127)
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        q = g * inv[:, :, None]
        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
        q = tl.reshape(q, (BM, BN))
        tl.store(c_ptrs, q.to(C.dtype.element_ty))
        rs = pid_n * (BN // G) + tl.arange(0, BN // G)
        tl.store(
            AUX + rm[:, None] * stride_xm + rs[None, :] * stride_xn,
            (e + 127).to(tl.uint8),
        )
    elif MODE == 2:
        tl.store(c_ptrs, acc.to(C.dtype.element_ty))
        g = tl.reshape(acc, (BM // G, G, BN))
        r = tl.sum(g, axis=1)
        rr = pid_m * (BM // G) + tl.arange(0, BM // G)
        tl.store(AUX + rr[:, None] * stride_xm + rn[None, :] * stride_xn, r)
    else:
        g = tl.reshape(acc, (BM, BN // G, G))
        ms = tl.sum(g * g, axis=2) / G
        out = g * tl.rsqrt(ms + EPS)[:, :, None]
        tl.store(c_ptrs, tl.reshape(out, (BM, BN)).to(C.dtype.element_ty))


def fused_outputs(mode, m, n, device):
    g = GROUP[mode]
    if mode == "mxquant":
        return (
            torch.empty(m, n, device=device, dtype=torch.float8_e4m3fn),
            torch.empty(m, n // g, device=device, dtype=torch.uint8),
        )
    if mode == "msum":
        return (
            torch.empty(m, n, device=device, dtype=torch.bfloat16),
            torch.empty(m // g, n, device=device, dtype=torch.float32),
        )
    return torch.empty(m, n, device=device, dtype=torch.bfloat16), None


def launch(mode, cfg, a, b, c, aux):
    bm, bn, bk, nw, ns, wpe, kdim = cfg
    m, k = a.shape
    n = b.shape[1]
    x = aux if aux is not None else c
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    return mm_epilogue_kernel[grid](
        a,
        b,
        c,
        x,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        x.stride(0),
        x.stride(1),
        MODE=MODE_ID[mode],
        G=GROUP[mode],
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=8,
        num_warps=nw,
        num_stages=ns,
        waves_per_eu=wpe,
        matrix_instr_nonkdim=kdim,
    )


def valid(mode, cfg, m, n, k):
    bm, bn, bk = cfg[:3]
    g = GROUP[mode]
    if m % bm or n % bn or k % bk:
        return False
    if mode == "msum":
        return bm % g == 0
    return bn % g == 0


# Reference / unfused epilogues on a [M, N] GEMM output.
def mxquant_ref(y):
    m, n = y.shape
    g = y.float().view(m, n // 32, 32)
    amax = g.abs().amax(-1)
    e = ((amax.view(torch.int32) >> 23) & 0xFF) - 127 - FP8_EMAX.value
    e = e.clamp(-126, 127)
    inv = ((127 - e) << 23).view(torch.float32)
    q = (g * inv[..., None]).clamp(-448.0, 448.0).view(m, n)
    return q.to(torch.float8_e4m3fn), (e + 127).to(torch.uint8)


def e8m0_to_float(s):
    return (s.to(torch.int32) << 23).view(torch.float32)


def msum_ref(y):
    m, n = y.shape
    return y, y.float().view(m // 128, 128, n).sum(1)


def rmsnorm_ref(y):
    m, n = y.shape
    g = y.float().view(m, n // 128, 128)
    out = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS.value)
    return out.view(m, n).to(torch.bfloat16), None


REFS = {"mxquant": mxquant_ref, "msum": msum_ref, "rmsnorm": rmsnorm_ref}

# Pointwise kernels moving the same bytes as each unfused epilogue: a lower bound
# on what any separate epilogue kernel could cost.
FLOORS = {
    "mxquant": lambda y: (y * 1.5).to(torch.float8_e4m3fn),
    "msum": lambda y: y.float().sum(0),
    "rmsnorm": lambda y: y * 1.5,
}


def bench(fn):
    times = [do_bench(fn, warmup=50, rep=300) for _ in range(5)]
    return statistics.median(times), (max(times) - min(times)) / statistics.median(
        times
    )


def check(mode, a, b, c, aux):
    if mode == "plain":
        ref = (a.float() @ b.float()).to(torch.bfloat16)
        return {
            "max_rel": (
                (c.float() - ref.float()).abs().max() / ref.float().abs().max()
            ).item()
        }
    ref_c, ref_aux = REFS[mode](a.float() @ b.float())
    if mode == "mxquant":
        m, n = c.shape
        deq = (c.float().view(m, n // 32, 32) * e8m0_to_float(aux)[..., None]).view(
            m, n
        )
        ref_deq = (
            ref_c.float().view(m, n // 32, 32) * e8m0_to_float(ref_aux)[..., None]
        ).view(m, n)
        exact = a.float() @ b.float()
        return {
            "scale_match": (aux == ref_aux).float().mean().item(),
            "fp8_match": (c.view(torch.uint8) == ref_c.view(torch.uint8))
            .float()
            .mean()
            .item(),
            "deq_max_rel": ((deq - exact).abs().max() / exact.abs().max()).item(),
            "ref_deq_max_rel": (
                (ref_deq - exact).abs().max() / exact.abs().max()
            ).item(),
        }
    out = {
        "main_max_rel": (
            (c.float() - ref_c.float()).abs().max() / ref_c.float().abs().max()
        ).item()
    }
    if ref_aux is not None:
        out["aux_max_rel"] = ((aux - ref_aux).abs().max() / ref_aux.abs().max()).item()
    return out


def asm_stats(handle):
    ttgir = handle.asm["ttgir"]
    amdgcn = handle.asm["amdgcn"]
    return {
        "convert_layout": ttgir.count("ttg.convert_layout"),
        "local_alloc": ttgir.count("ttg.local_alloc"),
        "ds_read": sum(amdgcn.count(s) for s in ("ds_read", "ds_load")),
        "ds_write": sum(amdgcn.count(s) for s in ("ds_write", "ds_store")),
        "vgpr": handle.n_regs,
        "spills": handle.n_spills,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", default=",".join(str(i) for i in range(len(SHAPES))))
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--asm", action="store_true")
    p.add_argument("--out")
    args = p.parse_args()
    torch.manual_seed(0)
    results = []
    for si in (int(s) for s in args.shapes.split(",")):
        m, n, k = SHAPES[si]
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        hip_mm, _ = bench(lambda: torch.mm(a, b))
        for mode in args.modes.split(","):
            c, aux = fused_outputs(mode, m, n, "cuda")
            best = None
            by_kdim = {}
            for cfg in CONFIGS:
                if not valid(mode, cfg, m, n, k):
                    continue
                try:
                    handle = launch(mode, cfg, a, b, c, aux)
                    ms, spread = bench(lambda: launch(mode, cfg, a, b, c, aux))
                except Exception as e:
                    print(
                        f"  {mode} {cfg} failed: {type(e).__name__}: {str(e)[:200]}",
                        file=sys.stderr,
                    )
                    continue
                if best is None or ms < best[1]:
                    best = (cfg, ms, spread, handle)
                kd = cfg[-1]
                if kd not in by_kdim or ms < by_kdim[kd][1]:
                    by_kdim[kd] = (cfg, ms, handle)
            cfg, fused_ms, fused_spread, handle = best
            launch(mode, cfg, a, b, c, aux)
            torch.cuda.synchronize()
            row = {
                "shape": f"{m}x{n}x{k}",
                "mode": mode,
                "hipblaslt_mm_us": hip_mm * 1e3,
                "fused_us": fused_ms * 1e3,
                "fused_spread": fused_spread,
                "best_cfg": cfg,
                "check": check(mode, a, b, c, aux),
            }
            if mode != "plain":
                epi = REFS[mode]
                # dynamic=False: the lambda's code object is shared across shapes,
                # so a later shape would otherwise recompile with dynamic shapes.
                unfused = torch.compile(lambda a, b: epi(torch.mm(a, b)), dynamic=False)
                unfused(a, b)
                unfused_ms, row["unfused_spread"] = bench(lambda: unfused(a, b))
                row["unfused_us"] = unfused_ms * 1e3
                y = torch.mm(a, b)
                floor = torch.compile(FLOORS[mode], dynamic=False)
                floor(y)
                row["epilogue_floor_us"] = bench(lambda: floor(y))[0] * 1e3
                row["best_unfused_us"] = min(
                    row["unfused_us"], row["hipblaslt_mm_us"] + row["epilogue_floor_us"]
                )
                row["fused_vs_unfused"] = row["fused_us"] / row["unfused_us"]
                row["fused_vs_best_unfused"] = row["fused_us"] / row["best_unfused_us"]
            if args.asm:
                row["asm"] = asm_stats(handle)
                row["by_kdim"] = {
                    kd: {"cfg": v[0], "us": v[1] * 1e3, "asm": asm_stats(v[2])}
                    for kd, v in sorted(by_kdim.items())
                }
            results.append(row)
            print("RESULT " + json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
