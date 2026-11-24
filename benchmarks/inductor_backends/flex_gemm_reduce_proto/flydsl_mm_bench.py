"""FlyDSL gemm_a16w16_gfx950 vs hipBLASLt (bf16), same shapes/layouts as mainloop_explore.

PYTHONPATH=/dockerx/FlyDSL-xz python flydsl_mm_bench.py
FlyDSL layout "nn": B is [K, N] row-major; "nt": B is [K, N] column-major (w.t()).
"""

import json
import statistics

from kernels.gemm.gemm_a16w16_gfx950 import gemm_a16w16
from triton.testing import do_bench

import torch


SHAPES = ((4096, 4096, 4096), (8192, 8192, 2048), (16384, 3072, 1024))
VARIANTS = (
    {},
    {"use_half_tile_interleaved": False},
    {"group_m": 8},
    {"group_m": 16},
)


def bench(fn):
    return statistics.median(do_bench(fn, warmup=50, rep=300) for _ in range(5)) * 1e3


def main():
    torch.manual_seed(0)
    for m, n, k in SHAPES:
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        for layout in ("NN", "NT"):
            b = (
                torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
                if layout == "NN"
                else torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
            )
            ref = torch.mm(a, b)
            hip = bench(lambda: torch.mm(a, b))
            out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            results = []
            for kw in VARIANTS:
                try:
                    run = lambda: gemm_a16w16(  # noqa: E731
                        a, b, out=out, user_kwargs=kw, layout=layout.lower()
                    )
                    run()
                    err = (
                        (out.float() - ref.float()).abs().max()
                        / ref.float().abs().max()
                    ).item()
                    results.append((bench(run), kw, err))
                except Exception as e:
                    results.append((float("inf"), kw, f"{type(e).__name__}: {e}"[:160]))
            results.sort(key=lambda r: r[0])
            best = results[0]
            row = {
                "shape": f"{m}x{n}x{k}",
                "layout": layout,
                "hipblaslt_us": hip,
                "flydsl_us": best[0],
                "ratio": best[0] / hip,
                "flydsl_kwargs": best[1],
                "err": best[2],
                "all": [(round(r[0], 1), r[1], r[2]) for r in results],
            }
            print("RESULT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
