"""Inductor's Triton mm template (max-autotune, TRITON only) vs hipBLASLt on gfx950.

python inductor_mm_baseline.py  ->  RESULT lines with the chosen template config.
"""

import json
import re
import statistics

from triton.testing import do_bench

import torch
import torch._inductor.config as inductor_config
from torch._inductor.utils import run_and_get_code


SHAPES = ((4096, 4096, 4096), (8192, 8192, 2048), (16384, 3072, 1024))


def bench(fn):
    return statistics.median(do_bench(fn, warmup=50, rep=300) for _ in range(5)) * 1e3


def main():
    for m, n, k in SHAPES:
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        for layout in ("NN", "NT"):
            b = (
                torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
                if layout == "NN"
                else torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
            )
            hip = bench(lambda: torch.mm(a, b))
            torch._dynamo.reset()
            with inductor_config.patch(
                max_autotune=True,
                max_autotune_gemm_backends="TRITON",
                max_autotune_gemm_search_space="EXHAUSTIVE",
            ):
                fn = torch.compile(torch.mm, dynamic=False)
                _, (code,) = run_and_get_code(fn, a, b)
            tri = bench(lambda: fn(a, b))
            meta = re.findall(r"triton_meta=\{.*?\}|num_stages=\d+|num_warps=\d+", code)
            cfg = re.findall(
                r"(BLOCK_M|BLOCK_N|BLOCK_K|GROUP_M|waves_per_eu|matrix_instr_nonkdim|kpack)\s*:\s*tl\.constexpr\s*=\s*(\d+)",
                code,
            )
            row = {
                "shape": f"{m}x{n}x{k}",
                "layout": layout,
                "hipblaslt_us": hip,
                "inductor_triton_us": tri,
                "ratio": tri / hip,
                "cfg": dict(cfg),
                "meta": meta[:4],
            }
            print("RESULT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
