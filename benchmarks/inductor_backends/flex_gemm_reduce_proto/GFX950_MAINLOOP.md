# bf16 GEMM template on MI355X (gfx950): where the gap to hipBLASLt comes from

Setup:
- GPU 0, Triton 3.9.0 (`triton_rocm 3.9.0+gitb7ddcf86`), `TRITON_DEFAULT_FP_FUSION=1`.
- Each time is the median of 5 `do_bench` runs, in µs. Ratios are against `torch.mm` (hipBLASLt), measured in the same process.
- NN: B is row-major `[K, N]`. NT: B is `[N, K].t()`.
- All Gluon rows passed a correctness check: 10 launches into a NaN-filled output, compared against `torch.mm`. Every max relative error is bf16 rounding (≤ 0.004).

## Results (time vs hipBLASLt)

| Shape | Layout | hipBLASLt (µs) | Best Triton, all configs and knobs | Triton 256x256x64, no `optimize_epilogue` | Gluon HTI + ping-pong | FlyDSL HTI |
|---|---|---|---|---|---|---|
| 4096³ | NN | 97–98 | 1.12 | 1.11 | **1.03** | 1.00 |
| 4096³ | NT | 95–96 | 1.13 | 1.13 | **1.05** | 1.01 |
| 8192×8192×2048 | NN | 204–206 | 1.16 | 1.11 | **1.03** | 0.99 |
| 8192×8192×2048 | NT | 188–191 | 1.28 | 1.21 | **1.09** | 1.05 |
| 16384×3072×1024 | NN | 91–92 | 1.19 | 1.07 | **0.99** | 1.00 |
| 16384×3072×1024 | NT | 83–84 | 1.32 | 1.16 | **1.07** | 1.08 |

How each column was produced:
- **Best Triton:** `mainloop_explore.py`, best over these spaces:
  - tile, warps, waves_per_eu, nonkdim, GROUP_M and XCD remap (`full`, `stages`);
  - the 2x2 quadrant-split kernel;
  - the knobs block-pingpong, async-copy, coexec, in-thread-transpose and sched variants.

  The logs are in `explore/*.log`.
- **No `optimize_epilogue`:** `EXPLORE_NO_OPT_EPILOGUE=1 python mainloop_explore.py --space small`, with a fresh `TRITON_CACHE_DIR`. Log: `explore/no_opt_epilogue.log`.
- **Gluon:** `gluon_mm.py --kernels hti_ppw --store row`, best of GROUP_M {8, 16} × XCD remap {0, 1} × AGPR accumulators {0, 1}. Log: `explore/gluon_row_sweep.log`.
- **FlyDSL:** `flydsl_mm_bench.py`, `gemm_a16w16_gfx950`, block 256x256x64. Log: `explore/flydsl.log`.

## Attribution at 4096³ NN (Gluon, 256x256x64, 8 warps, 2-slot LDS ring)

| Variant (`gluon_mm.py`) | µs | vs hipBLASLt |
|---|---|---|
| `basic`: full-tile double buffer | 141 | 1.43 |
| `hti`: 2x2 quadrant accumulators, half-tile async loads interleaved | 122 | 1.24 |
| `hti_pp`: plus `warp_pipeline_stage` ping-pong, one wait per iteration | 152 | 1.55 |
| `hti_ppw`: plus one async group per half tile, waited one stage ahead | 105 | 1.07 |
| `hti_ppw --store row`: plus 16 B-per-lane stores through LDS | 104 | 1.07 |
| plus AGPR accumulators and XCD remap / GROUP_M sweep | 100 | 1.03 |

Notes on the attribution:
- `basic` compiles to a nested loop and does worse than Triton's own pipeliner (about 111 µs). Treat it only as the floor for hand-written Gluon.
- The 4-warp, hipBLASLt-style `[2, 2]` warp layout was tested and was slower (122–132 µs).

## Findings

1. **Epilogue stores are the main fixable cost in plain Triton.**
   - What happens: `tritonamdgpu-optimize-epilogue` removes the convert to the coalesced layout, so the mm kernel stores straight from the MFMA layout. That gives 32 `buffer_store_dwordx2` per thread.
   - With the pass skipped, Triton emits an LDS shuffle and 16 `buffer_store_dwordx4`. Over hipBLASLt, the gap goes:
     - from 19% to 7% at 16384×3072×1024;
     - from 16% to 11% at 8192×8192×2048;
     - by about 3 µs at 4096³.
   - The gain is largest when K is short and the store is a larger share of the kernel.
   - Gluon shows the same effect: the row-store epilogue alone takes 16384×3072×1024 NN from 105 µs to 91 µs.
   - Inductor cannot reach this. There is no knob, and the pass runs unconditionally in `backends/amd/compiler.py`. It needs a Triton change: either a heuristic in OptimizeEpilogue that keeps the convert for wide MFMA tiles with 16-bit outputs, or an option.
2. **The remaining mainloop gap is schedule, not memory path or config.** Getting from about 1.10 to about 1.03 takes three things together, and Triton's pipeliner can express none of them for this tile:
   - FlyDSL-style half-tile interleaving with 2x2 quadrant accumulators;
   - two warp groups ping-ponging with `s_setprio`;
   - one async-copy group per half tile, waited on just before it is needed.

   Triton's block-pingpong never applies to these configs (0 `s_setprio`). The fine-grained waits are worth the most of the three: 152 µs down to 105 µs at 4096³.
3. **Gluon can express this on gfx950 today, with no compiler patches.** The kernel uses only public Gluon pieces:
   - `cdna4.async_copy.buffer_load_to_shared`, `commit_group` and `wait_group`;
   - `cdna4.compute_efficient_padded_shared_layout`, from which the global-load layout is derived by walking the shared layout's offset bases;
   - `cdna4.mfma`, with optional `cd_regclass="a"`;
   - `warp_pipeline_stage(priority=...)`.
4. **Ping-pong correctness trap.** With `warp_pipeline_stage` the lagging warp group runs one stage behind, and `wait_group` only covers a warp's own direct-to-LDS copies.
   - The bug: waiting just before the stage that reads a half tile gave wrong results (relative error 0.1–0.6) on 5 of 6 shape and layout cases. Only 4096³ NN looked clean.
   - Why: the leading group read LDS rows the lagging group had not waited on yet.
   - The fix: wait one stage earlier, so both groups' waits come before the barrier the leading group crosses.
   - A Gluon template would need to encode this rule. Any automated schedule would need to as well.

## What would transfer to Inductor's Triton mm template / FlexGEMM TRITON

- **Short term, Triton-side.** Make `optimize_epilogue` keep the coalesced store for large MFMA tiles on gfx950, and expose it as an option until then. This applies to every Inductor Triton GEMM template, including fused FlexGEMM epilogues.
  - The epilogue math still runs in the MFMA layout; only the final store layout changes.
- **Medium term, a Gluon gfx950 mm template.** For example a `gluon_mm.py`-style kernel behind a config flag.
  - It would close most of the remaining 5–10%. FlexGEMM epilogue fusion would need `store_output` codegen to emit Gluon with explicit layouts: the MFMA accumulator layout for the epilogue math, then a `convert_layout` to the row store.
  - The grouped-reduction epilogues from `proto.py` reshape the accumulator along N in 4-element MFMA runs. They fit this layout unchanged, because `reshape` from the MFMA layout to a linear layout is free.
- **Implication for the fused-epilogue prototype.** `RESULTS.md` found fused grouped-reduction epilogues lose to hipBLASLt plus a separate epilogue kernel, mostly because plain Triton's mainloop is 1.19–1.23x hipBLASLt. At the Gluon kernel's 0.99–1.09x, the same epilogue cost (+3 to +42 µs) would make most of those cases a win. This has not been measured yet.

## Files

- `mainloop_explore.py`: Triton mm and quadrant kernels, config spaces, and the `EXPLORE_*` env knobs.
- `inductor_mm_baseline.py`: Inductor `max_autotune` TRITON mm vs hipBLASLt.
- `flydsl_mm_bench.py`: FlyDSL `gemm_a16w16_gfx950` vs hipBLASLt. Needs FlyDSL 0.5.4 on `PYTHONPATH`.
- `gluon_mm.py`: the Gluon kernels `basic`, `hti`, `hti_pp` and `hti_ppw`, plus the `--store`, `--warps`, `--agpr`, `--group-m` and `--remap` sweeps.
- `explore/*.log`: raw `RESULT` lines for every run above.
- `explore/gluon_ppw_sweep_racy_invalid.log`: the `hti_ppw` sweep from before the wait-placement fix. Its timings and errors are invalid; it is kept only as evidence of the race.
