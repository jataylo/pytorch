# Triton grouped-reduction epilogue prototype, MI355X (gfx950)

Run: `python proto.py --asm --out results_mi355x.json` on one GPU, with `TRITON_DEFAULT_FP_FUSION=1`. The raw data is in `results_mi355x.json`.

Setup:
- Inputs are bf16. Each time is the median of 5 `do_bench` runs, in µs.
- The fused kernel's config is the best of 15.
- Shapes must divide evenly, and loads are unmasked.

Epilogues:
- **mxquant:** MXFP8 quantization along N with group 32. Computes the amax, then an e8m0 scale, then writes the fp8 output plus a uint8 scale per group.
- **msum:** writes the bf16 main output, plus a compressed fp32 column sum for each group of 128 rows.
- **rmsnorm:** RMSNorm per group of 128 along N, applied to the main output.

Baselines:
- **Unfused today:** hipBLASLt `torch.mm` followed by Inductor's generated epilogue kernel, compiled with `dynamic=False`. This is what FlexGEMM TRITON produces today.
- **Best-case unfused:** the lower of "unfused today" and hipBLASLt plus a pointwise kernel that moves the same bytes.

| Shape | Epilogue | Unfused today | Best-case unfused | Fused Triton | Fused vs best case |
|---|---|---|---|---|---|
| 4096³ | mxquant | 112.5 | 112.5 | 123.2 | 1.09x |
| 4096³ | msum | 109.0 | 109.0 | 119.3 | 1.09x |
| 4096³ | rmsnorm | 112.9 | 112.9 | 133.7 | 1.18x |
| 8192×8192×2048 | mxquant | 235.5 | 235.5 | 280.8 | 1.19x |
| 8192×8192×2048 | msum | 225.5 | 225.5 | 264.2 | 1.17x |
| 8192×8192×2048 | rmsnorm | 242.3 | 242.3 | 292.4 | 1.21x |
| 16384×3072×1024 | mxquant | 115.3 | 115.3 | 118.1 | 1.02x |
| 16384×3072×1024 | msum | 107.2 | 107.2 | 118.3 | 1.10x |
| 16384×3072×1024 | rmsnorm | 413.1 | 142.7 | 119.3 | 0.84x |

In the last row, Inductor's generated RMSNorm kernel is poorly tuned at this shape. That makes "unfused today" 0.29x the fused time there.

Mainloop: a plain Triton GEMM of the same kernel, with no epilogue, compared to hipBLASLt:

| Shape | Triton plain | hipBLASLt | Ratio |
|---|---|---|---|
| 4096³ | 116.5 | 98.3 | 1.19x |
| 8192×8192×2048 | 250.3 | 204.7 | 1.22x |
| 16384×3072×1024 | 112.2 | 91.5 | 1.23x |

Epilogue cost over the plain Triton GEMM:

| Epilogue | 4096³ | 8192×8192×2048 | 16384×3072×1024 |
|---|---|---|---|
| mxquant | +6.7 | +30.5 | +5.9 |
| msum | +2.8 | +13.9 | +6.1 |
| rmsnorm | +17.2 | +42.1 | +7.1 |

Takeaways:
- **The fused epilogue is cheap.** It adds 3–42 µs over a plain Triton GEMM.
- **The mainloop gap decides the outcome.** The 19–23% gap to hipBLASLt is larger than the memory traffic fusion saves, because the unfused epilogue reads the GEMM output while it's still in the 256 MB last-level cache. Fusion loses in 8 of 9 cases. Closing the mainloop gap comes before fusion can pay off on gfx950.

IR findings:
- **The reshape is free.** `tt.reshape` goes from `#mma` to `#linear` with no `convert_layout`. Triton's MFMA layout is transposed (`isTransposed = true`), so each lane holds 4 consecutive N elements, and N-axis groups reduce in registers plus lane shuffles.
- **The LDS round-trips come from two places only:**
  - group reductions that cross a warp boundary (with 16×16 MFMA, a group of 32 spans two warps);
  - layout conversions at store time, for the fp8 main output and the small compressed outputs.
- **32×32 MFMA configs** cut the LDS writes from 16–20 to 6–10, but their mainloop is slower, so 16×16 wins in every case except skinny-K mxquant.
- **Spills:** mxquant spills 54–62 registers in the fastest 256×256 config.
