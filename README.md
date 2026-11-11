# Bonsai Image 4B (1-bit / ternary FLUX.2 Klein) evaluation

Independent GenEval audit of PrismML's Bonsai Image 4B, run on Modal (A10G for generation, T4 for scoring), stock `diffusers` with the *unpacked FP16* weights. Date: 2026-11-11/12. This is an in-progress study, not a finished paper.

## Setup
- Pipeline: `Flux2KleinPipeline`, 4 steps, guidance 1.0, bf16, same seeds across systems (seed = `s*100003 + prompt_idx`).
- Benchmark: official GenEval (553 prompts, Mask2Former + OpenCLIP scorer), 512px, 4 samples/prompt. 1024px runs use 2 samples/prompt.
- CIs: 95% bootstrap over prompts (2000 resamples); gaps are paired against the reference at the same resolution.
- Repos: `black-forest-labs/FLUX.2-klein-4B`, `prism-ml/bonsai-image-binary-4B-unpacked`, `prism-ml/bonsai-image-ternary-4B-unpacked`.

## Results (GenEval overall, 512px)
| System | Overall | 95% CI | Counting | Position |
|---|---|---|---|---|
| Klein 4B, FP16 text encoder | 0.824 | 0.799-0.848 | 0.797 | 0.642 |
| Klein 4B, HQQ-int4 text encoder | 0.829 | 0.806-0.852 | 0.825 | 0.635 |
| Klein 4B, NF4 DiT (1.94 GB) | 0.804 | 0.778-0.828 | 0.784 | 0.610 |
| Ternary | 0.742 | 0.717-0.768 | 0.569 | 0.490 |
| Ternary, HQQ encoder | 0.745 | 0.719-0.769 | 0.631 | 0.490 |
| 1-bit | 0.645 | 0.621-0.671 | 0.466 | 0.350 |
| 1-bit, HQQ encoder | 0.625 | 0.601-0.651 | 0.456 | 0.318 |
| Klein 4B @1024px (2 samples) | 0.833 | 0.807-0.856 | 0.875 | 0.670 |
| 1-bit @1024px (2 samples) | 0.706 | 0.676-0.734 | 0.637 | 0.430 |

Full table: `results/table.csv`; paired gaps: `results/gaps.csv`. Vendor-reported: Klein 0.819, ternary 0.723, 1-bit 0.671.
Mean pairwise LPIPS across seeds (diversity): ref 0.463, NF4 0.471, ternary 0.532, 1-bit 0.549 (not run for the HQQ and 1024px runs).

## Paired gaps vs the reference at the same resolution (GenEval overall, 95% CI)
| Comparison | Gap | CI |
|---|---|---|
| 1-bit | -0.179 | -0.204 to -0.155 |
| Ternary | -0.082 | -0.102 to -0.063 |
| NF4 | -0.020 | -0.031 to -0.009 |
| Ref + HQQ encoder | +0.004 | -0.008 to +0.018 |
| 1-bit + HQQ encoder | -0.199 | -0.224 to -0.173 |
| Ternary + HQQ encoder | -0.080 | -0.099 to -0.060 |
| 1-bit @1024px | -0.127 | -0.155 to -0.100 |

Per-category 512px scores (single / two / counting / colors / position / color attr):
| System | Single | Two | Count | Colors | Pos | ColorAttr |
|---|---|---|---|---|---|---|
| Ref | 0.994 | 0.937 | 0.797 | 0.894 | 0.642 | 0.682 |
| NF4 | 1.000 | 0.932 | 0.784 | 0.859 | 0.610 | 0.640 |
| Ternary | 1.000 | 0.896 | 0.569 | 0.875 | 0.490 | 0.623 |
| 1-bit | 0.984 | 0.715 | 0.466 | 0.843 | 0.350 | 0.512 |
| Vendor 1-bit | 0.990 | 0.720 | 0.590 | 0.850 | 0.420 | 0.520 |

Latency/VRAM on A10G (unpacked FP16 path, so not representative of Bonsai kernels): ~1.1 s/img, 16.7 GB peak for ref, ternary and 1-bit; NF4 1.19 s/img, 11.1 GB.

## Status of the six research questions
| Q | Status |
|---|---|
| Q1 reproduce vendor numbers | Done: ref 0.824 vs 0.819; 1-bit 0.645 vs 0.671; ternary 0.742 vs 0.723 |
| Q2 per-category loss | Done with CIs for ref/NF4/ternary/1-bit (vendor already reports categories) |
| Q3 512 vs 1024px | Point estimate only; needs a direct paired test |
| Q4 1-bit vs ordinary quantisation | Partial: NF4 only, and NF4 (1.94 GB) is 2x larger than 1-bit, so not matched. No valid INT8 |
| Q5 text-encoder vs DiT | Factorial run (3 DiTs x FP16/HQQ encoder); 1-bit interaction not yet tested |
| Q6 diversity | LPIPS for ref/NF4/ternary/1-bit only; unconditioned on correctness |

## Findings and their firmness
1. Loss is concentrated in counting and position (firm; the vendor whitepaper already reports categories, this adds CIs).
2. A 4-bit text encoder costs the reference nothing (+0.004, CI -0.008..+0.018) and ternary ~nothing (firm). For 1-bit it is -0.020, **not tested for significance**.
3. The whitepaper's benchmarks pair Bonsai + compressed encoder against Klein + FP16 encoder (Appendix B), a confound that looks harmless at the reference.
4. The 1-bit gap is smaller at 1024px (-0.127 vs -0.179). Weak until a direct paired test is run (4 vs 2 samples per prompt).
5. My 1-bit counting (0.466) is below the vendor's (0.590). Unexplained: unpacked weights vs deployed pack, or seeds.
6. 1-bit diversity is not lower than the reference by LPIPS. Confounded by prompt-following; needs conditioning on correct images.

## Caveats and things that went wrong (read these)
- The three "unpacked" repos ship **byte-identical** FP16 text encoders. My first text-encoder swap runs were therefore no-ops (`flagged/ref_teBin_r512`: identical score, which doubles as a determinism check).
- The text encoder in the Q5 cells is **my own HQQ int4 (group size 64)**, not Prism's exact pack.
- `flagged/ref_int8_r512`: bitsandbytes LLM.int8 produced pure-noise images (score 0.002). **Invalid; do not cite.** A replacement (own per-channel weight-only INT8) was started but killed, so there is **no valid INT8 row**.
- The `dit_gb` column in `results/table.csv` is unreliable for the unpacked 1-bit/ternary runs (they are stored at FP16, 7.75 GB). The paper-relevant sizes are the vendor's (0.93 GB 1-bit, 1.21 GB ternary); only NF4 (1.94 GB) is measured here.
- Unpacked FP16 weights show no speed/memory benefit by construction; this study does not measure Gemlite/MLX efficiency.
- Not done: HPSv3, DPG-Bench, a ~1 GB-size baseline (needed for a fair "1-bit vs ordinary quantisation" test), LPIPS for HQQ/1024px runs, a direct paired test for the Q5 interaction and the resolution effect.

## Next steps (in order of value)
1. Paired bootstrap tests for the Q5 interaction (1-bit FP16 vs HQQ encoder) and the resolution effect (needs matched 2-sample subsets). Free, local, `analyze.py` is the starting point.
2. Add a ~1 GB baseline (e.g. 2-bit post-training quantisation of Klein) so Q4 can be answered at matched size; rerun a valid INT8 (own per-channel weight-only INT8 passed its smoke test; the full run was stopped, est. ~$1.2 / ~1.5 h on A10G).
3. Run the vendor's Gemlite pack to resolve the 1-bit counting discrepancy (0.466 vs 0.590): unpacked weights vs deployed pack, or seeds.
4. LPIPS for HQQ and 1024px runs, and LPIPS restricted to prompts passed by the model (a few cents on Modal).
5. DPG-Bench (and HPSv3) so claims do not rest on GenEval alone (est. $10-20 plus pipeline build time).
6. Writeup: frame as a reproducibility/ablation audit for an efficiency or reproducibility workshop; strongest claim is "loss is a DiT effect, the vendor's encoder confound is harmless where tested".

## Layout
- `code/` generation (`gen.py`), scoring (`score.py`), diversity (`div.py`), analysis (`analyze.py`), launch scripts
- `prompts/` the 553 official GenEval prompts
- `results/<run>/` `summary.json`, per-image `results.jsonl`, `stats.json` (latency, peak VRAM), `div_per_prompt.json` where run
- `flagged/` invalid or no-op runs, kept for transparency
- `images_sample/` first prompt of each GenEval category x all seeds x each system; the full image set stays in the Modal volume `bonsai-out`

## Cost
About $15-17 of Modal GPU time (estimate from rates x measured runtime, not read from billing).
