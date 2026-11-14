# Bonsai Image 4B (1-bit / ternary FLUX.2 Klein) evaluation

Independent GenEval audit of PrismML's Bonsai Image 4B, run on Modal (A10G generation, T4 scoring), stock `diffusers` with the *unpacked FP16* weights. 2026-11-11/12. Experiments for Q1-Q6 are complete on GenEval; this is a study write-up, not a finished paper.

## Setup
- Pipeline: `Flux2KleinPipeline`, 4 steps, guidance 1.0, bf16, identical seeds across systems (seed = `s*100003 + prompt_idx`).
- Benchmark: official GenEval (553 prompts; Mask2Former + OpenCLIP scorer), 512px, 4 samples/prompt (seeds 0-3). 1024px runs use 2 samples/prompt. A second seed set (4-7) was run for the encoder replication.
- CIs: 95% bootstrap over prompts. Gaps and interactions are paired (same prompts), which is more sensitive than comparing two separate intervals.
- Repos: `black-forest-labs/FLUX.2-klein-4B`, `prism-ml/bonsai-image-binary-4B-unpacked`, `prism-ml/bonsai-image-ternary-4B-unpacked`; Prism's encoder pack from `prism-ml/bonsai-image-binary-4B-gemlite-1bit` (`text_encoder-hqq-4bit`).

## Results: GenEval overall, 512px
| System | DiT size | Overall | 95% CI | Counting | Position |
|---|---|---|---|---|---|
| Klein 4B, FP16 encoder | 7.75 GB | 0.824 | 0.799-0.848 | 0.797 | 0.642 |
| Klein 4B, INT8 (own per-channel weight-only) | 3.88 GB | 0.825 | 0.802-0.849 | 0.819 | 0.623 |
| Klein 4B, NF4 | 1.94 GB | 0.804 | 0.778-0.828 | 0.784 | 0.610 |
| Ternary | 1.21 GB* | 0.742 | 0.717-0.768 | 0.569 | 0.490 |
| 1-bit | 0.93 GB* | 0.645 | 0.621-0.671 | 0.466 | 0.350 |
| Klein 4B, my HQQ-int4 encoder | 7.75 GB | 0.829 | 0.806-0.852 | 0.825 | 0.635 |
| Klein 4B, Prism's HQQ encoder | 7.75 GB | 0.823 | 0.799-0.848 | 0.791 | 0.627 |
| Ternary, my HQQ encoder | 1.21 GB* | 0.745 | 0.719-0.769 | 0.631 | 0.490 |
| 1-bit, my HQQ encoder | 0.93 GB* | 0.625 | 0.601-0.651 | 0.456 | 0.318 |
| 1-bit, Prism's HQQ encoder | 0.93 GB* | 0.628 | 0.603-0.653 | 0.453 | 0.315 |
| Klein 4B @1024px (2 samples) | 7.75 GB | 0.833 | 0.807-0.856 | 0.875 | 0.670 |
| 1-bit @1024px (2 samples) | 0.93 GB* | 0.706 | 0.676-0.734 | 0.637 | 0.430 |

\* Vendor-reported deployed sizes. The unpacked runs here are stored at FP16 (7.75 GB); only INT8 and NF4 sizes are measured. Vendor GenEval: Klein 0.819, ternary 0.723, 1-bit 0.671.

Per-category 512px (single / two / counting / colors / position / color attr):
| System | Single | Two | Count | Colors | Pos | ColorAttr |
|---|---|---|---|---|---|---|
| Ref | 0.994 | 0.937 | 0.797 | 0.894 | 0.642 | 0.682 |
| INT8 | 0.994 | 0.944 | 0.819 | 0.894 | 0.623 | 0.678 |
| NF4 | 1.000 | 0.932 | 0.784 | 0.859 | 0.610 | 0.640 |
| Ternary | 1.000 | 0.896 | 0.569 | 0.875 | 0.490 | 0.623 |
| 1-bit | 0.984 | 0.715 | 0.466 | 0.843 | 0.350 | 0.512 |
| Vendor 1-bit | 0.990 | 0.720 | 0.590 | 0.850 | 0.420 | 0.520 |

Speed/VRAM on A10G (unpacked path, NOT representative of Bonsai kernels): ~1.1 s/img and 16.7 GB peak for ref/ternary/1-bit; NF4 1.19 s/img, 11.1 GB; INT8 1.41 s/img, 12.8 GB (dequant-on-the-fly, unfused).

Diversity, mean pairwise LPIPS across seeds (higher = more diverse): ref 0.463, NF4 0.471, ternary 0.532, 1-bit 0.549; with my HQQ encoder 0.469 / 0.539 / 0.553 (ref/ternary/1-bit); at 1024px ref 0.464, 1-bit 0.517.

## Paired tests (95% CI; `results/paired.json`, `results/paired2.json`)
Gaps vs reference, same resolution:
| Comparison | Gap | CI |
|---|---|---|
| 1-bit | -0.179 | -0.204 to -0.155 |
| Ternary | -0.082 | -0.102 to -0.063 |
| NF4 | -0.020 | -0.031 to -0.009 |
| INT8 | +0.001 | -0.005 to +0.007 |
| 1-bit @1024px | -0.127 | -0.155 to -0.100 |

**Encoder effect (4-bit text encoder vs FP16), replicated:**
| Setting | 1-bit | Reference |
|---|---|---|
| My HQQ, seeds 0-3 | -0.020 (-0.034 to -0.005) | +0.004 (-0.008 to +0.017) |
| Prism's pack, seeds 0-3 | -0.017 (-0.031 to -0.004) | -0.001 (-0.012 to +0.010) |
| Prism's pack, seeds 4-7 (fresh samples) | -0.019 (-0.037 to -0.001) | -0.003 (-0.016 to +0.010) |
| Prism's pack, pooled 8 seeds | **-0.018 (-0.030 to -0.007)** | -0.002 (-0.011 to +0.006) |

Interaction (1-bit effect minus reference effect), Prism's pack: seeds 0-3 -0.016 (-0.033 to +0.001); seeds 4-7 -0.016 (-0.038 to +0.006); pooled -0.016 (-0.031 to -0.001). Ternary: +0.003 with my HQQ (no effect).

Other paired tests: resolution effect (gap at 1024px minus gap at 512px, matched seeds 0,1) +0.049 (+0.015 to +0.082). Diversity on prompts both models get fully right: 1-bit minus ref +0.085 LPIPS (n=209, +0.075 to +0.096), ternary +0.074 (n=295), NF4 +0.007 (n=347).

## Status of the six research questions
| Q | Status |
|---|---|
| Q1 reproduce vendor | Done. ref 0.824 vs 0.819, ternary 0.742 vs 0.723, 1-bit 0.645 vs 0.671 (low; counting 0.466 vs vendor 0.590, unexplained) |
| Q2 per-category loss | Done with CIs. Counting, position and two-object collapse; single object and colors barely move |
| Q3 512 vs 1024px | Done, matched-seed paired test: the 1-bit gap narrows at 1024px (+0.049, CI +0.015 to +0.082) |
| Q4 1-bit vs ordinary quantisation | Partial. INT8 and NF4 are cheap (-0.00, -0.02 GenEval) down to 1.94 GB. No baseline near 1 GB, so no matched-size comparison |
| Q5 encoder vs DiT | Done and replicated. A 4-bit encoder costs the 1-bit DiT about 0.018, and the full-precision and ternary DiTs nothing detectable |
| Q6 diversity | Done. 1-bit and ternary score higher LPIPS diversity than ref, also on prompts both get right. Higher LPIPS is not evidence of better quality |

## Findings and their firmness
1. **Loss is compositional** (firm; vendor reports categories, this adds paired CIs).
2. **The encoder effect is specific to the 1-bit DiT** (replicated on Prism's real pack and on a fresh seed set; pooled CI excludes zero). The whitepaper compares Bonsai + compressed encoder against Klein + FP16 encoder, so part of its 1-bit gap is the encoder. The interaction versus the reference is borderline when split by seed set and excludes zero only pooled.
3. **The 512px protocol penalises 1-bit more than native 1024px** (matched-seed paired test).
4. **Ordinary quantisation is cheap to ~2 GB**; INT8 is lossless on GenEval, NF4 costs 0.02.
5. **1-bit is not less diverse** than the reference by LPIPS, even restricted to prompts both pass.
6. **My 1-bit counting (0.466) is far below the vendor's (0.590)**: unexplained (unpacked weights vs deployed pack, or seed/protocol difference).

## Caveats (read these)
- The seed-set replication re-samples images for the **same 553 prompts**; it shows the result is not sampling noise, not that it generalises to other prompt sets.
- Roughly a dozen paired tests were run; the encoder effect's CI lower edge is close to zero in the split seed sets (-0.001 to -0.004). No multiple-comparison correction was applied.
- The three "unpacked" repos ship **byte-identical** FP16 text encoders, so swapping encoders between them is a no-op (`flagged/ref_teBin_r512` scored identically to the reference; this doubles as a determinism check).
- `flagged/ref_int8_r512`: bitsandbytes LLM.int8 produced pure-noise images (0.002). **Invalid, do not cite.** The valid INT8 row uses my own per-channel weight-only quantiser.
- Two encoders are used: my own HQQ int4 (group size 64, via the `hqq` library) and Prism's shipped `qmodel.pt` loaded with `hqq`'s `AutoHQQHFModel.from_quantized`. Prism's pack was not run through their Gemlite backend.
- `dit_gb` in `results/table.csv` is unreliable for unpacked 1-bit/ternary (stored FP16). Use the vendor sizes above.
- Unpacked FP16 weights show no speed/memory benefit by construction; Gemlite/MLX efficiency is not measured here.
- Not done: HPSv3, DPG-Bench (the vendor also reports these), a ~1 GB-size baseline, running Prism's Gemlite pack to explain the counting discrepancy, LPIPS for the Prism/INT8/seed-4-7 runs.

## Next steps (in order of value)
1. A baseline near 1 GB (e.g. 2-bit post-training quantisation of Klein) so Q4 can be tested at matched size.
2. Run Prism's Gemlite pack to resolve the 1-bit counting discrepancy (0.466 vs 0.590).
3. Add DPG-Bench (and HPSv3) so claims do not rest on GenEval alone (est. $10-20 plus pipeline build time), and a different prompt set to test generalisation of the encoder effect.
4. Writeup: frame as a reproducibility/ablation audit for an efficiency or reproducibility workshop. Strongest claim: the vendor's encoder confound is not harmless at 1-bit (about 0.018), while quantised Klein is near-lossless to about 2 GB.

## Round 2 (2026-11-12/13): snapshot, work in progress
Everything here is **preliminary** unless a CI is given. Lesion and autoguidance runs use 1 sample per prompt (553 images); CFG runs use 2. Code in `code/round2/`, results in `results/round2/`.

**True CFG on the distilled 1-bit model recovers GenEval (survives its controls so far).** Pipeline default ignores `guidance_scale` for distilled models; we switched `is_distilled` off and used a negative prompt of "" (matched seeds 0-1, paired bootstrap over prompts):
| Comparison | Estimate (95% CI) |
|---|---|
| CFG scale 1.5 / 2 / 3 on 1-bit vs no CFG | +0.049 (0.029, 0.069) / +0.093 (0.068, 0.118) / +0.102 (0.077, 0.126) |
| CFG scale 2 on reference vs no CFG | +0.034 (0.017, 0.051) |
| Interaction (1-bit gain minus reference gain), scale 2 | +0.058 (0.028, 0.087) |
| Plain 8-step 1-bit minus plain 4-step (compute control) | +0.003 (-0.016, +0.023) |
| CFG 2 minus plain 8-step | +0.090 (0.065, 0.114) |
Per-category gain at scale 3: color attribution +0.21, two objects +0.15, counting +0.15, colors +0.09, **position only +0.02**. LPIPS diversity falls toward the reference with CFG (1-bit 0.549 -> 0.466 at scale 3; reference 0.465 -> 0.418 at scale 2). CFG does not close the gap (1-bit+CFG 0.744 vs reference+CFG 0.850).

**Autoguidance with the 1-bit model as the weak model does not help.** v = v_ref + w (v_ref - v_bin): w=0.5/1/2 differ from Klein by +0.001/+0.006/+0.008 (all CIs include 0); plain 8-step Klein matches (-0.002).

**Lesion study (tensor swaps between Klein and Bonsai).** Sign agreement between Klein and Bonsai binarised tensors is 92.6% on average (81-99%); Bonsai starts from Klein's signs and then trains (no tensor is identical, including the small FP16 ones). Restoring Klein tensors into 1-bit never rescues: every class scores below plain 1-bit (e.g. restoring only the non-binarised "other" tensors: 0.039). Reverse direction (binarise one class of Klein with Bonsai's tensors, seed 0): damage per parameter is roughly 5-10x higher in the 5 double-stream blocks, text side especially (text-stream MLP -0.47 from 11% of the parameters), but several swaps cost more than the entire 1-bit gap, which indicates incompatible mixing of co-trained weights rather than clean sensitivity. Suggestive only; per-category localisation was not tested.

**Ordinary quantisation near 1-bit size.** 1-bit g128 plus FP16 small tensors is 0.91 GB. Ordinary 2-bit PTQ is about 1.4-1.5 GB. Data-free HQQ 2-bit (g128) collapses to noise (GenEval 0.000, 1 sample). HQQ 3-bit (g64, about 1.9 GB) scores 0.808 vs 0.821 for the reference run in fp16, so no ordinary quantiser we tried reaches 1-bit size with usable quality; a like-for-like size comparison remains open.

**Environment drift.** The Modal image installs `diffusers` from git HEAD, which drifted during the project (same seed gives different images). GenEval is unaffected within noise: reference 0.826 today vs 0.824 originally; 1-bit 0.644 vs 0.645. The commit was not pinned for the earlier runs.

**Vendor kernels.** Their Gemlite pack (`transformer-gemlite-int1/state_dict.pt`) loads as plain tensors (bit-packed 1-bit weights, per-group scales and zeros), so it is loadable with the public `gemlite` library, but this was not done. The pack computes in fp16; our runs use bf16. The Gemlite run above and an fp16 rerun of the unpacked weights do not explain our lower 1-bit counting score (0.466 vs vendor 0.590): 1-bit overall is 0.646 in fp16 vs 0.645 in bf16, reference 0.821 (fp16) vs 0.824.

**DPG-Bench.** The official ELLA scorer (mPLUG judge) was made to run (the judge model's files were fetched from ModelScope's public API and stored on the Modal volume; the official script skips the first CSV row, so 1,064 of 1,065 prompts are scored). 1024px, 1 image per prompt, generation on A10G, judge on T4. Paired bootstrap over prompts (4000 resamples).

| System | DPG score | Delta vs reference (95% CI) | Vendor-reported |
|---|---|---|---|
| Klein 4B reference | 85.85 | n/a | 85.3 |
| Ternary | 85.10 | -0.74 (-1.62, +0.08) | 85.1 |
| 1-bit | 83.36 | -2.48 (-3.46, -1.51) | 82.2 |
| NF4 | 85.69 | -0.16 (-0.83, +0.55) | not reported |

1-bit vs ternary: -1.74 (-2.69, -0.75). Ternary and NF4 are indistinguishable from the reference; 1-bit is significantly worse, by far less than on GenEval counting. Single image per prompt, so image-level noise is part of the CI. Per-item scores in `results/round2/dpg/`.

**Vendor kernels (Gemlite) and Prism's own inference loop.** Ran Prism's published CUDA path (`image-studio` `backend_gpu.diffusion_forward`, packed 1-bit transformer through gemlite, HQQ-gemlite text encoder, fp16 stream) on the full GenEval set (512px, 4 seeds, A10G generation, T4 scoring), plus our unpacked fp16 weights through the same loop.

| System | GenEval overall | Counting | s/img (A10G) | Peak GPU mem |
|---|---|---|---|---|
| Our diffusers pipeline, 1-bit unpacked (bf16) | 0.645 | 0.466 | n/a | n/a |
| Prism loop, unpacked fp16 | 0.641 | 0.497 | 1.20 | 11.4 GB |
| Prism loop, Gemlite packed | 0.641 | 0.488 | 1.78 (includes first-shape autotune) | 4.8 GB |
| Vendor-reported | n/a | 0.590 | n/a | n/a |

Paired differences (overall, 95% CI): Gemlite minus unpacked-in-same-loop -0.000 (-0.004, +0.003); Gemlite minus our pipeline -0.004 (-0.022, +0.014); reference minus Gemlite +0.184 (+0.160, +0.209). The kernels and the inference loop reproduce our numbers, so they do not explain the gap to the vendor's counting score (0.488 here vs 0.590 reported); the remaining candidates are the vendor's evaluation protocol (seeds, prompt set, sampling) and noise. Speed figures are indicative only (single A10G, no warm-up control).

## Layout
- `code/` generation (`gen.py`), scoring (`score.py`), diversity (`div.py`), analysis (`analyze.py`, `paired.py`, `paired2.py`), launch scripts (`run_all.sh`, `run_q5.sh`, `run_repl.sh`)
- `prompts/` the 553 official GenEval prompts
- `results/<run>/` `summary.json`, per-image `results.jsonl`, `stats.json`, `div_per_prompt.json` where run; `results/table.csv`, `gaps.csv`, `paired.json`, `paired2.json`
- `flagged/` invalid or no-op runs, kept for transparency
- `images_sample/` first prompt of each GenEval category x all seeds x each of 9 systems; the full image set stays in the Modal volume `bonsai-out`

## Cost
About $30 of Modal GPU time in total (estimate from rates x runtime, not read from billing; includes the discarded runs).
