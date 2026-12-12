# Bonsai Image 4B: an independent audit

Code, raw results and per-image scores for an independent evaluation of PrismML's Bonsai Image 4B (1-bit and ternary FLUX.2 Klein 4B) against the full-precision FLUX.2 Klein 4B and ordinary post-training quantisation. All runs were on Modal (A10G generation, T4 scoring), 2026-11-11 to 2026-11-14.

Status: experiments complete; this repo is the reproducibility package for the accompanying preprint. Numbers below are the ones the paper cites.

## Summary
| # | Finding | Firmness |
|---|---|---|
| 1 | Ternary loses about 0.08 GenEval, 1-bit about 0.18 (paired CIs exclude zero). The loss is compositional: counting, position and two-object collapse; single object and colour barely move. | Firm |
| 2 | On DPG-Bench the loss is much smaller: ternary and NF4 are indistinguishable from the reference, 1-bit is -2.5 points. | Firm (1 image/prompt) |
| 3 | Prism's own CUDA path (packed Gemlite 1-bit, their inference loop) reproduces our 1-bit GenEval numbers (0.641 vs 0.645); kernels, loop and fp16 vs bf16 do not explain our lower counting score (0.49 vs vendor 0.590). The gap to the vendor's counting number is unexplained. | Firm; cause open |
| 4 | A 4-bit text encoder costs the 1-bit denoiser about 0.018 GenEval and the full-precision and ternary denoisers nothing detectable (replicated on Prism's own pack and a second seed set). | Moderate |
| 5 | True CFG on the guidance-distilled 1-bit model recovers about +0.09 GenEval (survives a compute-matched 8-step control), helps counting and colour attribution but not position, and does not close the gap. | Moderate |
| 6 | Autoguidance with the 1-bit model as weak model gives no benefit. | Moderate (null) |
| 7 | Ordinary quantisation is near-lossless to about 2 GB (INT8 0.825, NF4 0.804, HQQ 3-bit 0.808); ordinary 2-bit collapses. No ordinary baseline exists at 1-bit size. | Firm; matched-size comparison open |
| 8 | Lesion study (tensor swaps between Klein and Bonsai): restoring Klein tensors never rescues 1-bit; reverse swaps are dominated by incompatible-weights effects. | Suggestive only (1 sample/prompt) |

## Setup
- Pipeline: `Flux2KleinPipeline` (diffusers), 4 steps, guidance 1.0, bf16 unless stated, identical seeds across systems (seed = `s*100003 + prompt_idx`). The `diffusers` install came from git HEAD and was **not pinned**; a drift check shows no effect on scores (reference 0.826 vs 0.824, 1-bit 0.644 vs 0.645).
- GenEval: official 553 prompts, Mask2Former + OpenCLIP scorer, 512px, 4 samples per prompt (seeds 0-3). 1024px runs use 2 samples. A second seed set (4-7) was used for the encoder replication.
- DPG-Bench: official ELLA scorer (mPLUG judge), 1064 scored prompts, 1024px, 1 image per prompt.
- CIs: 95% paired bootstrap over prompts (resampling within category; overall = mean of the six category means), 2000-4000 resamples. Many paired tests were run (round 1 about a dozen, round 2 more); no multiple-comparison correction.
- Weights: `black-forest-labs/FLUX.2-klein-4B`, `prism-ml/bonsai-image-{binary,ternary}-4B-unpacked` (FP16 files holding binary/ternary values), Prism's encoder and Gemlite packs from `prism-ml/bonsai-image-binary-4B-gemlite-1bit`.

## Results
### GenEval overall, 512px
| System | DiT size | Overall | 95% CI | Counting | Position |
|---|---|---|---|---|---|
| Klein 4B, FP16 encoder | 7.75 GB | 0.824 | 0.799-0.848 | 0.797 | 0.642 |
| Klein 4B, INT8 (own per-channel weight-only) | 3.88 GB | 0.825 | 0.802-0.849 | 0.819 | 0.623 |
| Klein 4B, NF4 | 1.94 GB | 0.804 | 0.778-0.828 | 0.784 | 0.610 |
| Klein 4B, HQQ 3-bit g64 | about 1.9 GB | 0.808 | n/a | n/a | n/a |
| Ternary | 1.21 GB* | 0.742 | 0.717-0.768 | 0.569 | 0.490 |
| 1-bit | 0.93 GB* | 0.645 | 0.621-0.671 | 0.466 | 0.350 |
| 1-bit, Prism loop, unpacked fp16 | 0.93 GB* | 0.641 | n/a | 0.497 | 0.360 |
| 1-bit, Prism loop, Gemlite packed | 0.93 GB* | 0.641 | n/a | 0.488 | 0.363 |
| Klein 4B @1024px (2 samples) | 7.75 GB | 0.833 | 0.807-0.856 | 0.875 | 0.670 |
| 1-bit @1024px (2 samples) | 0.93 GB* | 0.706 | 0.676-0.734 | 0.637 | 0.430 |

\* Vendor-reported deployed sizes. Unpacked runs are stored at FP16 (7.75 GB); only INT8, NF4 and HQQ sizes are measured. Vendor GenEval: Klein 0.819, ternary 0.723, 1-bit 0.671. Ordinary HQQ 2-bit collapses to noise (0.000, 1 sample).

Consistency note (unresolved): the vendor 1-bit per-category row in the next table averages to 0.682 under the aggregation rule above, not the 0.671 overall. If 0.671 is correct, vendor counting would be about 0.526 rather than 0.590. The 0.590 is unverified against vendor source; treat the vendor counting gap as uncertain until checked.

The two "Prism loop" rows also use Prism's HQQ 4-bit text encoder and VAE (`code/gl.py`), while the diffusers baseline uses the FP16 encoder. Their difference from the baseline therefore mixes loop, encoder and VAE effects.

Per-category (single / two / counting / colors / position / colour attribution):
| System | Single | Two | Count | Colors | Pos | ColorAttr |
|---|---|---|---|---|---|---|
| Ref | 0.994 | 0.937 | 0.797 | 0.894 | 0.642 | 0.682 |
| INT8 | 0.994 | 0.944 | 0.819 | 0.894 | 0.623 | 0.678 |
| NF4 | 1.000 | 0.932 | 0.784 | 0.859 | 0.610 | 0.640 |
| Ternary | 1.000 | 0.896 | 0.569 | 0.875 | 0.490 | 0.623 |
| 1-bit | 0.984 | 0.715 | 0.466 | 0.843 | 0.350 | 0.512 |
| Vendor 1-bit | 0.990 | 0.720 | 0.590 | 0.850 | 0.420 | 0.520 |

Paired gaps vs the reference (same resolution): 1-bit -0.179 (-0.204, -0.155); ternary -0.082 (-0.102, -0.063); NF4 -0.020 (-0.031, -0.009); INT8 +0.001 (-0.005, +0.007); 1-bit @1024px -0.127 (-0.155, -0.100). The 1-bit gap narrows at 1024px: +0.049 (+0.015, +0.082), matched seeds 0-1.

### Vendor path (Gemlite) check
Prism's published CUDA path (`image-studio` `backend_gpu.diffusion_forward`: packed 1-bit transformer through Gemlite, HQQ-Gemlite text encoder, fp16 stream) on the full GenEval set (512px, 4 seeds), plus our unpacked fp16 weights through the same loop.

| System | Overall | Counting | s/img (A10G) | Peak GPU mem |
|---|---|---|---|---|
| Our diffusers pipeline, 1-bit unpacked (bf16) | 0.645 | 0.466 | n/a | n/a |
| Prism loop, unpacked fp16 | 0.641 | 0.497 | 1.20 | 11.4 GB |
| Prism loop, Gemlite packed | 0.641 | 0.488 | 1.78 (includes first-shape autotune) | 4.8 GB |
| Vendor-reported | n/a | 0.590 | n/a | n/a |

Paired (overall): Gemlite minus unpacked-in-same-loop -0.000 (-0.004, +0.003); Gemlite minus our pipeline -0.004 (-0.022, +0.014); reference minus Gemlite +0.184 (+0.160, +0.209). Speed is indicative only (single A10G, no warm-up control). Also fp16 vs bf16: 1-bit 0.646 vs 0.645, reference 0.821 vs 0.824.

### DPG-Bench (1024px, 1 image per prompt)
| System | DPG score | Delta vs reference (95% CI) | Vendor-reported |
|---|---|---|---|
| Klein 4B reference | 85.85 | n/a | 85.3 |
| Ternary | 85.10 | -0.74 (-1.62, +0.08) | 85.1 |
| 1-bit | 83.36 | -2.48 (-3.46, -1.51) | 82.2 |
| NF4 | 85.69 | -0.16 (-0.83, +0.55) | not reported |

1-bit vs ternary: -1.74 (-2.69, -0.75). The mPLUG judge files were fetched from ModelScope's public API (no account or token); the official script skips the first CSV row.

### Text-encoder ablation (4-bit encoder vs FP16)
| Setting | 1-bit | Reference |
|---|---|---|
| My HQQ int4, seeds 0-3 | -0.020 (-0.034, -0.005) | +0.004 (-0.008, +0.017) |
| Prism's pack, seeds 0-3 | -0.017 (-0.031, -0.004) | -0.001 (-0.012, +0.010) |
| Prism's pack, seeds 4-7 (fresh samples) | -0.019 (-0.037, -0.001) | -0.003 (-0.016, +0.010) |
| Prism's pack, pooled 8 seeds | **-0.018 (-0.030, -0.007)** | -0.002 (-0.011, +0.006) |

Interaction (1-bit effect minus reference effect), pooled: -0.016 (-0.031, -0.001); borderline when split by seed set. Ternary: +0.003 with my HQQ (none). The three unpacked repos ship byte-identical FP16 encoders, so swapping encoders between repos is a no-op (`flagged/ref_teBin_r512`).

### Guidance experiments on the distilled 1-bit model (matched seeds 0-1)
The pipeline ignores `guidance_scale` for distilled models; we set `is_distilled=False` with an empty negative prompt.

| Comparison | Estimate (95% CI) |
|---|---|
| CFG 1.5 / 2 / 3 on 1-bit vs no CFG | +0.049 (0.029, 0.069) / +0.093 (0.068, 0.118) / +0.102 (0.077, 0.126) |
| CFG 2 on reference vs no CFG | +0.034 (0.017, 0.051) |
| Interaction (1-bit gain minus reference gain), scale 2 | +0.058 (0.028, 0.087) |
| Plain 8-step 1-bit minus plain 4-step (compute control) | +0.003 (-0.016, +0.023) |
| CFG 2 minus plain 8-step | +0.090 (0.065, 0.114) |

At scale 3: colour attribution +0.21, two objects +0.15, counting +0.15, colors +0.09, position +0.02. CFG does not close the gap (1-bit+CFG 0.744 vs reference+CFG 0.850) and lowers LPIPS diversity (1-bit 0.549 -> 0.466 at scale 3).
Autoguidance, v = v_ref + w (v_ref - v_bin): w = 0.5/1/2 differ from Klein by +0.001/+0.006/+0.008 (all CIs include 0); plain 8-step Klein -0.002.

### Lesion study (tensor swaps, 1 sample/prompt)
Sign agreement between Klein and Bonsai binarised tensors is 92.6% on average (81-99%); Bonsai starts from Klein's signs and trains on. Restoring Klein tensors into 1-bit never rescues (every class scores below plain 1-bit; restoring only the non-binarised "other" tensors: 0.039). Reverse (binarise one Klein class with Bonsai's tensors, seed 0): per-parameter damage is roughly 5-10x higher in the 5 double-stream blocks (text-stream MLP -0.47 from 11% of the parameters), but several swaps cost more than the entire 1-bit gap, which points to incompatible mixing of co-trained weights, not clean sensitivity. No per-category localisation.

### Diversity (mean pairwise LPIPS across seeds, higher = more diverse)
Ref 0.463, NF4 0.471, ternary 0.532, 1-bit 0.549 (1024px: ref 0.464, 1-bit 0.517). On prompts both models get fully right: 1-bit minus ref +0.085 (n=209, +0.075 to +0.096), ternary +0.074 (n=295), NF4 +0.007 (n=347). Higher LPIPS is not evidence of better quality.

### Research questions
| Q | Status |
|---|---|
| Q1 reproduce vendor | Reference, ternary and DPG reproduce. 1-bit overall is lower (0.645 vs 0.671; counting 0.47-0.49 vs 0.590) and is **not** explained by kernels, inference loop or precision |
| Q2 per-category loss | Done with paired CIs |
| Q3 512 vs 1024px | Done; 1-bit gap narrows at 1024px |
| Q4 1-bit vs ordinary quantisation | Partial: INT8/NF4/HQQ-3-bit near-lossless to about 2 GB; 2-bit collapses; no matched-size baseline |
| Q5 encoder vs DiT | Done and replicated |
| Q6 diversity | Done |

## Caveats
- The seed replication re-samples images for the **same 553 prompts**; it shows the result is not sampling noise, not that it generalises to other prompt sets.
- The encoder interaction vs the reference is borderline when split by seed set (excludes zero only pooled).
- `flagged/ref_int8_r512`: bitsandbytes LLM.int8 produced pure-noise images (0.002). **Invalid, do not cite.** The valid INT8 row uses a per-channel weight-only round-to-nearest quantiser written for this audit.
- `dit_gb` in `results/analysis/table.csv` is unreliable for unpacked 1-bit/ternary (stored FP16); use the vendor sizes.
- Unpacked weights give no speed or memory benefit by construction. Gemlite speed/memory above is from a single A10G, not a rigorous benchmark; the MLX path is not tested.
- Lesion study and autoguidance use 1 sample/prompt; DPG uses 1 image/prompt.
- Not done: HPSv3 or human preference evaluation, a size-matched (about 1 GB) ordinary baseline, per-category lesion localisation, LPIPS for the Prism/INT8/seed-4-7 runs.

## Layout
- `code/` generation (`gen.py`, `gl.py`, `guide.py`), scoring (`score.py`, `dpg_score.py`), diversity (`div.py`), analysis (`paired*.py`, `analyze.py`, `cat_ci.py`, `cfg_interaction.py`, `lesion_analysis.py`, `steps_control.py`, `sign_check.py`), figures (`figs.py`, `fig_fail.py`, `select_fail.py`), `scripts/` the launch scripts actually used.
- `prompts/` the 553 official GenEval prompts and the DPG-Bench prompt file.
- `results/runs/<tag>/` per run: `summary.json`, `stats.json`, and `div_per_prompt.json` where run; per-image `results.jsonl` is absent for `bin_hqq4_r512`, `tern_hqq4_r512`, `ref_hqq4_r512`, `ref_r1024` and `bin_r1024`. The headline 512px runs (`ref_r512`, `bin_r512`, `tern_r512`, `ref_nf4_r512`) have no directory here; their aggregates appear only in `results/analysis/table.csv`. Tags: `ref|bin|tern` system, `_r512|_r1024` resolution; `hyb_*` restore-Klein-into-1-bit and `rev_*` binarise-Klein lesions; `cfg*`, `ag_*`, `steps*` guidance runs; `gl_*` vendor-path runs).
- `results/dpg/` per-item DPG scores. `results/analysis/` aggregated tables and paired-test outputs (`paired.json`, `paired2.json`, `paired_gl.json`, `cfg_interaction.json`, `lesion_analysis.json`, ...).
- `flagged/` invalid or no-op runs, kept for transparency.
- `images_sample/` first prompt of each GenEval category x all seeds x each of 9 systems; `images_selected/` failure cases. The full image set stays in the Modal volume `bonsai-out` and is not in the repo.

## Reproducing
The scripts are the exact launchers used and assume a flat working directory containing the `code/*.py` files plus `evaluation_metadata.jsonl` (= `prompts/geneval_553_prompts.jsonl`) and `dpg_prompts.jsonl`, a Modal account, and a `huggingface` Modal secret. Generation: `modal run gen.py --system ref|bin|tern --seeds 0,1,2,3 --res 512 --tag T`; scoring: `modal run score.py --tag T`; vendor path: `modal run gl.py --arm gemlite|unpacked`. Analysis scripts expect per-run results flattened as `res/<tag>_results.jsonl`; copy from `results/runs/<tag>/results.jsonl`. Pin `diffusers` to reproduce images exactly; scores are stable to drift within noise.

## Cost
Roughly $40 of Modal GPU time in total (estimate from rates x runtime, not read from billing; includes discarded runs).

## License
MIT for the code and our results (see `LICENSE`). Model weights, GenEval, DPG-Bench and the vendor packs keep their own licenses.
