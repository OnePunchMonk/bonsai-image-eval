"""Single analysis entry point. Reads results/runs/<tag>/results.jsonl (+ div_per_prompt.json, stats.json) and writes
results/analysis/{table.csv, tests_v2.json, category_gaps_v2.json, cond_lpips_v2.json, vendor_1024_categories.json, vendor_1024_categories_seeds01.json, counting_resolution_v2.json}. Run from repo root:  python3 code/run_analysis.py

Conventions (fixes vs the older analyze.py / paired*.py):
 - unit = prompt, aligned on the integer prompt id parsed from the image path (never positional);
 - overall = mean of the six category means, as GenEval; bootstrap resamples prompts within category, JOINTLY across all
   runs in a contrast (so pairing is real);
 - the reported point estimate is the exact statistic, not the bootstrap mean;
 - every test gets its own RNG seeded from a hash of its name, so adding a test never shifts any other CI;
 - Holm-Bonferroni adjusted p-values (two-sided, from the bootstrap) are reported per pre-declared family.
A tag of the form "a+b" pools the images of runs a and b (e.g. seeds 0-3 and 4-7) before averaging per prompt.
"""
import json, os, sys, zlib, glob
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "results", "runs"); OUT = os.path.join(ROOT, "results", "analysis")
B = 4000
_cache = {}


def load(tag, seeds=None):
    key = (tag, tuple(seeds) if seeds is not None else None)
    if key not in _cache:
        df = pd.concat([pd.read_json(os.path.join(RUNS, t, "results.jsonl"), orient="records", lines=True) for t in tag.split("+")], ignore_index=True)
        df["seed"] = df["filename"].str.extract(r"/(\d{4})\.png$")[0].astype(int)
        df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int)
        if seeds is not None: df = df[df.seed.isin(seeds)]
        _cache[key] = df
    return _cache[key]


def per_prompt(tag, seeds=None):
    """Series indexed by pid (mean correct over available seeds) + category Series."""
    g = load(tag, seeds).groupby("pid")
    return g["correct"].mean().astype(float), g["tag"].first()


def contrast(terms, seeds=None, name=None):
    """terms: list of (tag, sign). Exact point + paired bootstrap CI + two-sided bootstrap p on the overall (mean of category means)."""
    pps = [(per_prompt(t, seeds), s) for t, s in terms]
    cat = pps[0][0][1]
    pids = cat.index
    for (v, _), _s in pps: pids = pids.intersection(v.index)
    cat = cat.loc[pids]
    vals = sum(s * v.loc[pids].to_numpy() for (v, _), s in pps)  # per-prompt contrast value
    cats = sorted(cat.unique()); idx = [np.flatnonzero(cat.to_numpy() == c) for c in cats]
    point = float(np.mean([vals[i].mean() for i in idx]))
    rng = np.random.default_rng(zlib.crc32((name or "|".join(f"{s:+d}{t}" for t, s in terms)).encode()))
    bs = np.empty(B)
    for b in range(B):
        bs[b] = np.mean([vals[rng.choice(i, len(i))].mean() for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = float(min(1.0, 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (B + 1)))
    return dict(pt=point, lo=float(lo), hi=float(hi), p=p, n_prompts=int(len(pids)))


def system(tag, seeds=None):
    pv, cat = per_prompt(tag, seeds)
    cm = pv.groupby(cat).mean()
    return dict(overall=float(cm.mean()), **{k: float(v) for k, v in cm.items()})


def holm(tests):
    names = sorted(tests, key=lambda k: tests[k]["p"]); m = len(names); run = 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * tests[k]["p"])); tests[k]["p_holm"] = run
    return tests


def main():
    os.makedirs(OUT, exist_ok=True)
    have = {os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*")) if os.path.exists(os.path.join(d, "results.jsonl"))}
    # ---- table: every run with results.jsonl
    rows = []
    for t in sorted(have):
        c = contrast([(t, 1)], name="ci/" + t)
        r = dict(tag=t, **system(t)); r["ci_lo"], r["ci_hi"] = c["lo"], c["hi"]; r["n_images"] = len(load(t))
        sp = os.path.join(RUNS, t, "stats.json")
        if os.path.exists(sp):
            s = json.load(open(sp)); r.update(sec_per_img=s.get("sec_per_img"), peak_gb=s.get("peak_gb"), dit_gb=s.get("dit_gb"))
        dp = os.path.join(RUNS, t, "div_per_prompt.json")
        if os.path.exists(dp): r["lpips_div"] = float(np.mean(json.load(open(dp))))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table.csv"), index=False)

    def need(*tags): return all(x in have for t in tags for x in t.split("+"))
    fam = {}  # family name -> {test name -> result}

    def add(family, name, terms, seeds=None):
        if need(*[t for t, _ in terms]): fam.setdefault(family, {})[name] = contrast(terms, seeds, name=family + "/" + name)

    # F1: quantisation gaps vs matched reference
    for t in ["bin_r512", "tern_r512", "ref_nf4_r512", "ref_int8rtn_r512", "ref_hqq3g64_r512", "ref_hqq4_r512"]:
        add("gaps_vs_ref", t + " - ref_r512", [(t, 1), ("ref_r512", -1)])
    add("gaps_vs_ref", "bin_r1024 - ref_r1024", [("bin_r1024", 1), ("ref_r1024", -1)])
    add("gaps_vs_ref", "bin_r512 - tern_r512", [("bin_r512", 1), ("tern_r512", -1)])
    add("gaps_vs_ref", "(bin-ref)@1024 - (bin-ref)@512, seeds 0,1", [("bin_r1024", 1), ("ref_r1024", -1), ("bin_r512", -1), ("ref_r512", 1)], seeds=[0, 1])
    # F2: text-encoder ablation (own HQQ int4) and interaction
    for s in ["ref", "bin", "tern"]:
        add("text_encoder", f"{s}: hqq4 - fp16 encoder", [(f"{s}_hqq4_r512", 1), (f"{s}_r512", -1)])
    add("text_encoder", "interaction bin - ref", [("bin_hqq4_r512", 1), ("bin_r512", -1), ("ref_hqq4_r512", -1), ("ref_r512", 1)])
    add("text_encoder", "interaction tern - ref", [("tern_hqq4_r512", 1), ("tern_r512", -1), ("ref_hqq4_r512", -1), ("ref_r512", 1)])
    # F3: vendor path. gl_* use Prism's 4-bit text encoder, so the matched baseline is bin_prism_r512 (same encoder, diffusers loop);
    # bin_r512 uses the FP16 encoder and is kept only to reproduce the old (confounded) contrasts.
    add("vendor_path", "gl_gemlite - gl_unpacked (same loop, same encoder)", [("gl_gemlite_r512", 1), ("gl_unpacked_r512", -1)])
    add("vendor_path", "gl_gemlite - bin_prism (encoder-matched)", [("gl_gemlite_r512", 1), ("bin_prism_r512", -1)])
    add("vendor_path", "gl_unpacked - bin_prism (encoder-matched)", [("gl_unpacked_r512", 1), ("bin_prism_r512", -1)])
    add("vendor_path", "bin_prism - bin_r512 (encoder effect, Prism pack)", [("bin_prism_r512", 1), ("bin_r512", -1)])
    add("vendor_path", "OLD gl_gemlite - bin_r512 (encoder-confounded)", [("gl_gemlite_r512", 1), ("bin_r512", -1)])
    add("vendor_path", "ref_r512 - gl_gemlite", [("ref_r512", 1), ("gl_gemlite_r512", -1)])
    # F4: numerics, same environment
    add("numerics", "bin_fp16 - bin_now", [("bin_fp16_r512", 1), ("bin_now_r512", -1)])
    add("numerics", "ref_fp16 - ref_now", [("ref_fp16_r512", 1), ("ref_now_r512", -1)])
    add("numerics", "bin_now - bin_r512 (drift check)", [("bin_now_r512", 1), ("bin_r512", -1)])
    add("numerics", "ref_now - ref_r512 (drift check)", [("ref_now_r512", 1), ("ref_r512", -1)])
    # F5: guidance. cfg runs have seeds 0,1 and ag runs seed 0 only, so the baselines are restricted to the same seeds.
    # NB cfg scale differs between bin (1.5/2/3) and ref (2): compare like with like.
    for t in ["cfgbin_1p5_r512", "cfgbin_2_r512", "cfgbin_3_r512"]: add("guidance", f"{t} - bin_now (seeds 0,1)", [(t, 1), ("bin_now_r512", -1)], seeds=[0, 1])
    add("guidance", "cfgref_2 - ref_now (seeds 0,1)", [("cfgref_2_r512", 1), ("ref_now_r512", -1)], seeds=[0, 1])
    add("guidance", "cfgbin_2 - cfgref_2 (matched scale 2)", [("cfgbin_2_r512", 1), ("cfgref_2_r512", -1)], seeds=[0, 1])
    # autoguidance: main model = ref, weak = 1-bit, so the question is whether it beats plain ref (same seed 0)
    for t in ["ag_0p5_r512", "ag_1_r512", "ag_2_r512"]: add("guidance", f"{t} - ref_now (seed 0)", [(t, 1), ("ref_now_r512", -1)], seeds=[0])
    # F6: seeds 0-7 pooled (Prism's encoder pack and own HQQ pack of seeds 4-7 where run); interaction needs ref and bin at the same pooling
    P8 = lambda a, b: a + "+" + b
    add("text_encoder_pooled8", "bin: Prism encoder - fp16 encoder, seeds 0-7", [(P8("bin_prism_r512", "bin_s4567_prism_r512"), 1), (P8("bin_r512", "bin_s4567_fp_r512"), -1)])
    add("text_encoder_pooled8", "ref: Prism encoder - fp16 encoder, seeds 0-7", [(P8("ref_prism_r512", "ref_s4567_prism_r512"), 1), (P8("ref_r512", "ref_s4567_fp_r512"), -1)])
    add("text_encoder_pooled8", "interaction bin - ref, seeds 0-7", [(P8("bin_prism_r512", "bin_s4567_prism_r512"), 1), (P8("bin_r512", "bin_s4567_fp_r512"), -1), (P8("ref_prism_r512", "ref_s4567_prism_r512"), -1), (P8("ref_r512", "ref_s4567_fp_r512"), 1)])
    add("text_encoder_pooled4", "bin: Prism encoder - fp16 encoder, seeds 0-3", [("bin_prism_r512", 1), ("bin_r512", -1)])
    add("text_encoder_pooled4", "ref: Prism encoder - fp16 encoder, seeds 0-3", [("ref_prism_r512", 1), ("ref_r512", -1)])
    add("text_encoder_pooled4", "interaction bin - ref, seeds 0-3", [("bin_prism_r512", 1), ("bin_r512", -1), ("ref_prism_r512", -1), ("ref_r512", 1)])
    add("text_encoder_seeds4567", "bin: Prism encoder - fp16 encoder, seeds 4-7", [("bin_s4567_prism_r512", 1), ("bin_s4567_fp_r512", -1)])
    add("text_encoder_seeds4567", "ref: Prism encoder - fp16 encoder, seeds 4-7", [("ref_s4567_prism_r512", 1), ("ref_s4567_fp_r512", -1)])
    add("text_encoder_seeds4567", "interaction bin - ref, seeds 4-7", [("bin_s4567_prism_r512", 1), ("bin_s4567_fp_r512", -1), ("ref_s4567_prism_r512", -1), ("ref_s4567_fp_r512", 1)])
    # F7: guidance interaction and compute-matched controls (seeds 0,1)
    add("guidance_interaction", "(cfgbin_2 - bin_now) - (cfgref_2 - ref_now)", [("cfgbin_2_r512", 1), ("bin_now_r512", -1), ("cfgref_2_r512", -1), ("ref_now_r512", 1)], seeds=[0, 1])
    add("guidance_interaction", "cfgbin_2 - stepsbin_8 (compute-matched 8 NFE)", [("cfgbin_2_r512", 1), ("stepsbin_8_r512", -1)], seeds=[0, 1])
    add("guidance_interaction", "stepsbin_8 - bin_now (8 plain steps)", [("stepsbin_8_r512", 1), ("bin_now_r512", -1)], seeds=[0, 1])
    add("guidance_interaction", "steps_8 - ref_now (8 plain steps, seed 0)", [("steps_8_r512", 1), ("ref_now_r512", -1)], seeds=[0])
    # F8: vendor path at 1024px, seed 0 only (gl_* and bin_prism_vcpu share initial noise; bin_r1024 / ref_r1024 do not)
    S0 = [0]
    add("vendor_1024_seed0", "gl_gemlite_r1024 - gl_gemlite_r512 (resolution effect, vendor path)", [("gl_gemlite_r1024", 1), ("gl_gemlite_r512", -1)], seeds=S0)
    add("vendor_1024_seed0", "gl_gemlite_r1024 - bin_prism_vcpu_r1024 (encoder-matched, noise-paired)", [("gl_gemlite_r1024", 1), ("bin_prism_vcpu_r1024", -1)], seeds=S0)
    add("vendor_1024_seed0", "gl_gemlite_r1024 - bin_r1024 (FP16 encoder, unpaired noise)", [("gl_gemlite_r1024", 1), ("bin_r1024", -1)], seeds=S0)
    add("vendor_1024_seed0", "ref_r1024 - gl_gemlite_r1024", [("ref_r1024", 1), ("gl_gemlite_r1024", -1)], seeds=S0)
    # F9: vendor path at 1024px, seeds 0 and 1 (gl_* and bin_prism_vcpu share initial noise per seed)
    S01 = [0, 1]
    add("vendor_1024_seeds01", "gl_gemlite_r1024 - gl_gemlite_r512 (resolution effect, vendor path)", [("gl_gemlite_r1024", 1), ("gl_gemlite_r512", -1)], seeds=S01)
    add("vendor_1024_seeds01", "gl_gemlite_r1024 - bin_prism_vcpu_r1024 (encoder-matched, noise-paired)", [("gl_gemlite_r1024", 1), ("bin_prism_vcpu_r1024", -1)], seeds=S01)
    add("vendor_1024_seeds01", "gl_gemlite_r1024 - bin_r1024 (FP16 encoder, unpaired noise)", [("gl_gemlite_r1024", 1), ("bin_r1024", -1)], seeds=S01)
    add("vendor_1024_seeds01", "bin_prism_vcpu_r1024 - bin_r1024 (4-bit Prism encoder cost, 1024px)", [("bin_prism_vcpu_r1024", 1), ("bin_r1024", -1)], seeds=S01)
    add("vendor_1024_seeds01", "ref_r1024 - gl_gemlite_r1024", [("ref_r1024", 1), ("gl_gemlite_r1024", -1)], seeds=S01)
    add("vendor_1024_seeds01", "ref_r1024 - bin_r1024", [("ref_r1024", 1), ("bin_r1024", -1)], seeds=S01)
    for fname in fam: holm(fam[fname])
    json.dump(fam, open(os.path.join(OUT, "tests_v2.json"), "w"), indent=1)
    for fname, d in fam.items():
        print(f"\n[{fname}]")
        for k, v in d.items(): print(f"  {k:62s} {v['pt']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]  p_holm={v['p_holm']:.3f}  n={v['n_prompts']}")

    # per-category paired gaps vs the matched reference (descriptive; no Holm)
    cg = {}
    for t, base in [("bin_r512", "ref_r512"), ("tern_r512", "ref_r512"), ("ref_nf4_r512", "ref_r512"), ("ref_int8rtn_r512", "ref_r512"), ("ref_hqq3g64_r512", "ref_r512"), ("bin_r1024", "ref_r1024")]:
        if not need(t, base): continue
        pt_, ct_ = per_prompt(t); pb, cb = per_prompt(base); ids = pt_.index.intersection(pb.index); d = (pt_.loc[ids] - pb.loc[ids]); c = ct_.loc[ids]; cg[t] = {}
        for k in sorted(c.unique()):
            v = d[c == k].to_numpy(); rng = np.random.default_rng(zlib.crc32(f"cat/{t}/{k}".encode())); bs = np.array([rng.choice(v, len(v)).mean() for _ in range(B)])
            cg[t][k] = dict(pt=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    json.dump(cg, open(os.path.join(OUT, "category_gaps_v2.json"), "w"), indent=1)
    # conditional diversity: LPIPS on prompts where ALL samples of BOTH ref and the other system are correct (div files are ordered by prompt id)
    cl = {}
    dv = {t: os.path.join(RUNS, t, "div_per_prompt.json") for t in ["ref_r512", "bin_r512", "tern_r512", "ref_nf4_r512"]}
    if all(os.path.exists(p) for p in dv.values()):
        D = {t: np.array(json.load(open(p))) for t, p in dv.items()}; ok = {t: (per_prompt(t)[0] == 1.0).sort_index().to_numpy() for t in dv}
        for o in ["bin_r512", "tern_r512", "ref_nf4_r512"]:
            m = ok["ref_r512"] & ok[o]; df_ = D[o][m] - D["ref_r512"][m]; rng = np.random.default_rng(zlib.crc32(f"lpips/{o}".encode())); bs = np.array([rng.choice(df_, len(df_)).mean() for _ in range(B)])
            cl[o] = dict(n_prompts=int(m.sum()), ref=float(D["ref_r512"][m].mean()), other=float(D[o][m].mean()), diff=float(df_.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    json.dump(cl, open(os.path.join(OUT, "cond_lpips_v2.json"), "w"), indent=1)
    print("\n[conditional LPIPS]"); print(json.dumps(cl, indent=1))
    # per-category view of the vendor-1024 check (seed 0, then pooled seeds 0-1; descriptive)
    v1024 = {}
    for t in ["gl_gemlite_r1024", "gl_gemlite_r512", "bin_prism_vcpu_r1024", "bin_r1024", "ref_r1024"]:
        if t in have: v1024[t] = system(t, [0])
    json.dump(v1024, open(os.path.join(OUT, "vendor_1024_categories.json"), "w"), indent=1)
    v1024b = {t: system(t, [0, 1]) for t in ["gl_gemlite_r1024", "bin_prism_vcpu_r1024", "bin_r1024", "ref_r1024"] if t in have}
    json.dump(v1024b, open(os.path.join(OUT, "vendor_1024_categories_seeds01.json"), "w"), indent=1)
    print("\n[vendor 1024 by category, seeds 0,1]"); print(pd.DataFrame(v1024b).T.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n[vendor 1024 by category, seed 0]"); print(pd.DataFrame(v1024).T.to_string(float_format=lambda x: f"{x:.3f}"))
    # counting-only resolution contrasts (80 prompts; descriptive, no Holm)
    cr = {}
    for name, a_, b_, sd in [("gl_gemlite 1024-512, seed 0", "gl_gemlite_r1024", "gl_gemlite_r512", [0]), ("gl_gemlite 1024-512, seeds 0,1", "gl_gemlite_r1024", "gl_gemlite_r512", [0, 1]), ("bin (FP16 enc) 1024-512, seeds 0,1", "bin_r1024", "bin_r512", [0, 1]), ("ref 1024-512, seeds 0,1", "ref_r1024", "ref_r512", [0, 1])]:
        if not need(a_, b_): continue
        pa, ca = per_prompt(a_, sd); pb, _ = per_prompt(b_, sd); ids = pa.index.intersection(pb.index); m = (ca.loc[ids] == "counting").to_numpy()
        d_ = (pa.loc[ids] - pb.loc[ids]).to_numpy()[m]; rng = np.random.default_rng(zlib.crc32(("count/" + name).encode())); bs = np.array([rng.choice(d_, len(d_)).mean() for _ in range(B)])
        cr[name] = dict(pt=float(d_.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n_prompts=int(len(d_)))
    json.dump(cr, open(os.path.join(OUT, "counting_resolution_v2.json"), "w"), indent=1); print("\n[counting resolution]"); print(json.dumps(cr, indent=1))
    print("\n[table]"); print(pd.DataFrame(rows)[["tag", "overall", "n_images"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
