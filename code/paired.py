# Original paired tests; run_analysis.py reproduces them from results/runs/ with per-test RNGs and Holm correction. Expects res/<tag>_results.jsonl.
"""Paired bootstrap tests (local, free). Unit = prompt; per-category mean then mean over categories, as GenEval overall.
Q5 interaction: (bin_hqq4 - bin) - (ref_hqq4 - ref).  Q3: (bin1024 - ref1024) - (bin512 - ref512), 512 restricted to seeds 0,1 to match 1024.
Conditional diversity: LPIPS on prompts where ALL samples of BOTH ref and bin are correct."""
import json, numpy as np, pandas as pd, sys
rng = np.random.default_rng(0); B = 4000
def load(tag, seeds=None):
    df = pd.read_json(f"res/{tag}_results.jsonl", orient="records", lines=True)
    df["seed"] = df["filename"].str.extract(r"/(\d{4})\.png")[0].astype(int)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int)
    if seeds is not None: df = df[df.seed.isin(seeds)]
    return df
def pp(df):  # per prompt mean correct, with category
    return df.groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
def overall_boot(parts, signs):
    """parts: list of per-prompt frames aligned on pid; resample prompts within category jointly."""
    base = parts[0]; cats = base["tag"].unique(); out = []
    idx = {c: base.index[base.tag == c].to_numpy() for c in cats}
    vals = [p["correct"] for p in parts]
    for _ in range(B):
        tot = []
        for c in cats:
            r = rng.choice(idx[c], len(idx[c]))
            tot.append(sum(s * v.loc[r].mean() for s, v in zip(signs, vals)))
        out.append(np.mean(tot))
    return np.mean(out), *np.percentile(out, [2.5, 97.5])
def pt(parts, signs):  # point estimate
    base = parts[0]; return np.mean([sum(s * v[base.tag == c].mean() for s, v in zip(signs, [p["correct"] for p in parts])) for c in base["tag"].unique()])
res = {}
# Q5 interaction at 512
P = {t: pp(load(f"{t}")) for t in ["ref_r512", "bin_r512", "tern_r512", "ref_hqq4_r512", "bin_hqq4_r512", "tern_hqq4_r512"]}
for name, a, b in [("ref", "ref_r512", "ref_hqq4_r512"), ("bin", "bin_r512", "bin_hqq4_r512"), ("tern", "tern_r512", "tern_hqq4_r512")]:
    m, lo, hi = overall_boot([P[b], P[a]], [1, -1]); res[f"encoder_effect_{name}"] = dict(pt=pt([P[b], P[a]], [1, -1]), lo=lo, hi=hi)
m, lo, hi = overall_boot([P["bin_hqq4_r512"], P["bin_r512"], P["ref_hqq4_r512"], P["ref_r512"]], [1, -1, -1, 1])
res["q5_interaction_bin_minus_ref"] = dict(pt=pt([P["bin_hqq4_r512"], P["bin_r512"], P["ref_hqq4_r512"], P["ref_r512"]], [1, -1, -1, 1]), lo=lo, hi=hi)
m, lo, hi = overall_boot([P["tern_hqq4_r512"], P["tern_r512"], P["ref_hqq4_r512"], P["ref_r512"]], [1, -1, -1, 1])
res["q5_interaction_tern_minus_ref"] = dict(pt=pt([P["tern_hqq4_r512"], P["tern_r512"], P["ref_hqq4_r512"], P["ref_r512"]], [1, -1, -1, 1]), lo=lo, hi=hi)
# Q3 resolution, matched samples (seeds 0,1)
R = {t: pp(load(t, seeds=[0, 1])) for t in ["ref_r512", "bin_r512", "ref_r1024", "bin_r1024"]}
parts = [R["bin_r1024"], R["ref_r1024"], R["bin_r512"], R["ref_r512"]]
m, lo, hi = overall_boot(parts, [1, -1, -1, 1]); res["q3_gap1024_minus_gap512_matched_seeds01"] = dict(pt=pt(parts, [1, -1, -1, 1]), lo=lo, hi=hi)
for t in ["ref_r512", "bin_r512"]:
    res[f"matched_{t}_seeds01_overall"] = pt([R[t]], [1])
# conditional diversity
try:
    d = {t: np.array(json.load(open(f"res/{t}_div_per_prompt.json"))) for t in ["ref_r512", "bin_r512", "tern_r512", "ref_nf4_r512"]}
    ok = {t: pp(load(t))["correct"] == 1.0 for t in ["ref_r512", "bin_r512", "tern_r512", "ref_nf4_r512"]}
    for other in ["bin_r512", "tern_r512", "ref_nf4_r512"]:
        m = (ok["ref_r512"].to_numpy() & ok[other].to_numpy())
        # div files are ordered by prompt dir == pid
        a, b = d["ref_r512"][m], d[other][m]; diff = b - a
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(B)]
        res[f"cond_lpips_{other}_minus_ref"] = dict(n_prompts=int(m.sum()), ref=float(a.mean()), other=float(b.mean()), diff=float(diff.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
except Exception as e: res["cond_lpips_error"] = str(e)
json.dump(res, open("res/paired.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
