import json, numpy as np, pandas as pd, os
rng = np.random.default_rng(5); B = 4000
def load(tag, seeds=None):
    df = pd.read_json(f"res/{tag}_results.jsonl", orient="records", lines=True)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int); df["seed"] = df["filename"].str.extract(r"/(\d{4})\.png")[0].astype(int)
    if seeds is not None: df = df[df.seed.isin(seeds)]
    return df.groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
S = [0, 1]; A = load("cfgbin_2_r512"); Bn = load("bin_now_r512", S); C = load("cfgref_2_r512"); R = load("ref_now_r512", S)
def f(sel, cats):  # (cfg_bin - bin) - (cfg_ref - ref)
    return np.mean([A.loc[sel[c], "correct"].mean() - Bn.loc[sel[c], "correct"].mean() - C.loc[sel[c], "correct"].mean() + R.loc[sel[c], "correct"].mean() for c in cats])
cats = A["tag"].unique(); idx = {c: A.index[A.tag == c].to_numpy() for c in cats}
bs = [f({c: rng.choice(idx[c], len(idx[c])) for c in cats}, cats) for _ in range(B)]
res = dict(interaction_cfg2_bin_minus_ref=f(idx, cats), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
# per-category CFG gain on 1-bit (scale 3)
D = load("cfgbin_3_r512")
res["cfg3_bin_gain_by_category"] = {c: float(D.loc[D.tag == c, "correct"].mean() - Bn.loc[Bn.tag == c, "correct"].mean()) for c in cats}
res["cfg2_ref_gain_by_category"] = {c: float(C.loc[C.tag == c, "correct"].mean() - R.loc[R.tag == c, "correct"].mean()) for c in cats}
json.dump(res, open("res/cfg_interaction.json", "w"), indent=1); print(json.dumps(res, indent=1))
