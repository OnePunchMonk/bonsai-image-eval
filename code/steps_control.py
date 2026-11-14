import json, numpy as np, pandas as pd, subprocess, os
rng = np.random.default_rng(7); B = 4000
def load(tag, seeds=None):
    p = f"res/{tag}_results.jsonl"
    if not os.path.exists(p): subprocess.run(["modal", "volume", "get", "bonsai-out", f"{tag}/results.jsonl", p, "--force"], capture_output=True)
    df = pd.read_json(p, orient="records", lines=True)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int); df["seed"] = df["filename"].str.extract(r"/(\d{4})\.png")[0].astype(int)
    if seeds is not None: df = df[df.seed.isin(seeds)]
    return df.groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
S = [0, 1]; base = load("bin_now_r512", S); st = load("stepsbin_8_r512"); c2 = load("cfgbin_2_r512"); c3 = load("cfgbin_3_r512")
cats = base["tag"].unique(); idx = {c: base.index[base.tag == c].to_numpy() for c in cats}
def diff(a, b):
    f = lambda sel: np.mean([a.loc[sel[c], "correct"].mean() - b.loc[sel[c], "correct"].mean() for c in cats])
    bs = [f({c: rng.choice(idx[c], len(idx[c])) for c in cats}) for _ in range(B)]
    return dict(est=float(f(idx)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
ov = lambda d: float(np.mean([g["correct"].mean() for _, g in d.groupby("tag")]))
out = dict(overall=dict(plain4=ov(base), plain8=ov(st), cfg2=ov(c2), cfg3=ov(c3)), plain8_minus_plain4=diff(st, base), cfg2_minus_plain8=diff(c2, st), cfg3_minus_plain8=diff(c3, st))
json.dump(out, open("res/steps_control.json", "w"), indent=1); print(json.dumps(out, indent=1))
