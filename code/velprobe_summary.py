"""Summarise results/analysis/velprobe_raw.json (written by velprobe.py) into results/analysis/velprobe.json. CPU only; run from repo root."""
import json, numpy as np
d = json.load(open("results/analysis/velprobe_raw.json")); S = d["systems"]; rng = np.random.default_rng(0)
out = {}
for m in ["rel", "abs", "cos"]:
    for sy in S: out[f"{sy}_{m}"] = np.array([[s[m] for s in p["steps"]] for p in S[sy]]).mean(0).round(4).tolist()
r = np.array([[s["rel"] for s in p["steps"]] for p in S["ref"]]); b = np.array([[s["rel"] for s in p["steps"]] for p in S["bin"]]); n = len(r); ratio = b / r
out["n_prompts"] = n; out["ratio_step"] = {}
for t in range(4):
    bs = [ratio[rng.integers(0, n, n), t].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out["ratio_step"][f"step{t}"] = dict(ref=r[:, t].mean(), bin=b[:, t].mean(), mean_per_prompt_ratio=ratio[:, t].mean(), lo=lo, hi=hi)
tags = np.array([p["tag"] for p in S["ref"]]); out["step0_ratio_by_category"] = {c: dict(n=int((tags == c).sum()), ratio=float(ratio[tags == c, 0].mean())) for c in sorted(set(tags))}
json.dump(out, open("results/analysis/velprobe.json", "w"), indent=1)
for k, v in out["ratio_step"].items(): print(k, {a: round(float(x), 3) for a, x in v.items()})
print(out["step0_ratio_by_category"])
