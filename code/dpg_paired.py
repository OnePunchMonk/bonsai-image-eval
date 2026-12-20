"""Paired prompt bootstrap for DPG-Bench (missing from the original package). Reads results/dpg/{ref,tern,bin,nf4}.json (per-item scores in [0,1]).
Delta = 100 * mean over prompts of (system - ref); CI resamples prompts jointly. Writes results/analysis/dpg_paired.json. Run: python3 code/dpg_paired.py"""
import json, os, zlib, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); B = 4000
D = {k: json.load(open(f"{R}/dpg/{k}.json"))["per_item"] for k in ["ref", "tern", "bin", "nf4"]}
ids = sorted(set.intersection(*[set(d) for d in D.values()]))
V = {k: np.array([D[k][i] for i in ids]) for k in D}
def test(name, a, b):
    d = 100 * (V[a] - V[b]); rng = np.random.default_rng(zlib.crc32(name.encode()))
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(pt=float(d.mean()), lo=float(lo), hi=float(hi), p=float(min(1, 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (B + 1))))
out = {"n_prompts": len(ids), "scores": {k: float(100 * v.mean()) for k, v in V.items()}}
out["tests"] = {f"{a} - {b}": test(f"{a}-{b}", a, b) for a, b in [("tern", "ref"), ("bin", "ref"), ("nf4", "ref"), ("bin", "tern")]}
ps = sorted(out["tests"], key=lambda k: out["tests"][k]["p"]); run = 0
for i, k in enumerate(ps): run = max(run, min(1, (len(ps) - i) * out["tests"][k]["p"])); out["tests"][k]["p_holm"] = run
json.dump(out, open(f"{R}/analysis/dpg_paired.json", "w"), indent=1); print(json.dumps(out, indent=1))
