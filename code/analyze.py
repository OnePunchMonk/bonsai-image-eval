# SUPERSEDED by run_analysis.py (kept for provenance: it pulls from Modal, uses one shared RNG and writes the bootstrap mean as the gap).
"""Pull results from the volume, compute prompt-bootstrap CIs and paired gaps vs ref. Usage: python3 analyze.py"""
import json, subprocess, numpy as np, pandas as pd, io, os
TAGS = ["ref_r512","bin_r512","tern_r512","ref_nf4_r512","ref_hqq4_r512","bin_hqq4_r512","tern_hqq4_r512","ref_r1024","bin_r1024","ref_int8rtn_r512","ref_prism_r512","bin_prism_r512"]
os.makedirs("res", exist_ok=True); rng = np.random.default_rng(0)
def get(tag, f):
    p = f"res/{tag}_{f}"
    if not os.path.exists(p): subprocess.run(["modal","volume","get","bonsai-out",f"{tag}/{f}",p],capture_output=True)
    return p if os.path.exists(p) else None
def per_prompt(tag):
    p = get(tag,"results.jsonl")
    if not p: return None
    df = pd.read_json(p, orient="records", lines=True); df["m"] = df["metadata"].astype(str)
    return df.groupby(["tag","m"],sort=False)["correct"].mean().reset_index()  # per-prompt, per-category
def overall(df, idx=None):
    d = df if idx is None else df.iloc[idx]
    return d.groupby("tag")["correct"].mean().mean(), d.groupby("tag")["correct"].mean()
def boot(df, B=2000):
    cats = {t: g["correct"].to_numpy() for t, g in df.groupby("tag", sort=False)}
    return cats
rows = {}
for t in TAGS:
    d = per_prompt(t)
    if d is not None: rows[t] = d
def ci(vals): return f"{np.mean(vals):.3f}"
out = []
B = 2000
for t, d in rows.items():
    cats = {c: g["correct"].to_numpy() for c, g in d.groupby("tag", sort=False)}
    bs = np.array([[rng.choice(v, len(v)).mean() for v in cats.values()] for _ in range(B)])
    ov = bs.mean(1); lo, hi = np.percentile(ov, [2.5, 97.5])
    r = dict(tag=t, overall=np.mean([v.mean() for v in cats.values()]), ci_lo=lo, ci_hi=hi, **{c: v.mean() for c, v in cats.items()})
    s = json.load(open(get(t,"stats.json"))) if get(t,"stats.json") else {}
    r.update(sec_per_img=s.get("sec_per_img"), peak_gb=s.get("peak_gb"), dit_gb=s.get("dit_gb"))
    dv = get(t,"div_per_prompt.json")
    if dv: r["lpips_div"] = float(np.mean(json.load(open(dv))))
    out.append(r)
tab = pd.DataFrame(out); tab.to_csv("res/table.csv", index=False)
# paired bootstrap gap vs the matched ref (same res)
gaps = []
for t in rows:
    base = "ref_r1024" if t.endswith("1024") else "ref_r512"
    if t == base or base not in rows: continue
    a, b = rows[base], rows[t]
    ca = {c: g["correct"].to_numpy() for c, g in a.groupby("tag", sort=False)}
    cb = {c: g["correct"].to_numpy() for c, g in b.groupby("tag", sort=False)}
    n = {c: min(len(ca[c]), len(cb[c])) for c in ca}
    ds = []
    for _ in range(B):
        ov = []
        for c in ca:
            i = rng.integers(0, n[c], n[c]); ov.append(cb[c][i].mean() - ca[c][i].mean())
        ds.append(np.mean(ov))
    lo, hi = np.percentile(ds, [2.5, 97.5]); gaps.append(dict(tag=t, base=base, gap=np.mean(ds), lo=lo, hi=hi))
pd.DataFrame(gaps).to_csv("res/gaps.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format)
print(tab.to_string(index=False)); print(); print(pd.DataFrame(gaps).to_string(index=False))
