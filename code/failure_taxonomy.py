"""Zero-GPU failure taxonomy of GenEval results from the scorer's own `reason` strings (+ detector confidences in `details`).
Run from repo root: python3 code/failure_taxonomy.py   -> results/analysis/failure_taxonomy.{json,csv}
Mutually exclusive failure type per failed image, from the reason string:
  missing_object   an expected object class has 0 detections (takes precedence over wrong_attribute when a colour prompt has both an absent object and a wrong colour)
  under_count      counting prompt, 0 < found < expected
  over_count       counting prompt, found > expected
  wrong_attribute  object detected but colour does not match ("found 0 white; and 1 brown")
  wrong_relation   both objects detected, relation false ("expected X right of target, found  target")
  other            anything the parser does not recognise (reported, should stay ~0)
Caveat: 'missing_object' = the detector (Mask2Former, COCO-80) did not fire; for degraded 1-bit textures this can be a detector miss rather than a
generation miss. detector_confidence_check compares the top-box confidence of the expected object on images BOTH systems got right.
"""
import json, os, re, glob
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); RUNS = ROOT + "/results/runs"
SYS = ["ref_r512", "ref_int8rtn_r512", "ref_nf4_r512", "ref_hqq3g64_r512", "tern_r512", "bin_r512", "ref_r1024", "bin_r1024"]
TYPES = ["missing_object", "under_count", "over_count", "wrong_attribute", "wrong_relation", "other"]

def classify(row):
    r = row["reason"] or ""
    if row["correct"]: return None
    if "no target for" in r: return "missing_object"          # relation prompt whose reference object was not detected
    if re.search(r"(left of|right of|above|below) target, found", r): return "wrong_relation"
    m = re.search(r"expected [^,]*?(>=|<|=)\s*(\d+), found (\d+)", r)
    if m and row["tag"] == "counting":
        op, n, f = m.group(1), int(m.group(2)), int(m.group(3))
        if op == "<" or f > n: return "over_count"
        return "under_count" if f > 0 else "missing_object"
    lines = [l.strip() for l in r.split("\n") if l.strip()]
    if any(re.search(r"found 0\s*$", l) for l in lines): return "missing_object"   # precedence: an absent object beats a wrong colour on the other object
    if any(re.search(r"found 0\b[^;]*; and \d+", l) for l in lines): return "wrong_attribute"
    return "other"

def prep(tag):
    d = pd.read_json(f"{RUNS}/{tag}/results.jsonl", orient="records", lines=True)
    d["reason"] = d["reason"].fillna(""); d["type"] = d.apply(classify, axis=1); return d

def top_conf(row):  # confidence of the best box for the FIRST expected class
    try:
        inc = json.loads(row["metadata"])["include"][0]["class"]; b = json.loads(row["details"]).get(inc, [])
        return max(x[-1] for x in b) if b else np.nan
    except Exception: return np.nan

out = {}; rows = []
for t in SYS:
    if not os.path.exists(f"{RUNS}/{t}/results.jsonl"): continue
    d = prep(t); out[t] = {}
    for cat, g in d.groupby("tag"):
        n = len(g); vc = g["type"].value_counts()
        out[t][cat] = dict(n=n, fail_rate=float((~g.correct).mean()), **{k: float(vc.get(k, 0) / n) for k in TYPES})
        rows.append(dict(system=t, category=cat, n=n, fail_rate=out[t][cat]["fail_rate"], **{k: out[t][cat][k] for k in TYPES}))
pd.DataFrame(rows).to_csv(ROOT + "/results/analysis/failure_taxonomy.csv", index=False)

# detector-bias check: on (prompt, seed) pairs where BOTH ref and bin are correct, is the detector less confident on 1-bit images?
def conf_check(a, b):
    A, B = prep(a), prep(b)
    for D in (A, B): D["key"] = D["filename"].str.extract(r"/(\d{5}/samples/\d{4})")[0]; D["conf"] = D.apply(top_conf, axis=1)
    j = A.merge(B, on="key", suffixes=("_a", "_b")); j = j[j.correct_a & j.correct_b & j.tag_a.isin(["single_object", "two_object", "counting", "colors"])]
    j["pid"] = j["key"].str[:5]; j["diff"] = j.conf_b - j.conf_a; j = j.dropna(subset=["diff"])
    pp = j.groupby("pid")["diff"].mean().to_numpy()   # cluster by prompt: seeds of one prompt are correlated
    bs = np.array([np.random.default_rng(i).choice(pp, len(pp)).mean() for i in range(2000)])
    return dict(pairs=int(len(j)), prompts=int(len(pp)), conf_a=float(j.conf_a.mean()), conf_b=float(j.conf_b.mean()), mean_diff=float(pp.mean()),  # prompt-level mean, same estimand as the CI
                mean_diff_image_weighted=float(j["diff"].mean()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
out["detector_confidence_check"] = {f"{b}_minus_{a}": conf_check(a, b) for a, b in [("ref_r512", "bin_r512"), ("ref_r512", "tern_r512"), ("ref_r512", "ref_nf4_r512")]}
json.dump(out, open(ROOT + "/results/analysis/failure_taxonomy.json", "w"), indent=1)

pd.set_option("display.width", 220); pd.set_option("display.float_format", "{:.3f}".format)
df = pd.DataFrame(rows)
for cat in ["counting", "position", "two_object", "color_attr", "colors", "single_object"]:
    print(f"\n== {cat} (rates per image; columns sum to fail_rate) =="); print(df[df.category == cat].drop(columns=["category"]).to_string(index=False))
print("\n== detector confidence on mutually-correct images =="); print(json.dumps(out["detector_confidence_check"], indent=1))

# paired bootstrap (prompts resampled jointly) of the per-type failure-rate difference system - ref_r512, per category
import zlib
def delta_ci(sys_, base="ref_r512", B=4000):
    A, Bd = prep(base), prep(sys_); res = {}
    for D in (A, Bd): D["pid"] = D["filename"].str.extract(r"/(\d{5})/")[0].astype(int)
    for cat in ["counting", "position", "two_object", "color_attr", "colors"]:
        res[cat] = {}
        for ty in TYPES[:5]:
            a = (A[A.tag == cat].assign(x=lambda d: (d.type == ty).astype(float)).groupby("pid")["x"].mean())
            b = (Bd[Bd.tag == cat].assign(x=lambda d: (d.type == ty).astype(float)).groupby("pid")["x"].mean())
            d = (b - a.reindex(b.index)).dropna().to_numpy()
            if not np.any(d) : continue
            rng = np.random.default_rng(zlib.crc32(f"{sys_}/{cat}/{ty}".encode()))
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
            res[cat][ty] = dict(delta=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return res
out["delta_vs_ref"] = {t: delta_ci(t) for t in ["bin_r512", "tern_r512", "ref_nf4_r512"]}
json.dump(out, open(ROOT + "/results/analysis/failure_taxonomy.json", "w"), indent=1)
print("\n== delta vs ref, 95% paired CI ==")
for t in ["bin_r512", "tern_r512"]:
    for cat, v in out["delta_vs_ref"][t].items():
        print(t, cat, "; ".join(f"{k} {x['delta']:+.3f} ({x['lo']:+.3f},{x['hi']:+.3f})" for k, x in v.items()))
