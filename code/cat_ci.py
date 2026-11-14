"""Per-category paired bootstrap gaps vs reference (512px, seeds 0-3). Unit = prompt."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(2); B = 4000
def pp(tag):
    df = pd.read_json(f"res/{tag}_results.jsonl", orient="records", lines=True)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int)
    return df.groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
ref = pp("ref_r512"); cats = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]; out = {}
for tag in ["ref_int8rtn_r512", "ref_nf4_r512", "tern_r512", "bin_r512"]:
    o = pp(tag); out[tag] = {}
    for c in cats:
        ix = ref.index[ref.tag == c]; d = (o.loc[ix, "correct"] - ref.loc[ix, "correct"]).to_numpy()
        bs = [rng.choice(d, len(d)).mean() for _ in range(B)]
        out[tag][c] = dict(gap=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(d)))
json.dump(out, open("res/category_gaps.json", "w"), indent=1)
for tag, v in out.items(): print(tag, " | ".join(f"{c[:6]} {x['gap']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]" for c, x in v.items()))
print({c: out["bin_r512"][c]["n"] for c in cats})
