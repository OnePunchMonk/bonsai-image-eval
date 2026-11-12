"""Replication of the encoder effect: Prism's real HQQ pack, and a fresh seed set (4-7). Paired bootstrap over prompts."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(1); B = 4000
def load(*tags):
    return pd.concat([pd.read_json(f"res/{t}_results.jsonl", orient="records", lines=True) for t in tags])
def pid(df): df = df.copy(); df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int); return df
def pp(*tags): return pid(load(*tags)).groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
def diff(parts, signs, boot=True):
    base = parts[0]; cats = base["tag"].unique(); idx = {c: base.index[base.tag == c].to_numpy() for c in cats}
    f = lambda sel: np.mean([sum(s * p["correct"].loc[sel[c]].mean() for s, p in zip(signs, parts)) for c in cats])
    pt = f(idx); bs = [f({c: rng.choice(idx[c], len(idx[c])) for c in cats}) for _ in range(B)]
    return dict(pt=float(pt), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
S = {"ref_fp_s0123": pp("ref_r512"), "bin_fp_s0123": pp("bin_r512"), "ref_pr_s0123": pp("ref_prism_r512"), "bin_pr_s0123": pp("bin_prism_r512"),
     "ref_fp_s4567": pp("ref_s4567_fp_r512"), "bin_fp_s4567": pp("bin_s4567_fp_r512"), "ref_pr_s4567": pp("ref_s4567_prism_r512"), "bin_pr_s4567": pp("bin_s4567_prism_r512"),
     "ref_fp_all": pp("ref_r512", "ref_s4567_fp_r512"), "bin_fp_all": pp("bin_r512", "bin_s4567_fp_r512"),
     "ref_pr_all": pp("ref_prism_r512", "ref_s4567_prism_r512"), "bin_pr_all": pp("bin_prism_r512", "bin_s4567_prism_r512"),
     "bin_my_s0123": pp("bin_hqq4_r512"), "ref_my_s0123": pp("ref_hqq4_r512")}
out = {}
for nm, k in [("seeds0-3", "s0123"), ("seeds4-7", "s4567"), ("pooled_8_seeds", "all")]:
    out[f"prism_encoder_effect_bin_{nm}"] = diff([S[f"bin_pr_{k}"], S[f"bin_fp_{k}"]], [1, -1])
    out[f"prism_encoder_effect_ref_{nm}"] = diff([S[f"ref_pr_{k}"], S[f"ref_fp_{k}"]], [1, -1])
    out[f"prism_interaction_bin_minus_ref_{nm}"] = diff([S[f"bin_pr_{k}"], S[f"bin_fp_{k}"], S[f"ref_pr_{k}"], S[f"ref_fp_{k}"]], [1, -1, -1, 1])
    out[f"overall_{nm}"] = {n: float(np.mean([v["correct"][v.tag == c].mean() for c in v.tag.unique()])) for n, v in S.items() if n.endswith(k)}
json.dump(out, open("res/paired2.json", "w"), indent=1); print(json.dumps(out, indent=1))
