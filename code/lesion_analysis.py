"""Paired analysis for lesion / guidance / baseline runs. Unit = prompt (GenEval overall = mean of 6 category means). Compares on matched seeds."""
import json, re, os, subprocess, numpy as np, pandas as pd
rng = np.random.default_rng(3); B = 3000; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "analysis"), exist_ok=True)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
def get(tag):
    p = os.path.join(ROOT, "results", "runs", tag, "results.jsonl")
    return p if os.path.exists(p) else None
def load(tag, seeds=None):
    p = get(tag)
    if not p: return None
    df = pd.read_json(p, orient="records", lines=True)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int); df["seed"] = df["filename"].str.extract(r"/(\d{4})\.png")[0].astype(int)
    if seeds is not None: df = df[df.seed.isin(seeds)]
    return df.groupby(["pid", "tag"])["correct"].mean().reset_index().set_index("pid")
def overall(d): return float(np.mean([g["correct"].mean() for _, g in d.groupby("tag")]))
def paired(a, b, signs=(1, -1)):  # estimate and CI of overall(a) - overall(b)
    cats = a["tag"].unique(); idx = {c: a.index[a.tag == c].to_numpy() for c in cats}
    f = lambda sel: np.mean([signs[0] * a.loc[sel[c], "correct"].mean() + signs[1] * b.loc[sel[c], "correct"].mean() for c in cats])
    bs = [f({c: rng.choice(idx[c], len(idx[c])) for c in cats}) for _ in range(B)]
    return f(idx), *np.percentile(bs, [2.5, 97.5])
def cat(d, c): return float(d.loc[d.tag == c, "correct"].mean())
# parameter counts per class from the tensor headers
H = json.load(open(os.path.join(ROOT, "results", "analysis", "headers.json")))["ref"]; num = lambda s: int(np.prod(s))  # headers.json made by make_headers.py
def tags(k):
    m = re.match(r"transformer_blocks\.(\d+)\.(.*)", k); n = re.match(r"single_transformer_blocks\.(\d+)\.(.*)", k); t = set()
    if m and re.fullmatch(r"attn\.(to_q|to_k|to_v|to_out\.0)\.weight", m.group(2)): t |= {"dbl_img_attn"}
    elif m and re.fullmatch(r"attn\.(add_q_proj|add_k_proj|add_v_proj|to_add_out)\.weight", m.group(2)): t |= {"dbl_txt_attn"}
    elif m and re.fullmatch(r"ff\.linear_(in|out)\.weight", m.group(2)): t |= {"dbl_img_mlp"}
    elif m and re.fullmatch(r"ff_context\.linear_(in|out)\.weight", m.group(2)): t |= {"dbl_txt_mlp"}
    elif n and n.group(2) == "attn.to_qkv_mlp_proj.weight": t |= {"sgl_in", "sgl_early" if int(n.group(1)) < 10 else "sgl_late"}
    elif n and n.group(2) == "attn.to_out.weight": t |= {"sgl_out", "sgl_early" if int(n.group(1)) < 10 else "sgl_late"}
    else: t |= {"other"}
    return t
P = {}
for k, v in H.items():
    for t in tags(k): P[t] = P.get(t, 0) + num(v["shape"])
P["all_dbl"] = sum(P[x] for x in ["dbl_img_attn", "dbl_txt_attn", "dbl_img_mlp", "dbl_txt_mlp"]); P["all_sgl"] = P["sgl_in"] + P["sgl_out"]
classes = ["dbl_img_attn", "dbl_txt_attn", "dbl_img_mlp", "dbl_txt_mlp", "sgl_in", "sgl_out", "other", "sgl_early", "sgl_late", "all_dbl", "all_sgl"]
S0 = [0]; ref0, bin0 = load("ref_now_r512", S0), load("bin_now_r512", S0); out = {}
if ref0 is not None and bin0 is not None:
    r, b = overall(ref0), overall(bin0); out["baselines_seed0_same_env"] = dict(ref=r, bin=b, gap=r - b)
    rows = []
    for c in classes:
        f = load(f"hyb_{c}_r512"); v = load(f"rev_{c}_r512")
        row = dict(cls=c, params_M=round(P[c] / 1e6, 1), pct_params=round(100 * P[c] / sum(P[x] for x in ["dbl_img_attn", "dbl_txt_attn", "dbl_img_mlp", "dbl_txt_mlp", "sgl_in", "sgl_out", "other"]), 1))
        if f is not None: row.update(fwd_overall=overall(f), fwd_rescue=(overall(f) - b) / (r - b), fwd_count=cat(f, "counting"), fwd_pos=cat(f, "position"))
        if v is not None:
            est, lo, hi = paired(ref0, v); row.update(rev_overall=overall(v), rev_drop=est, rev_drop_lo=lo, rev_drop_hi=hi, rev_damage_frac=est / (r - b), rev_drop_per_Mparam=est / (P[c] / 1e6))
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(ROOT, "results", "analysis", "lesion_table.csv"), index=False); pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format); print(t.to_string(index=False))
    # AG / steps vs same-seed reference
    for tag in ["ag_0p5_r512", "ag_1_r512", "ag_2_r512", "steps_8_r512"]:
        d = load(tag, S0)
        if d is not None: est, lo, hi = paired(d, ref0); out[tag] = dict(overall=overall(d), diff_vs_ref=est, lo=lo, hi=hi, counting=cat(d, "counting"), position=cat(d, "position"))
# CFG vs same-seed no-CFG, seeds 0,1
S01 = [0, 1]; ref01, bin01 = load("ref_now_r512", S01), load("bin_now_r512", S01)
for tag, base in [("cfgbin_1p5_r512", bin01), ("cfgbin_2_r512", bin01), ("cfgbin_3_r512", bin01), ("cfgref_2_r512", ref01)]:
    d = load(tag)
    if d is not None and base is not None:
        est, lo, hi = paired(d, base); out[tag] = dict(overall=overall(d), baseline=overall(base), diff=est, lo=lo, hi=hi, counting=cat(d, "counting"), position=cat(d, "position"))
for tag in ["ref_hqq3g64_r512", "ref_hqq2g64_r512", "ref_hqq2g128_r512", "bin_fp16_r512", "ref_fp16_r512", "bin_now_r512", "ref_now_r512"]:
    d = load(tag)
    if d is not None: out[tag] = dict(overall=overall(d), counting=cat(d, "counting"), position=cat(d, "position"))
json.dump(out, open(os.path.join(ROOT, "results", "analysis", "lesion_analysis.json"), "w"), indent=1); print(json.dumps(out, indent=1))
