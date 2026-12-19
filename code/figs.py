import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, textwrap
from matplotlib.ticker import NullFormatter
from PIL import Image
import os; R = os.environ.get("BONSAI_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) + "/"; O = os.environ.get("BONSAI_FIGS", R + "paper/figs/").rstrip("/") + "/"; os.makedirs(O, exist_ok=True)  # set BONSAI_RESULTS / BONSAI_FIGS to override
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
t = pd.read_csv(R + "results/analysis/table.csv").set_index("tag"); T2 = json.load(open(R + "results/analysis/tests_v2.json")); TE, T4, T8, T47 = T2["text_encoder"], T2["text_encoder_pooled4"], T2["text_encoder_pooled8"], T2["text_encoder_seeds4567"]
C = {"ref": "#222222", "int8": "#0072B2", "nf4": "#009E73", "tern": "#E69F00", "bin": "#D55E00"}
sizes = {"ref_r512": 7.75, "ref_int8rtn_r512": 3.88, "ref_nf4_r512": 2.18,  # 1.94 GB of packed weights + ~0.24 GB bitsandbytes absmax (estimate)
          "tern_r512": 1.21, "bin_r512": 0.93}
lab = {"ref_r512": "FP16 reference", "ref_int8rtn_r512": "INT8", "ref_nf4_r512": "NF4", "tern_r512": "Ternary", "bin_r512": "1-bit"}
col = {"ref_r512": C["ref"], "ref_int8rtn_r512": C["int8"], "ref_nf4_r512": C["nf4"], "tern_r512": C["tern"], "bin_r512": C["bin"]}
# 1 size-quality curve
fig, ax = plt.subplots(figsize=(5.2, 3.2))
xs = [sizes[k] for k in sizes]; ys = [t.loc[k, "overall"] for k in sizes]
ax.plot(xs, ys, "-", color="#999999", lw=1, zorder=1)
for k in sizes:
    ax.errorbar(sizes[k], t.loc[k, "overall"], yerr=[[t.loc[k, "overall"] - t.loc[k, "ci_lo"]], [t.loc[k, "ci_hi"] - t.loc[k, "overall"]]], fmt="o", color=col[k], capsize=3, ms=6, zorder=3)
    ax.annotate(lab[k], (sizes[k], t.loc[k, "overall"]), textcoords="offset points", xytext=(6, -12 if k != "bin_r512" else -14), fontsize=8, color=col[k])
for x, y, n in [(7.75, .819, "ref"), (1.21, .723, "tern"), (0.93, .671, "bin")]:
    ax.plot(x, y, "D", mfc="none", mec=C[n], ms=6, zorder=2)
ax.plot([], [], "D", mfc="none", mec="#555555", label="vendor-reported"); ax.plot([], [], "o", color="#555555", label="this study (95% CI)")
ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Denoiser size (GB, log scale)"); ax.set_ylabel("GenEval overall (512px)"); ax.legend(frameon=False, loc="lower right"); ax.set_ylim(0.58, 0.87)
fig.savefig(O + "fig_pareto.pdf"); plt.close(fig)
# 2 per-category curves
cats = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]; cn = ["Single object", "Two objects", "Counting", "Colors", "Position", "Color attribution"]
pal = ["#999999", "#0072B2", "#D55E00", "#56B4E9", "#CC79A7", "#009E73"]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
for c, n, cc in zip(cats, cn, pal):
    ys = [t.loc[k, c] for k in sizes]; ax.plot(xs, ys, "-o", color=cc, ms=3.5, lw=1.5 if c in ("counting", "position") else 1)
    ax.annotate(n, (xs[-1], ys[-1]), textcoords="offset points", xytext=(-4, 0), ha="right", va="center", fontsize=7.5, color=cc) if False else None
    ax.text(8.6, ys[0] + {"two_object": 0.017, "colors": -0.017, "color_attr": 0.015, "position": -0.015}.get(c, 0), n, fontsize=7.5, color=cc, va="center", ha="left")
ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlim(0.8, 8.6)
ax.set_xlabel("Denoiser size (GB, log scale)"); ax.set_ylabel("GenEval category score"); ax.set_ylim(0.25, 1.03)
fig.savefig(O + "fig_categories.pdf"); plt.close(fig)
# 3 encoder-effect forest
rows = [("1-bit, my HQQ, seeds 0-3", TE["bin: hqq4 - fp16 encoder"]), ("1-bit, Prism pack, seeds 0-3", T4["bin: Prism encoder - fp16 encoder, seeds 0-3"]),
        ("1-bit, Prism pack, seeds 4-7", T47["bin: Prism encoder - fp16 encoder, seeds 4-7"]), ("1-bit, Prism pack, pooled", T8["bin: Prism encoder - fp16 encoder, seeds 0-7"]),
        ("Ternary, my HQQ, seeds 0-3", TE["tern: hqq4 - fp16 encoder"]),
        ("Reference, my HQQ, seeds 0-3", TE["ref: hqq4 - fp16 encoder"]), ("Reference, Prism pack, seeds 0-3", T4["ref: Prism encoder - fp16 encoder, seeds 0-3"]),
        ("Reference, Prism pack, seeds 4-7", T47["ref: Prism encoder - fp16 encoder, seeds 4-7"]), ("Reference, Prism pack, pooled", T8["ref: Prism encoder - fp16 encoder, seeds 0-7"])]
fig, ax = plt.subplots(figsize=(5.4, 3.3))
for i, (n, d) in enumerate(rows[::-1]):
    c = C["bin"] if n.startswith("1-bit") else (C["tern"] if n.startswith("Tern") else C["ref"])
    ax.errorbar(d["pt"], i, xerr=[[d["pt"] - d["lo"]], [d["hi"] - d["pt"]]], fmt="o", color=c, capsize=3, ms=5)
ax.axvline(0, color="#888888", lw=0.8, ls="--"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
ax.set_xlabel("Effect of 4-bit text encoder on GenEval overall (paired, 95% CI)"); fig.savefig(O + "fig_encoder.pdf"); plt.close(fig)
# 4 resolution dumbbell: per-category gap (1-bit minus ref)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, (c, n) in enumerate(zip(cats, cn)):
    g512 = t.loc["bin_r512", c] - t.loc["ref_r512", c]; g1024 = t.loc["bin_r1024", c] - t.loc["ref_r1024", c]
    ax.plot([g512, g1024], [i, i], "-", color="#BBBBBB", lw=2); ax.plot(g512, i, "o", color=C["ref"], ms=6); ax.plot(g1024, i, "s", color=C["bin"], ms=6)
ax.plot([], [], "o", color=C["ref"], label="512px (4 samples)"); ax.plot([], [], "s", color=C["bin"], label="1024px (2 samples)")
ax.axvline(0, color="#888888", lw=0.8, ls="--"); ax.set_yticks(range(6)); ax.set_yticklabels(cn); ax.invert_yaxis()
ax.set_xlabel("1-bit minus FP16 reference (GenEval category score)"); ax.legend(frameon=False, loc="upper left"); fig.savefig(O + "fig_resolution.pdf"); plt.close(fig)
# 5 diversity
dv = [("FP16 ref", t.loc["ref_r512", "lpips_div"], C["ref"]), ("NF4", t.loc["ref_nf4_r512", "lpips_div"], C["nf4"]), ("Ternary", t.loc["tern_r512", "lpips_div"], C["tern"]), ("1-bit", t.loc["bin_r512", "lpips_div"], C["bin"])]
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.bar([d[0] for d in dv], [d[1] for d in dv], color=[d[2] for d in dv], width=0.6)
for i, d in enumerate(dv): ax.text(i, d[1] + 0.008, f"{d[1]:.3f}", ha="center", fontsize=8)
ax.set_ylabel("Mean pairwise LPIPS across seeds"); ax.set_ylim(0, 0.65); fig.savefig(O + "fig_diversity.pdf"); plt.close(fig)
# 6 qualitative grid
meta = [json.loads(l) for l in open(R + "prompts/geneval_553_prompts.jsonl")]
idxs = [("00080", "two objects"), ("00179", "counting"), ("00259", "colors"), ("00353", "position"), ("00453", "color attr.")]
rowsq = [("FP16 reference", "ref_r512"), ("NF4", "ref_nf4_r512"), ("Ternary", "tern_r512"), ("1-bit", "bin_r512")]
S = 220; fig, axes = plt.subplots(len(rowsq), len(idxs), figsize=(len(idxs) * 1.75, len(rowsq) * 1.8 + 0.8))
for j, (i, nm) in enumerate(idxs):
    pr = meta[int(i)]["prompt"]; axes[0, j].set_title("\n".join(textwrap.wrap(pr.replace("a photo of ", ""), 22)), fontsize=6.5)
    for r, (rn, tag) in enumerate(rowsq):
        im = Image.open(f"{R}images_sample/{tag}/{i}/0000.png").convert("RGB").resize((S, S)); ax = axes[r, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if j == 0: ax.set_ylabel(rn, fontsize=8)
fig.subplots_adjust(wspace=0.03, hspace=0.04); fig.savefig(O + "fig_qualitative.pdf"); plt.close(fig)
for k in range(5): print(meta[int(idxs[k][0])]["prompt"], "|", meta[int(idxs[k][0])]["tag"])
