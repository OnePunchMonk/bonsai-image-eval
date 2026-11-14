import json, textwrap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "savefig.bbox": "tight"})
R = "/Users/aggar/Desktop/bonsai-eval-results/"; sel = json.load(open("res/failure_selection.json"))["selected"]
rows = [("FP16 reference", "ref_r512"), ("NF4", "ref_nf4_r512"), ("Ternary", "tern_r512"), ("1-bit", "bin_r512")]
lab = {"counting": "count", "position": "position", "two_object": "two obj."}
fig, axes = plt.subplots(len(rows), len(sel), figsize=(len(sel) * 1.1, len(rows) * 1.15 + 0.7))
for j, (pid, cat, pr) in enumerate(sel):
    axes[0, j].set_title("\n".join(textwrap.wrap(pr.replace("a photo of ", ""), 17)) + f"\n[{lab[cat]}]", fontsize=5.5)
    for r, (rn, tag) in enumerate(rows):
        ax = axes[r, j]; ax.imshow(Image.open(f"{R}images_selected/{tag}/{pid:05d}/0000.png").convert("RGB").resize((200, 200)))
        ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        if j == 0: ax.set_ylabel(rn, fontsize=7)
fig.subplots_adjust(wspace=0.03, hspace=0.03); fig.savefig("/Users/aggar/Desktop/bonsai-eval-results/paper/figs/fig_failures.pdf")
