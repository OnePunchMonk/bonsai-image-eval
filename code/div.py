"""Q6 diversity: mean pairwise LPIPS(alex) across seeds for the same prompt. Usage: modal run div.py --tags a,b,c"""
import modal, json, itertools
app = modal.App("bonsai-eval-div")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "torchvision", "lpips", "pillow", "numpy")
out = modal.Volume.from_name("bonsai-out")

@app.function(image=img, gpu="T4", volumes={"/out": out}, timeout=3*3600)
def div(tag: str):
    import torch, lpips, numpy as np, glob
    from PIL import Image
    out.reload()
    net = lpips.LPIPS(net="alex").cuda().eval()
    per = []
    for d in sorted(glob.glob(f"/out/{tag}/0*")):
        fs = sorted(glob.glob(d + "/samples/*.png"))
        ims = [torch.from_numpy(np.array(Image.open(f).convert("RGB").resize((256, 256)))).permute(2, 0, 1).float().div(127.5).sub(1) for f in fs]
        x = torch.stack(ims).cuda(); ds = []
        with torch.no_grad():
            for i, j in itertools.combinations(range(len(fs)), 2):
                ds.append(net(x[i:i+1], x[j:j+1]).item())
        per.append(float(np.mean(ds)))
    json.dump(per, open(f"/out/{tag}/div_per_prompt.json", "w")); out.commit()
    return dict(tag=tag, lpips_mean=float(np.mean(per)), n_prompts=len(per))

@app.local_entrypoint()
def main(tags: str):
    for r in div.map(tags.split(",")): print(r)
