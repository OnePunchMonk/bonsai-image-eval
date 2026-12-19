"""Run Prism's own inference path (image-studio backend_gpu diffusion_forward) on GenEval.
arm=gemlite: their packed 1-bit transformer + gemlite HQQ text encoder.  arm=unpacked: our unpacked fp16 1-bit weights through the SAME loop (isolates kernel vs pipeline code).
Usage: modal run gl.py --arm gemlite|unpacked --seeds 0,1,2,3 --res 512 --limit N --tag T"""
import modal, json, time, os
app = modal.App("bonsai-eval-gl")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
       .pip_install("torch==2.8.0", "transformers>=4.57", "accelerate", "safetensors", "sentencepiece", "numpy",
                    "git+https://github.com/huggingface/diffusers.git", "huggingface_hub[hf_transfer]", "hqq", "gemlite")
       .run_commands("git clone https://github.com/PrismML-Eng/image-studio.git /opt/image-studio")
       .env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/opt/image-studio", "TRITON_CACHE_DIR": "/cache/triton"})
       .add_local_file("evaluation_metadata.jsonl", "/meta.jsonl"))
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)
out = modal.Volume.from_name("bonsai-out", create_if_missing=True)
GL = "prism-ml/bonsai-image-binary-4B-gemlite-1bit"

@app.function(image=img, gpu="A10G", volumes={"/cache": cache, "/out": out}, secrets=[modal.Secret.from_name("huggingface")], timeout=4*3600)
def run(arm: str, seeds: list, res: int, limit: int, tag: str):
    import torch
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from backend_gpu import pipeline_gpu as pg, diffusion_klein as dk
    p = Path(snapshot_download(GL))
    if arm == "gemlite":
        tr = pg._load_gemlite_transformer(p / "transformer-gemlite-int1", device="cuda:0")
    else:
        from diffusers import Flux2Transformer2DModel
        tr = Flux2Transformer2DModel.from_pretrained("prism-ml/bonsai-image-binary-4B-unpacked", subfolder="transformer", torch_dtype=torch.float16).to("cuda").eval()
        tr._inference_dtype = torch.float16
    te = pg._load_text_encoder(p / "text_encoder-hqq-4bit", device="cuda:0")
    vae = pg._load_vae(p / "vae", device="cuda:0"); tok = pg._load_tokenizer(str(p / "text_encoder-hqq-4bit" / "tokenizer"))
    cache.commit(); torch.cuda.reset_peak_memory_stats()
    prompts = [json.loads(l) for l in open("/meta.jsonl")][: limit or None]; t0 = time.time(); n = 0
    for i, md in enumerate(prompts):
        d = f"/out/{tag}/{i:05d}"; os.makedirs(d + "/samples", exist_ok=True); json.dump(md, open(d + "/metadata.jsonl", "w"))
        for s in seeds:
            f = f"{d}/samples/{s:04d}.png"
            if os.path.exists(f): continue
            dk.diffusion_forward(tr, te, tok, vae, md["prompt"], height=res, width=res, seed=s * 100003 + i, scheduler=None).save(f"{d}/.tmp_{s:04d}.png"); os.replace(f"{d}/.tmp_{s:04d}.png", f); n += 1  # atomic: a crash never leaves a truncated PNG that resume would skip
            if n % 100 == 0: out.commit(); cache.commit()  # persist progress and compiled Triton kernels
    dt = time.time() - t0
    n_disk = sum(len(os.listdir(f"/out/{tag}/{d_}/samples")) for d_ in os.listdir(f"/out/{tag}") if os.path.isdir(f"/out/{tag}/{d_}/samples"))
    st = dict(tag=tag, arm=arm, imgs=n_disk, imgs_generated_this_call=n, sec=dt, sec_per_img=(dt / n if n else None), peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    if n or not os.path.exists(f"/out/{tag}/stats.json"): json.dump(st, open(f"/out/{tag}/stats.json", "w"))
    out.commit(); return st

@app.local_entrypoint()
def main(arm: str = "gemlite", seeds: str = "0,1,2,3", res: int = 512, limit: int = 0, tag: str = "", spawn: bool = False):
    a = (arm, [int(x) for x in seeds.split(",")], res, limit, tag or f"gl_{arm}_r{res}")
    print(run.spawn(*a).object_id if spawn else run.remote(*a))
