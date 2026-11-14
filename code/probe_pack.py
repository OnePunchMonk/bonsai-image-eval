import modal
app = modal.App("bonsai-pack-probe")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "huggingface_hub[hf_transfer]", "numpy").env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)
@app.function(image=img, cpu=2, memory=16384, volumes={"/cache": cache}, timeout=1800)
def run():
    import torch
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("prism-ml/bonsai-image-binary-4B-gemlite-1bit", "transformer-gemlite-int1/state_dict.pt")
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        return "weights_only load FAILED: " + str(e)[:600]
    ks = list(sd.keys()); out = [f"type={type(sd).__name__} n={len(ks)}"]
    for k in ks[:14]: v = sd[k]; out.append(f"{k} {tuple(v.shape) if hasattr(v,'shape') else type(v)} {getattr(v,'dtype','')}")
    return "\n".join(out)
@app.local_entrypoint()
def main(): print(run.remote())
