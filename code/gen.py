"""Generate GenEval images for Klein 4B variants on Modal (stock diffusers, unpacked FP16 path).
Usage: modal run gen.py --system ref|bin|tern [--te fp|...] --seeds 0,1,2,3 --res 512 --limit N
Output layout (GenEval): /out/<tag>/<idx:05d>/metadata.jsonl + samples/<seed:04d>.png
"""
import modal, json, time, os

REPOS = {
    "ref": "black-forest-labs/FLUX.2-klein-4B",
    "bin": "prism-ml/bonsai-image-binary-4B-unpacked",
    "tern": "prism-ml/bonsai-image-ternary-4B-unpacked",
}
app = modal.App("bonsai-eval-gen")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
       .pip_install("torch==2.8.0", "transformers>=4.57", "accelerate", "safetensors", "sentencepiece",
                    "git+https://github.com/huggingface/diffusers.git", "huggingface_hub[hf_transfer]", "bitsandbytes", "hqq")
       .env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
       .add_local_file("evaluation_metadata.jsonl", "/meta.jsonl"))
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)
out = modal.Volume.from_name("bonsai-out", create_if_missing=True)

@app.function(image=img, gpu="A10G", volumes={"/cache": cache, "/out": out},
              secrets=[modal.Secret.from_name("huggingface")], timeout=3*3600)
def gen(system: str, te: str, seeds: list, res: int, limit: int, tag: str, quant: str = "none"):
    import torch
    from diffusers import Flux2KleinPipeline
    kw = {}
    if quant != "none":
        from diffusers import Flux2Transformer2DModel
        if quant == "int8rtn":  # W8A16 round-to-nearest, per-output-channel symmetric, dequant on the fly
            import torch.nn as nn, torch.nn.functional as F
            class W8Linear(nn.Module):
                def __init__(self, lin):
                    super().__init__()
                    w = lin.weight.data.float(); sc = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
                    self.register_buffer("wq", torch.round(w / sc).clamp(-127, 127).to(torch.int8))
                    self.register_buffer("sc", sc.to(torch.bfloat16)); self.bias = lin.bias
                def forward(self, x):
                    return F.linear(x, self.wq.to(x.dtype) * self.sc, self.bias)
            tr = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", torch_dtype=torch.bfloat16)
            def swap(m):
                for n, c in m.named_children():
                    if isinstance(c, nn.Linear): setattr(m, n, W8Linear(c))
                    else: swap(c)
            tr.to("cuda"); swap(tr); kw["transformer"] = tr
        else:
            from diffusers import BitsAndBytesConfig
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            kw["transformer"] = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", quantization_config=qc, torch_dtype=torch.bfloat16)
    pipe = Flux2KleinPipeline.from_pretrained(REPOS[system], torch_dtype=torch.bfloat16, **kw)
    tbytes = sum(p.numel() * p.element_size() for p in list(pipe.transformer.parameters()) + list(pipe.transformer.buffers()))
    pipe.to("cuda")
    if te == "hqq4":  # Q5: self-quantised HQQ int4 (g64) Qwen3-4B; repos ship identical FP TE, so swap-by-repo is a no-op
        import torch.nn as nn
        from hqq.core.quantize import HQQLinear, BaseQuantizeConfig
        qcfg = BaseQuantizeConfig(nbits=4, group_size=64)
        te_m = pipe.text_encoder
        def swap(m):
            for n, c in m.named_children():
                if isinstance(c, nn.Linear): setattr(m, n, HQQLinear(c, qcfg, compute_dtype=torch.bfloat16, device="cuda"))
                else: swap(c)
        swap(te_m.model.layers); torch.cuda.empty_cache()
    if te == "prism_hqq":  # Prism's shipped HQQ int4 Qwen3 pack (gemlite repo), loaded with the hqq library
        from huggingface_hub import snapshot_download
        from hqq.models.hf.base import AutoHQQHFModel
        p = snapshot_download("prism-ml/bonsai-image-binary-4B-gemlite-1bit", allow_patterns=["text_encoder-hqq-4bit/*"])
        old = pipe.text_encoder; pipe.text_encoder = None; del old; torch.cuda.empty_cache()
        pipe.text_encoder = AutoHQQHFModel.from_quantized(p + "/text_encoder-hqq-4bit", compute_dtype=torch.bfloat16, device="cuda")
    cache.commit()
    prompts = [json.loads(l) for l in open("/meta.jsonl")][: limit or None]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); n = 0
    for i, md in enumerate(prompts):
        d = f"/out/{tag}/{i:05d}"; os.makedirs(d + "/samples", exist_ok=True)
        json.dump(md, open(d + "/metadata.jsonl", "w"))
        for s in seeds:
            p = f"{d}/samples/{s:04d}.png"
            if os.path.exists(p): continue
            g = torch.Generator("cuda").manual_seed(s * 100003 + i)
            im = pipe(prompt=md["prompt"], height=res, width=res, num_inference_steps=4, guidance_scale=1.0, generator=g).images[0]
            im.save(p); n += 1
    dt = time.time() - t0
    stats = dict(tag=tag, imgs=n, sec=dt, sec_per_img=dt / max(n, 1), peak_gb=torch.cuda.max_memory_allocated() / 1e9, dit_gb=tbytes / 1e9, quant=quant)
    json.dump(stats, open(f"/out/{tag}/stats.json", "w")); out.commit()
    return stats

@app.local_entrypoint()
def main(system: str = "ref", te: str = "own", seeds: str = "0,1,2,3", res: int = 512, limit: int = 0, tag: str = "", quant: str = "none"):
    tag = tag or f"{system}{'_' + quant if quant != 'none' else ''}_r{res}"
    print(gen.remote(system, te, [int(x) for x in seeds.split(",")], res, limit, tag, quant))
