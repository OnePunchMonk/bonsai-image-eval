"""Ideas 2/3. mode=ag: autoguidance, v = v_ref + w (v_ref - v_bin).  mode=cfg: true CFG on the distilled model (negative prompt '').  mode=steps: plain N-step control.
Usage: modal run guide.py --mode ag --system ref --vals 0.5,1,2 --seeds 0 --tagbase ag"""
import modal, json, time, os, contextlib
REPOS = {"ref": "black-forest-labs/FLUX.2-klein-4B", "bin": "prism-ml/bonsai-image-binary-4B-unpacked", "tern": "prism-ml/bonsai-image-ternary-4B-unpacked"}
app = modal.App("bonsai-eval-guide")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
       .pip_install("torch==2.8.0", "transformers>=4.57", "accelerate", "safetensors", "sentencepiece", "git+https://github.com/huggingface/diffusers.git",
                    "huggingface_hub[hf_transfer]", "bitsandbytes", "hqq")
       .env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"}).add_local_file("evaluation_metadata.jsonl", "/meta.jsonl"))
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True); out = modal.Volume.from_name("bonsai-out", create_if_missing=True)

@app.function(image=img, gpu="A10G", volumes={"/cache": cache, "/out": out}, secrets=[modal.Secret.from_name("huggingface")], timeout=4 * 3600)
def run(mode: str, system: str, vals: list, seeds: list, limit: int, tagbase: str, res: int = 512):
    import torch
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
    pipe = Flux2KleinPipeline.from_pretrained(REPOS[system], torch_dtype=torch.bfloat16).to("cuda")
    prompts = [json.loads(l) for l in open("/meta.jsonl")][: limit or None]; stats = []
    if mode == "ag":  # precompute embeds, evict the text encoder, then hold two transformers on the GPU
        embs = []
        with torch.no_grad():
            for md in prompts: embs.append(pipe.encode_prompt(prompt=md["prompt"], device="cuda")[0].cpu())
        pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
        weak = Flux2Transformer2DModel.from_pretrained(REPOS["bin"], subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda")
        main = pipe.transformer
        class AG(torch.nn.Module):
            def __init__(s, w): super().__init__(); s.main, s.weak, s.w = main, weak, w
            @property
            def device(s): return s.main.device
            @property
            def dtype(s): return s.main.dtype
            @property
            def config(s): return s.main.config
            def cache_context(s, name): return contextlib.nullcontext()
            def forward(s, *a, **k):
                vm = s.main(*a, **k)[0]; vw = s.weak(*a, **k)[0]; return (vm + s.w * (vm - vw),)
    for v in vals:
        tag = f"{tagbase}_{str(v).replace('.', 'p')}_r{res}"; t0 = time.time(); n = 0
        if mode == "ag": pipe.transformer = AG(float(v))
        if mode == "cfg": pipe.register_to_config(is_distilled=False)
        for i, md in enumerate(prompts):
            d = f"/out/{tag}/{i:05d}"; os.makedirs(d + "/samples", exist_ok=True); json.dump(md, open(d + "/metadata.jsonl", "w"))
            for s in seeds:
                p = f"{d}/samples/{s:04d}.png"
                if os.path.exists(p): continue
                g = torch.Generator("cuda").manual_seed(s * 100003 + i)
                kw = dict(height=res, width=res, generator=g)
                if mode == "ag": kw.update(prompt_embeds=embs[i].to("cuda"), num_inference_steps=4, guidance_scale=1.0)
                elif mode == "cfg": kw.update(prompt=md["prompt"], num_inference_steps=4, guidance_scale=float(v))
                else: kw.update(prompt=md["prompt"], num_inference_steps=int(v), guidance_scale=1.0)
                pipe(**kw).images[0].save(p); n += 1
        dt = time.time() - t0; st = dict(tag=tag, mode=mode, system=system, val=v, imgs_generated_this_call=n, sec_per_img=(dt / n if n else None))
        if n or not os.path.exists(f"/out/{tag}/stats.json"): json.dump(st, open(f"/out/{tag}/stats.json", "w"))  # a pure resume must not clobber the original timing
        out.commit(); stats.append(st)
    return stats

@app.local_entrypoint()
def main(mode: str, system: str = "ref", vals: str = "1", seeds: str = "0", limit: int = 0, tagbase: str = "g", res: int = 512):
    print(run.remote(mode, system, [x for x in vals.split(",")], [int(x) for x in seeds.split(",")], limit, tagbase, res))
