"""Velocity probe: how large is the conditional signal ||v_cond - v_uncond|| along the 4-step distilled trajectory?
The trajectory follows v_cond (no guidance); v_uncond is evaluated at the same latents with the empty-prompt embedding. Per-step stats are saved per prompt.
Usage: modal run velprobe.py --systems ref,bin --stride 5 --seed 0 --res 512 --tag velprobe"""
import modal, json, os
REPOS = {"ref": "black-forest-labs/FLUX.2-klein-4B", "bin": "prism-ml/bonsai-image-binary-4B-unpacked", "tern": "prism-ml/bonsai-image-ternary-4B-unpacked"}
app = modal.App("bonsai-eval-velprobe")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
       .pip_install("torch==2.8.0", "transformers>=4.57", "accelerate", "safetensors", "sentencepiece", "git+https://github.com/huggingface/diffusers.git", "huggingface_hub[hf_transfer]")
       .env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"}).add_local_file("evaluation_metadata.jsonl", "/meta.jsonl"))
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True); out = modal.Volume.from_name("bonsai-out", create_if_missing=True)

@app.function(image=img, gpu="A10G", volumes={"/cache": cache, "/out": out}, secrets=[modal.Secret.from_name("huggingface")], timeout=2 * 3600)
def run(systems: list, stride: int, seed: int, res: int, tag: str):
    import torch, contextlib
    allp = [json.loads(l) for l in open("/meta.jsonl")]; idx = list(range(0, len(allp), stride)); res_all = {}  # stride keeps all 6 categories (file is ordered by category)
    for system in systems:
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(REPOS[system], torch_dtype=torch.bfloat16).to("cuda")
        with torch.no_grad(): ue = pipe.encode_prompt(prompt="", device="cuda")[0]
        main = pipe.transformer; rec = []
        class Probe(torch.nn.Module):
            def __init__(s): super().__init__(); s.main = main
            @property
            def device(s): return s.main.device
            @property
            def dtype(s): return s.main.dtype
            @property
            def config(s): return s.main.config
            def cache_context(s, *a, **k): return contextlib.nullcontext()
            def forward(s, *a, **k):
                assert "encoder_hidden_states" in k and k["encoder_hidden_states"].shape[1:] == ue.shape[1:], "unexpected call signature"
                vc = s.main(*a, **k)[0]; k2 = dict(k); k2["encoder_hidden_states"] = ue.expand(k["encoder_hidden_states"].shape[0], -1, -1)
                vu = s.main(*a, **k2)[0]; c = vc.float().flatten(1); u = vu.float().flatten(1); d = c - u
                rec[-1].append(dict(abs=d.norm(dim=1).mean().item(), rel=(d.norm(dim=1) / c.norm(dim=1).clamp_min(1e-12)).mean().item(), cos=torch.nn.functional.cosine_similarity(c, u, dim=1).mean().item()))
                return (vc,)
        pipe.transformer = Probe(); per = []
        for i in idx:
            md = allp[i]; rec.append([]); g = torch.Generator("cuda").manual_seed(seed * 100003 + i)
            with torch.no_grad(): pipe(prompt=md["prompt"], height=res, width=res, generator=g, num_inference_steps=4, guidance_scale=1.0, output_type="latent")
            assert len(rec[-1]) == 4, f"expected 4 transformer calls, got {len(rec[-1])}"
            per.append(dict(i=i, tag=md.get("tag"), steps=rec[-1]))
        res_all[system] = per; del pipe, main, ue, Probe; import gc; gc.collect(); torch.cuda.empty_cache()
    os.makedirs(f"/out/{tag}", exist_ok=True)
    with open(f"/out/{tag}/velprobe.json", "w") as f: json.dump(dict(res=res, seed=seed, stride=stride, systems=res_all), f)
    out.commit()
    return {s: [sum(p["steps"][t]["rel"] for p in v) / len(v) for t in range(4)] for s, v in res_all.items()}

@app.local_entrypoint()
def main(systems: str = "ref,bin", stride: int = 5, seed: int = 0, res: int = 512, tag: str = "velprobe"):
    print(run.remote(systems.split(","), stride, seed, res, tag))
