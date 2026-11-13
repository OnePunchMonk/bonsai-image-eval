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
       .add_local_file("evaluation_metadata.jsonl", "/meta.jsonl").add_local_file("dpg_prompts.jsonl", "/dpg.jsonl"))
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)
out = modal.Volume.from_name("bonsai-out", create_if_missing=True)

@app.function(image=img, gpu="A10G", volumes={"/cache": cache, "/out": out},
              secrets=[modal.Secret.from_name("huggingface")], timeout=3*3600)
def gen(system: str, te: str, seeds: list, res: int, limit: int, tag: str, quant: str = "none", bench: str = "geneval", hybrid: str = "", hybrid_from: str = "ref", dtype: str = "bf16"):
    import torch
    DT = torch.float16 if dtype == "fp16" else torch.bfloat16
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
        elif quant.startswith("hqq"):  # ordinary data-free HQQ PTQ on the 100 block linears (others stay FP16, as in Bonsai); name: hqq<bits>g<group>
            import re as _re, torch.nn as nn
            from hqq.core.quantize import HQQLinear, BaseQuantizeConfig
            nb, gs = [int(x) for x in _re.match(r"hqq(\d)g(\d+)", quant).groups()]
            qcfg = BaseQuantizeConfig(nbits=nb, group_size=gs)
            tr = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", torch_dtype=torch.bfloat16)
            def swapq(m):
                for n_, c in m.named_children():
                    if isinstance(c, nn.Linear): setattr(m, n_, HQQLinear(c, qcfg, compute_dtype=torch.bfloat16, device="cuda"))
                    else: swapq(c)
            swapq(tr.transformer_blocks); swapq(tr.single_transformer_blocks); torch.cuda.empty_cache(); kw["transformer"] = tr
        else:
            from diffusers import BitsAndBytesConfig
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            kw["transformer"] = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", quantization_config=qc, torch_dtype=torch.bfloat16)
    pipe = Flux2KleinPipeline.from_pretrained(REPOS[system], torch_dtype=DT, **kw)
    tbytes = sum(p.numel() * p.element_size() for p in list(pipe.transformer.parameters()) + list(pipe.transformer.buffers()))
    if hybrid:  # lesion study: restore FP16 Klein tensors of the given classes into the (1-bit) checkpoint
        import re
        from safetensors import safe_open
        from huggingface_hub import hf_hub_download
        def tags(k):
            m = re.match(r"transformer_blocks\.(\d+)\.(.*)", k); n = re.match(r"single_transformer_blocks\.(\d+)\.(.*)", k); t = set()
            if m and re.fullmatch(r"attn\.(to_q|to_k|to_v|to_out\.0)\.weight", m.group(2)): t |= {"dbl_img_attn", "img_stream", "all_dbl"}
            elif m and re.fullmatch(r"attn\.(add_q_proj|add_k_proj|add_v_proj|to_add_out)\.weight", m.group(2)): t |= {"dbl_txt_attn", "txt_stream", "all_dbl"}
            elif m and re.fullmatch(r"ff\.linear_(in|out)\.weight", m.group(2)): t |= {"dbl_img_mlp", "img_stream", "all_dbl"}
            elif m and re.fullmatch(r"ff_context\.linear_(in|out)\.weight", m.group(2)): t |= {"dbl_txt_mlp", "txt_stream", "all_dbl"}
            elif n and n.group(2) == "attn.to_qkv_mlp_proj.weight": t |= {"sgl_in", "all_sgl", "sgl_early" if int(n.group(1)) < 10 else "sgl_late"}
            elif n and n.group(2) == "attn.to_out.weight": t |= {"sgl_out", "all_sgl", "sgl_early" if int(n.group(1)) < 10 else "sgl_late"}
            else: t |= {"other"}
            return t
        want = set(hybrid.split("+")); sd = pipe.transformer.state_dict(); nrest = 0; nparam = 0
        with safe_open(hf_hub_download(REPOS[hybrid_from], "transformer/diffusion_pytorch_model.safetensors"), "pt") as f:
            for k in f.keys():
                if tags(k) & want:
                    sd[k].copy_(f.get_tensor(k).to(sd[k].dtype)); nrest += 1; nparam += sd[k].numel()
        print("HYBRID", hybrid, "restored tensors:", nrest, "params:", nparam)
        tbytes_hyb = nparam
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
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); n = 0
    if bench == "dpg":  # DPG-Bench: one image per prompt, named by item_id, seed = prompt index
        dp = [json.loads(l) for l in open("/dpg.jsonl")][: limit or None]; os.makedirs(f"/out/{tag}", exist_ok=True)
        for i, md in enumerate(dp):
            p = f"/out/{tag}/{md['item_id']}.png"
            if os.path.exists(p): continue
            g = torch.Generator("cuda").manual_seed(i)
            pipe(prompt=md["prompt"], height=res, width=res, num_inference_steps=4, guidance_scale=1.0, generator=g).images[0].save(p); n += 1
        dt = time.time() - t0
        stats = dict(tag=tag, imgs=n, sec=dt, sec_per_img=dt / max(n, 1), peak_gb=torch.cuda.max_memory_allocated() / 1e9, dit_gb=tbytes / 1e9, quant=quant)
        json.dump(stats, open(f"/out/{tag}/stats.json", "w")); out.commit(); return stats
    prompts = [json.loads(l) for l in open("/meta.jsonl")][: limit or None]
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
    stats = dict(tag=tag, imgs=n, sec=dt, sec_per_img=dt / max(n, 1), peak_gb=torch.cuda.max_memory_allocated() / 1e9, dit_gb=tbytes / 1e9, quant=quant, hybrid=hybrid, restored_params=(tbytes_hyb if hybrid else 0))
    json.dump(stats, open(f"/out/{tag}/stats.json", "w")); out.commit()
    return stats

@app.local_entrypoint()
def main(system: str = "ref", te: str = "own", seeds: str = "0,1,2,3", res: int = 512, limit: int = 0, tag: str = "", quant: str = "none", bench: str = "geneval", hybrid: str = "", hybrid_from: str = "ref", dtype: str = "bf16"):
    tag = tag or f"{system}{'_' + quant if quant != 'none' else ''}_r{res}"
    print(gen.remote(system, te, [int(x) for x in seeds.split(",")], res, limit, tag, quant, bench, hybrid, hybrid_from, dtype))
