"""Generate GenEval images for Klein 4B variants on Modal (stock diffusers, unpacked FP16 path).
Usage: modal run gen.py --system ref|bin|tern [--te own|hqq4|prism_hqq] [--quant none|int8rtn|nf4|hqq<bits>g<group>] [--noise cuda|vendor_cpu] --seeds 0,1,2,3 --res 512 --limit N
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
def gen(system: str, te: str, seeds: list, res: int, limit: int, tag: str, quant: str = "none", bench: str = "geneval", hybrid: str = "", hybrid_from: str = "ref", dtype: str = "bf16", noise: str = "cuda"):
    import torch
    DT = torch.float16 if dtype == "fp16" else torch.bfloat16
    import re as _re0
    if system not in REPOS: raise ValueError(f"unknown --system {system!r}; expected one of {sorted(REPOS)}")
    if te not in ("own", "hqq4", "prism_hqq"): raise ValueError(f"unknown --te {te!r}; expected own|hqq4|prism_hqq (swapping the encoder by repo is a no-op: the repos ship the same FP encoder)")
    if not (quant in ("none", "int8rtn", "nf4") or _re0.fullmatch(r"hqq[1-4]g(16|32|64|128|256)", quant)): raise ValueError(f"unknown --quant {quant!r}; expected none|int8rtn|nf4|hqq<bits>g<group>")
    if dtype not in ("bf16", "fp16"): raise ValueError(f"unknown --dtype {dtype!r}")
    if noise not in ("cuda", "vendor_cpu"): raise ValueError(f"unknown --noise {noise!r}")
    if hybrid_from not in REPOS: raise ValueError(f"unknown --hybrid_from {hybrid_from!r}")
    if hybrid and not set(hybrid.split("+")) <= {"dbl_img_attn", "dbl_txt_attn", "dbl_img_mlp", "dbl_txt_mlp", "sgl_in", "sgl_out", "sgl_early", "sgl_late", "all_dbl", "all_sgl", "img_stream", "txt_stream", "other"}: raise ValueError(f"unknown --hybrid class in {hybrid!r}")
    if bench == "dpg" and noise != "cuda": raise ValueError("--noise vendor_cpu is only implemented for --bench geneval")
    if bench not in ("geneval", "dpg"): raise ValueError(f"unknown --bench {bench!r}")

    def _quant_meta_bytes(model):
        """Bytes of quantiser side-information that parameters()/buffers() do not see: HQQ scale/zero, bitsandbytes absmax/code (+ nested state)."""
        tot = 0
        def tb(t): return t.numel() * t.element_size() if hasattr(t, "numel") else 0
        for m in model.modules():
            meta = getattr(m, "meta", None)
            def _walk(o):  # HQQ meta: scale/zero tensors plus, with quant_zero/quant_scale, nested meta_zero/meta_scale dicts
                if torch.is_tensor(o): return tb(o)
                if isinstance(o, dict): return sum(_walk(v) for v in o.values())
                return 0
            if isinstance(meta, dict): tot += _walk(meta)
            w = getattr(m, "weight", None); qs = getattr(w, "quant_state", None)
            while qs is not None:
                tot += tb(getattr(qs, "absmax", None)) + tb(getattr(qs, "code", None)) + tb(getattr(qs, "offset", None))
                qs = getattr(qs, "state2", None)
        return tot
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
                    self.register_buffer("sc", sc.to(DT)); self.bias = lin.bias
                def forward(self, x):
                    return F.linear(x, self.wq.to(x.dtype) * self.sc, self.bias)
            tr = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", torch_dtype=DT)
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
            tr = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", torch_dtype=DT)
            def swapq(m):
                for n_, c in m.named_children():
                    if isinstance(c, nn.Linear): setattr(m, n_, HQQLinear(c, qcfg, compute_dtype=DT, device="cuda"))
                    else: swapq(c)
            swapq(tr.transformer_blocks); swapq(tr.single_transformer_blocks); torch.cuda.empty_cache(); kw["transformer"] = tr
        elif quant == "nf4":
            from diffusers import BitsAndBytesConfig
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DT)
            kw["transformer"] = Flux2Transformer2DModel.from_pretrained(REPOS[system], subfolder="transformer", quantization_config=qc, torch_dtype=DT)
    pipe = Flux2KleinPipeline.from_pretrained(REPOS[system], torch_dtype=DT, **kw)
    tbytes = sum(p.numel() * p.element_size() for p in list(pipe.transformer.parameters()) + list(pipe.transformer.buffers()))
    tmeta = _quant_meta_bytes(pipe.transformer)  # NOTE: dit_gb alone under-counts quantised models by this much; use dit_gb_total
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
                if isinstance(c, nn.Linear): setattr(m, n, HQQLinear(c, qcfg, compute_dtype=DT, device="cuda"))
                else: swap(c)
        swap(te_m.model.layers); torch.cuda.empty_cache()
    if te == "prism_hqq":  # Prism's shipped HQQ int4 Qwen3 pack (gemlite repo), loaded with the hqq library
        from huggingface_hub import snapshot_download
        from hqq.models.hf.base import AutoHQQHFModel
        p = snapshot_download("prism-ml/bonsai-image-binary-4B-gemlite-1bit", allow_patterns=["text_encoder-hqq-4bit/*"])
        old = pipe.text_encoder; pipe.text_encoder = None; del old; torch.cuda.empty_cache()
        pipe.text_encoder = AutoHQQHFModel.from_quantized(p + "/text_encoder-hqq-4bit", compute_dtype=DT, device="cuda")
    cache.commit()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); n = 0
    if bench == "dpg":  # DPG-Bench: one image per prompt, named by item_id, seed = prompt index
        dp = [json.loads(l) for l in open("/dpg.jsonl")][: limit or None]; os.makedirs(f"/out/{tag}", exist_ok=True)
        for i, md in enumerate(dp):
            p = f"/out/{tag}/{md['item_id']}.png"
            if os.path.exists(p): continue
            g = torch.Generator("cuda").manual_seed(i)
            tmp = f"/out/{tag}/.tmp_{md['item_id']}.png"; pipe(prompt=md["prompt"], height=res, width=res, num_inference_steps=4, guidance_scale=1.0, generator=g).images[0].save(tmp); os.replace(tmp, p); n += 1
            if n % 100 == 0: out.commit()
        dt = time.time() - t0
        stats = dict(tag=tag, imgs=len([f for f in os.listdir(f"/out/{tag}") if f.endswith(".png")]), imgs_generated_this_call=n, sec=dt, sec_per_img=(dt / n if n else None), peak_gb=torch.cuda.max_memory_allocated() / 1e9, dit_gb=tbytes / 1e9, quant_meta_gb=tmeta / 1e9, dit_gb_total=(tbytes + tmeta) / 1e9, quant=quant)
        sp = f"/out/{tag}/stats.json"
        if n or not os.path.exists(sp): json.dump(stats, open(sp, "w"))  # a pure-resume call (n == 0) must not clobber the original timing stats
        out.commit(); return stats
    prompts = [json.loads(l) for l in open("/meta.jsonl")][: limit or None]
    for i, md in enumerate(prompts):
        d = f"/out/{tag}/{i:05d}"; os.makedirs(d + "/samples", exist_ok=True)
        json.dump(md, open(d + "/metadata.jsonl", "w"))
        for s in seeds:
            p = f"{d}/samples/{s:04d}.png"
            if os.path.exists(p): continue
            if noise == "vendor_cpu":  # same initial noise as Prism's image-studio loop (CPU generator, fp32, (1,128,res/16,res/16)) -> per-image pairing with gl.py runs
                lat = torch.randn((1, 128, res // 16, res // 16), generator=torch.Generator("cpu").manual_seed(s * 100003 + i), dtype=torch.float32)
                im = pipe(prompt=md["prompt"], height=res, width=res, num_inference_steps=4, guidance_scale=1.0, latents=lat).images[0]
            else:
                g = torch.Generator("cuda").manual_seed(s * 100003 + i)
                im = pipe(prompt=md["prompt"], height=res, width=res, num_inference_steps=4, guidance_scale=1.0, generator=g).images[0]
            tmp = f"{d}/.tmp_{s:04d}.png"; im.save(tmp); os.replace(tmp, p); n += 1  # temp file outside samples/ so a crash never leaves a stray .png that scorers or counters would pick up
            if n % 100 == 0: out.commit()
    dt = time.time() - t0
    n_disk = sum(len(os.listdir(f"/out/{tag}/{d_}/samples")) for d_ in os.listdir(f"/out/{tag}") if os.path.isdir(f"/out/{tag}/{d_}/samples"))
    # on a resumed run `n` counts only the images generated in THIS call; timing is per generated image, and imgs is the total on disk.
    stats = dict(tag=tag, imgs=n_disk, imgs_generated_this_call=n, sec=dt, sec_per_img=(dt / n if n else None), peak_gb=torch.cuda.max_memory_allocated() / 1e9, dit_gb=tbytes / 1e9, quant_meta_gb=tmeta / 1e9, dit_gb_total=(tbytes + tmeta) / 1e9, quant=quant, hybrid=hybrid, restored_params=(tbytes_hyb if hybrid else 0))
    sp = f"/out/{tag}/stats.json"
    if n or not os.path.exists(sp): json.dump(stats, open(sp, "w"))
    out.commit()
    return stats

@app.local_entrypoint()
def main(system: str = "ref", te: str = "own", seeds: str = "0,1,2,3", res: int = 512, limit: int = 0, tag: str = "", quant: str = "none", bench: str = "geneval", hybrid: str = "", hybrid_from: str = "ref", dtype: str = "bf16", noise: str = "cuda", spawn: bool = False):
    tag = tag or f"{system}{'_' + quant if quant != 'none' else ''}_r{res}"
    a = (system, te, [int(x) for x in seeds.split(",")], res, limit, tag, quant, bench, hybrid, hybrid_from, dtype, noise)
    print(gen.spawn(*a).object_id if spawn else gen.remote(*a))  # --spawn: server-side call id, client may exit (use with modal run --detach)
