import modal, json
app = modal.App("bonsai-lesion-sign")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "safetensors", "numpy", "huggingface_hub[hf_transfer]").env({"HF_HOME": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)

@app.function(image=img, cpu=4, memory=32768, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
def run():
    import torch, re
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download
    p = {k: hf_hub_download(r, "transformer/diffusion_pytorch_model.safetensors") for k, r in
         [("ref", "black-forest-labs/FLUX.2-klein-4B"), ("bin", "prism-ml/bonsai-image-binary-4B-unpacked")]}
    cache.commit(); res = {}
    with safe_open(p["ref"], "pt") as a, safe_open(p["bin"], "pt") as b:
        for k in a.keys():
            x, y = a.get_tensor(k).float(), b.get_tensor(k).float()
            if x.ndim != 2 or x.numel() < 1_000_000:  # non-matmul / small tensors
                res[k] = dict(kind="small", identical=bool(torch.equal(x, y)), maxabs=float((x - y).abs().max()), n=x.numel()); continue
            uniq = torch.unique(y.abs().reshape(y.shape[0], -1, 128)[:4]) if y.shape[1] % 128 == 0 else None
            groups = y.reshape(y.shape[0], -1, 128)
            binary = bool((groups.abs() - groups.abs().mean(-1, keepdim=True)).abs().max() < 1e-3 * groups.abs().mean())
            gx = x.reshape(x.shape[0], -1, 128)
            agree = float((torch.sign(x) == torch.sign(y)).float().mean())
            scale = groups.abs().mean(-1); mabs = gx.abs().mean(-1)
            res[k] = dict(kind="matmul", identical=bool(torch.equal(x, y)), binary_in_groups=binary, sign_agree=agree,
                          scale_vs_meanabs_ratio=float((scale / mabs.clamp(min=1e-12)).mean()), corr=float(torch.corrcoef(torch.stack([x.flatten()[:5_000_000], y.flatten()[:5_000_000]]))[0, 1]), n=x.numel())
    return res

@app.local_entrypoint()
def main():
    r = run.remote(); json.dump(r, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "results", "analysis", "sign_check.json"), "w"), indent=1)
    mm = {k: v for k, v in r.items() if v["kind"] == "matmul" and v["binary_in_groups"]}  # only tensors that really are binarised; the other >1M-param matmuls (modulation/embedders/norm_out) stay FP16
    sm = {k: v for k, v in r.items() if v["kind"] == "small"}
    import statistics as st
    print("matmul tensors:", len(mm), "| binary-in-groups:", sum(v["binary_in_groups"] for v in mm.values()), "| identical to ref:", sum(v["identical"] for v in mm.values()))
    ag = [v["sign_agree"] for v in mm.values()]; print("sign agreement (binarised tensors) unweighted mean/min/max: %.4f %.4f %.4f" % (st.mean(ag), min(ag), max(ag)))
    print("sign agreement parameter-weighted: %.4f" % (sum(v["sign_agree"] * v["n"] for v in mm.values()) / sum(v["n"] for v in mm.values())))
    print("scale/mean|ref| ratio mean: %.3f" % st.mean(v["scale_vs_meanabs_ratio"] for v in mm.values()), "| corr mean: %.3f" % st.mean(v["corr"] for v in mm.values()))
    print("small tensors:", len(sm), "| identical to ref:", sum(v["identical"] for v in sm.values()), "| max abs diff:", max(v["maxabs"] for v in sm.values()))
    bad = [(k, round(v["sign_agree"], 3)) for k, v in mm.items() if not v["identical"]][:0]
