"""Write results/analysis/headers.json = {"ref": {tensor: {"shape": [...], "dtype": ...}}} from the safetensors header of the Klein 4B transformer
(HTTP range request on the public file; no weights are downloaded). lesion_analysis.py reads it for per-class parameter counts."""
import json, os, struct, urllib.request
URL = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/transformer/diffusion_pytorch_model.safetensors"
def get(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=60).read()
n = struct.unpack("<Q", get(0, 7))[0]
h = json.loads(get(8, 8 + n - 1)); h.pop("__metadata__", None)
out = {"ref": {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in h.items()}}
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "analysis", "headers.json")
json.dump(out, open(p, "w")); print(len(out["ref"]), "tensors ->", os.path.normpath(p))
