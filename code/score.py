"""GenEval scoring (official detector, Mask2Former + OpenCLIP) on Modal. Reads /out/<tag>, writes /out/<tag>/results.jsonl + summary.json.
Usage: modal run score.py --tag ref_r512"""
import modal, json, subprocess, os
app = modal.App("bonsai-eval-score")
img = (modal.Image.from_registry("pytorch/pytorch:1.13.1-cuda11.6-cudnn8-devel", add_python=None)
       .apt_install("git", "wget", "libgl1", "libglib2.0-0", "ninja-build")
       .pip_install("openmim", "numpy==1.23.5", "pandas", "open_clip_torch==2.20.0", "clip-benchmark==1.4.0", "pillow<10",
                    "protobuf<4", "setuptools<70", "yapf==0.40.1", "addict", "terminaltables", "pycocotools", "scipy", "matplotlib", "timm==0.9.2")
       .run_commands("pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.13/index.html",
                     "git clone https://github.com/djghosh13/geneval /geneval",
                     "git clone -b 2.x https://github.com/open-mmlab/mmdetection /mmdet && cd /mmdet && pip install -v -e .",
                     "pip install --force-reinstall --no-deps numpy==1.23.5 && python -c 'import torch,numpy;print(numpy.__version__, torch.from_numpy(numpy.zeros(2)))'",
                     "mkdir -p /models && wget -q https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth -O /models/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"))
out = modal.Volume.from_name("bonsai-out")
cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)

@app.function(image=img, gpu="T4", volumes={"/out": out, "/root/.cache": cache}, timeout=4*3600)
def score(tag: str):
    out.reload()
    r = subprocess.run(["python", "/geneval/evaluation/evaluate_images.py", f"/out/{tag}", "--outfile", f"/out/{tag}/results.jsonl",
        "--model-path", "/models", "--model-config", "/mmdet/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"],
        capture_output=True, text=True)
    print(r.stderr[-1500:])
    if r.returncode != 0: raise RuntimeError(f"geneval evaluate_images.py exited {r.returncode}; refusing to summarise a partial results.jsonl")
    import pandas as pd, numpy as np
    df = pd.read_json(f"/out/{tag}/results.jsonl", orient="records", lines=True)
    cats = {t: float(d["correct"].mean()) for t, d in df.groupby("tag", sort=False)}
    res = dict(tag=tag, n_images=len(df), overall=float(np.mean(list(cats.values()))), **cats)
    json.dump(res, open(f"/out/{tag}/summary.json", "w")); out.commit()
    return res

@app.local_entrypoint()
def main(tag: str, spawn: bool = False):
    print(score.spawn(tag).object_id if spawn else score.remote(tag))  # --spawn survives a dropped client connection (use with modal run --detach)
