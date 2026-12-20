"""DPG-Bench scoring (ELLA's official script, mPLUG VQA via modelscope), 1 image/prompt. Usage: modal run dpg_score.py --tag ref_dpg_r1024"""
import modal, json, subprocess, os, re
app = modal.App("bonsai-eval-dpg")
img = (modal.Image.debian_slim(python_version="3.10")
       .apt_install("git", "libgl1", "libglib2.0-0")
       .pip_install("torch==2.1.2", "torchvision==0.16.2", "numpy<2", "pandas", "pillow", "tqdm", "accelerate==0.25.0",
                    "modelscope==1.20.1", "transformers==4.36.2", "tokenizers", "sentencepiece", "timm", "ftfy", "rapidfuzz", "addict",
                    "datasets==2.16.1", "simplejson", "sortedcontainers", "opencv-python-headless", "decord", "einops", "oss2", "tiktoken",
                    "rouge_score<=0.0.4", "librosa==0.10.1", "soundfile", "unicodedata2", "zhconv", "cloudpickle", "transformers_stream_generator", "taming-transformers-rom1504", "safetensors", "scipy", "regex", "pyyaml", "requests")
       .run_commands("pip install 'pip<24.1' 'setuptools<66' wheel cython", "pip install 'omegaconf==2.0.6' 'hydra-core==1.0.7' && git clone --depth 1 --branch v0.12.2 https://github.com/facebookresearch/fairseq /fairseq && cd /fairseq && pip install --no-build-isolation .", "pip install 'setuptools<70' && python -c 'import pkg_resources, fairseq; print(\"deps ok\")'")
       .run_commands("git clone --depth 1 https://github.com/TencentQQGYLab/ELLA /ella",
                     "sed -i 's#damo/mplug_visual-question-answering_coco_large_en#/cache/mplug_vqa#' /ella/dpg_bench/compute_dpg_bench.py",
                     "grep -n mplug_vqa /ella/dpg_bench/compute_dpg_bench.py")
       .env({"MODELSCOPE_CACHE": "/cache/modelscope"}))
out = modal.Volume.from_name("bonsai-out"); cache = modal.Volume.from_name("bonsai-cache", create_if_missing=True)

@app.function(image=img, gpu="T4", volumes={"/out": out, "/cache": cache}, timeout=4 * 3600)
def score(tag: str):
    out.reload(); os.makedirs("/out/dpg_results", exist_ok=True)
    res = f"/out/dpg_results/{tag}.txt"
    r = subprocess.run(["python", "/ella/dpg_bench/compute_dpg_bench.py", "--image-root-path", f"/out/{tag}", "--resolution", "1024", "--pic-num", "1",
                        "--csv", "/ella/dpg_bench/dpg_bench.csv", "--res-path", res, "--vqa-model", "mplug"], capture_output=True, text=True, cwd="/ella")
    print(r.stdout[-1800:]); print(r.stderr[-1500:])
    if r.returncode != 0: raise RuntimeError(f"compute_dpg_bench.py exited {r.returncode}")
    per = {}
    for l in open(res):
        if l.startswith(f"/out/{tag}/") and l.count(",") >= 2:
            p = l.strip().split(", "); per[os.path.basename(p[0]).split(".")[0]] = float(p[-1])
    m = re.search(r"DPG-Bench score: ([0-9.]+)", open(res).read())
    summ = dict(tag=tag, n=len(per), dpg=float(m.group(1)) if m else None, mean_per_item=100 * sum(per.values()) / max(len(per), 1))
    json.dump(dict(summary=summ, per_item=per), open(f"/out/dpg_results/{tag}_summary.json", "w")); out.commit()
    return summ

@app.local_entrypoint()
def main(tag: str): print(score.remote(tag))
