"""Rumble-2.2 on Modal: prepare data, teacher labels, train + merge, evaluate, export.

modal run cloud22.py::prepare
modal run cloud22.py::pseudo --langs fr,nl        (languages picked by the gap check, see PROGRESS.md)
modal run cloud22.py::run                         (train, merge, evaluate)
modal run cloud22.py::export                      (GGUF + ONNX from the merged model)
modal volume get rumble-2-2-artifacts run/ .
"""
import modal

from settings import (BASE, REV, DATA, DATA_REV, LANGUAGES, COHERE_LANGS, CONTROLS22, YODAS, YODAS_REV,
                      CV, CV_REV, RUMBLE21, RUMBLE21_REV)

app = modal.App("rumble-2-2")
disk = modal.Volume.from_name("rumble-2-2-artifacts", create_if_missing=True)
SOURCES = ("settings", "rumble", "training", "gap", "distill", "mix")
# Cohere Transcribe 2 needs transformers from main (which also has qwen3_asr); this is the commit tested locally.
TRANSFORMERS = "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0"
stack = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1", "ffmpeg", "git")
         .pip_install("torch==2.9.1", "torchaudio==2.9.1", "peft==0.22.0", "soundfile", "scipy", "librosa", "pyarrow", "rapidfuzz",
                      "accelerate", "huggingface_hub[hf_xet]", TRANSFORMERS)
         .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "RUMBLE_ROOT": "/cache"}))
image = stack.add_local_python_source(*SOURCES)
GPU = ["L40S", "A100-40GB", "L4"]


@app.function(image=image, volumes={"/cache": disk}, timeout=3600, cpu=2)
def prepare():
    import shutil
    from pathlib import Path
    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download(BASE, revision=REV, local_dir="/cache/base", ignore_patterns=["ctc/*", "*.py"])
    snapshot_download(RUMBLE21, revision=RUMBLE21_REV, local_dir="/cache/rumble21",
                      allow_patterns=["results/*/adapter/*", "results/*/metrics.json"])
    for locale in [*LANGUAGES, *COHERE_LANGS, *CONTROLS22]:
        splits = ["train", "validation", "test"] if locale in LANGUAGES else ["validation", "test"]
        for split in splits:
            hf_hub_download(DATA, repo_type="dataset", revision=DATA_REV,
                            filename=f"{locale}/{split}/0000.parquet", local_dir="/cache/fleurs")
    # Common Voice 17 (CC0): Welsh and Swahili train/validation/test, plus one shard of Welsh "validated".
    snapshot_download(CV, repo_type="dataset", revision=CV_REV, local_dir="/cache/cv-raw",
                      allow_patterns=[f"{c}/{s}/*/*.parquet" for c in ("cy", "sw") for s in ("train", "validation", "test")]
                      + ["cy/validated/chunk-range-000000000-000009037/*.parquet"])
    for code, split, dest in [(c, s, s) for c in ("cy", "sw") for s in ("train", "validation", "test")] + [("cy", "validated", "validated_extra")]:
        target = Path(f"/cache/cv/{code}/{dest}")
        target.mkdir(parents=True, exist_ok=True)
        for f in Path(f"/cache/cv-raw/{code}/{split}").glob("*/*.parquet"):
            shutil.copy(f, target / f.name)
    shutil.rmtree("/cache/cv-raw")
    disk.commit()
    print("prepared")


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=32768, volumes={"/cache": disk},
              timeout=7200, max_containers=4)
def label(code: str, shards: int = 2, limit: int = 2500):
    """YODAS2 manual-caption speech -> Cohere 2.0 labels + Nano agreement -> /cache/distill/<code>.parquet."""
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from distill import yodas_clips, label as run_labels, keep
    from gap import load_cohere
    from settings import CHARS
    locale = {c: l for l, (_, c) in COHERE_LANGS.items()}[code]
    chars = locale in CHARS
    clips = []
    for shard in range(shards):
        tar = hf_hub_download(YODAS, repo_type="dataset", revision=YODAS_REV,
                              filename=f"data/{code}000/audio/{shard:08d}.tar.gz", local_dir="/tmp/yodas")
        text = hf_hub_download(YODAS, repo_type="dataset", revision=YODAS_REV,
                               filename=f"data/{code}000/text/{shard:08d}.json", local_dir="/tmp/yodas")
        clips += list(yodas_clips(tar, text, limit - len(clips), seed=2202 + shard))
        print(code, "clips", len(clips), flush=True)
        if len(clips) >= limit:
            break
    rows = run_labels(clips, code, chars, load_cohere("cohere"), load_cohere("nano"))
    kept = [r for r in rows if keep(r, chars)]
    print(code, "labelled", len(rows), "kept", len(kept), "hours kept",
          round(sum(r["seconds"] for r in kept) / 3600, 2), flush=True)
    Path("/cache/distill").mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), f"/cache/distill/{code}.parquet")
    disk.commit()
    return dict(code=code, labelled=len(rows), kept=len(kept))


@app.local_entrypoint()
def pseudo(langs: str, shards: int = 2, limit: int = 2500):
    for r in label.map(langs.split(","), kwargs=dict(shards=shards, limit=limit)):
        print(r)


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, volumes={"/cache": disk}, timeout=80 * 60)
def train(smoke: bool = False):
    from mix import train as run
    return run(disk.commit, smoke=smoke)


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=32768, volumes={"/cache": disk}, timeout=75 * 60)
def evaluate():
    from mix import evaluate as run
    return run(disk.commit)


@app.local_entrypoint()
def smoke():
    print(train.remote(smoke=True))


@app.local_entrypoint()
def run():
    import json
    print(json.dumps(train.remote(), indent=2))
    print(json.dumps(evaluate.remote()["gate"], indent=2))


# The converters are third-party code, so they run in a container rather than on the laptop.
LLAMA_CPP = "1579b0254"   # same commit as the local llama.cpp binaries that check the GGUF files
SHERPA = "a6c85a24d201c8665ec1129d17396fbbb1040548"
export_image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
                .pip_install("torch==2.9.1", "numpy", "safetensors", "sentencepiece", "onnx", "onnxruntime",
                             "huggingface_hub", "transformers==5.25.0", "protobuf", "pyyaml", "tqdm", "requests")
                .run_commands(f"git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp && cd /opt/llama.cpp && git checkout {LLAMA_CPP}",
                              "git clone --filter=blob:none --no-checkout https://github.com/k2-fsa/sherpa-onnx /opt/sherpa",
                              f"cd /opt/sherpa && git sparse-checkout set scripts/qwen3-asr && git checkout {SHERPA}")
                .pip_install("/opt/llama.cpp/gguf-py")
                .add_local_file("gguf_template.jinja", "/root/gguf_template.jinja")
                .add_local_python_source("settings", "gguf_convert"))


@app.function(image=export_image, volumes={"/cache": disk}, timeout=3600, cpu=8, memory=32768)
def export_formats(source: str = "/cache/run/merged", name: str = "Rumble-2.2"):
    import shutil
    import subprocess
    from pathlib import Path
    for f in Path("/cache/base").iterdir():  # same as mix.complete_from_base (this image has no project deps)
        if f.is_file() and f.suffix != ".safetensors" and (f.name == "tokenizer_config.json" or not (Path(source) / f.name).exists()):
            shutil.copy(f, Path(source) / f.name)
    out = Path("/cache/export") / name
    gguf, onnx = out / "gguf", out / "onnx"
    gguf.mkdir(parents=True, exist_ok=True)
    convert = ["python", "-m", "gguf_convert", source]
    subprocess.run(convert + ["--outtype", "bf16", "--outfile", str(gguf / f"{name}-BF16.gguf")], check=True)
    for t in ("f16", "q8_0"):
        subprocess.run(convert + ["--mmproj", "--outtype", t, "--outfile", str(gguf / f"mmproj-{name}-{t.upper()}.gguf")],
                       check=True)
    subprocess.run(["python", "/opt/sherpa/scripts/qwen3-asr/export_onnx.py", "--model-dir", source,
                    "--out-dir", str(onnx), "--max-total-len", "512", "--verify"], check=True)
    disk.commit()
    return sorted(str(p) for p in out.rglob("*") if p.is_file())


@app.local_entrypoint()
def export(source: str = "/cache/run/merged", name: str = "Rumble-2.2"):
    for f in export_formats.remote(source, name):
        print(f)
