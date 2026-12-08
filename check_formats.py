"""Score every shipped format of Rumble-2.2 on the same FLEURS test clips (runs on a laptop).

python check_formats.py --model work/release/Rumble-2.2 --gguf work/release/Rumble-2.2-GGUF \
    --onnx work/release/Rumble-2.2-ONNX --openvino work/release/Rumble-2.2-OpenVINO --n 40
Needs llama-server (llama.cpp) on PATH for the GGUF rows. Writes work/formats.json.
"""
import argparse
import base64
import io
import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path

import soundfile as sf
from rapidfuzz.distance import Levenshtein

from settings import CHARS, SEED
from training import read_split, tokens, wave

CHECK = {"cy_gb": "Welsh", "sw_ke": "Swahili", "nl_nl": "Dutch", "de_de": "German", "ja_jp": "Japanese",
         "en_us": "English"}


def corpus(pairs, chars):
    errors = words = 0
    for ref, hyp in pairs:
        r = tokens(ref, chars)
        errors += Levenshtein.distance(r, tokens(hyp, chars))
        words += len(r)
    return round(100 * errors / words, 2)


def transformers_engine(path):
    from rumble import load_base, decode
    model, processor = load_base(path)
    return lambda w, lang: decode(model, processor, [w], lang)[0]


def gguf_engine(folder, model, mmproj, port=8931):
    server = subprocess.Popen(["llama-server", "-m", str(folder / model), "--mmproj", str(folder / mmproj),
                               "--port", str(port), "--temp", "0", "-c", "4096"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
            break
        except OSError:
            time.sleep(1)

    def run(w, lang):
        buf = io.BytesIO()
        sf.write(buf, w, 16000, format="WAV")
        body = {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}}]}],
            "temperature": 0, "max_tokens": 400, "chat_template_kwargs": {"language": lang}}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"] or ""
    return run, server


def sherpa_engine(folder, int8):
    import sherpa_onnx
    suffix = ".int8.onnx" if int8 else ".onnx"
    rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(folder / "conv_frontend.onnx"), encoder=str(folder / f"encoder{suffix}"),
        decoder=str(folder / f"decoder{suffix}"), tokenizer=str(folder / "tokenizer"), num_threads=4,
        max_new_tokens=400)

    def run(w, lang):
        s = rec.create_stream()
        s.set_option("language", lang)
        s.accept_waveform(16000, w)
        rec.decode_stream(s)
        return s.result.text
    return run


def openvino_engine(folder):
    from transformers import AutoProcessor
    from ov_transcribe import Graphs, transcribe
    graphs, processor = Graphs(folder, "openvino"), AutoProcessor.from_pretrained(folder)
    return lambda w, lang: transcribe(graphs, processor, w, lang, max_new_tokens=400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--gguf")
    ap.add_argument("--onnx")
    ap.add_argument("--openvino")
    ap.add_argument("--name", default="Rumble-2.2")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    clips = {loc: random.Random(SEED).sample(read_split(loc, "test"), args.n) for loc in CHECK}
    # name -> factory returning (transcribe function, cleanup); built one at a time to keep memory low
    engines = {}
    if args.model:
        engines["Transformers (safetensors, MPS fp16)"] = lambda: (transformers_engine(args.model), None)
    if args.gguf:
        g = Path(args.gguf)
        for quant, mm in (("BF16", "F16"), ("Q8_0", "F16"), ("Q5_K_M", "F16"), ("Q4_K_M", "F16"), ("Q4_K_M", "Q8_0")):
            if (g / f"{args.name}-{quant}.gguf").exists():
                engines[f"GGUF {quant} + mmproj {mm} (llama.cpp)"] = (
                    lambda q=quant, m=mm: gguf_engine(g, f"{args.name}-{q}.gguf", f"mmproj-{args.name}-{m}.gguf"))
    if args.onnx:
        engines["ONNX FP32 (sherpa-onnx)"] = lambda: (sherpa_engine(Path(args.onnx), False), None)
        engines["ONNX INT8 (sherpa-onnx)"] = lambda: (sherpa_engine(Path(args.onnx), True), None)
    if args.openvino:
        engines["OpenVINO FP16 (ov_transcribe.py)"] = lambda: (openvino_engine(Path(args.openvino)), None)
        if (Path(args.openvino) / "int8").exists():
            engines["OpenVINO INT8 weights (ov_transcribe.py)"] = lambda: (openvino_engine(Path(args.openvino) / "int8"), None)
    out = Path("work/formats.json")
    report = json.loads(out.read_text()) if out.exists() else {}
    for name, make in engines.items():
        run, server = make()
        try:
            report[name] = {}
            for loc, rows in clips.items():
                pairs = [(r["raw_transcription"], run(wave(r), CHECK[loc])) for r in rows]
                report[name][loc] = corpus(pairs, loc in CHARS)
        finally:
            if server:
                server.terminate()
                server.wait()
        print(name, report[name], flush=True)
        out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
