#!/bin/bash
# Rumble-2.3 release folders from data/run23/merged, all on this Mac.
#   GGUF: llama.cpp convert_hf_to_gguf (via gguf_convert.py patches) at commit 1579b0254 + brew llama-quantize
#   ONNX: sherpa-onnx scripts/qwen3-asr/export_onnx.py @a6c85a2 (FP32 + INT8)
#   OpenVINO: ov.convert_model on the ONNX graphs (FP16) + NNCF INT8_ASYM weights
# PY = a venv with torch 2.9.1, transformers 5.25.0, onnx, onnxruntime, openvino, nncf, gguf (work/llama.cpp/gguf-py)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/.venvs/rumble-export/bin/python}
SRC=data/run23/merged
OUT=${OUT:-work/release23}
N=Rumble-2.3
G=$OUT/$N-GGUF O=$OUT/$N-ONNX V=$OUT/$N-OpenVINO
mkdir -p "$G" "$O" "$V/int8"

export LLAMA_CPP=$PWD/work/llama.cpp
[ -f "$G/$N-BF16.gguf" ] || $PY -m gguf_convert "$SRC" --outtype bf16 --outfile "$G/$N-BF16.gguf"
for t in f16 q8_0; do
  T=$(echo $t | tr a-z A-Z)
  [ -f "$G/mmproj-$N-$T.gguf" ] || $PY -m gguf_convert "$SRC" --mmproj --outtype $t --outfile "$G/mmproj-$N-$T.gguf"
done
for q in Q8_0 Q5_K_M; do
  [ -f "$G/$N-$q.gguf" ] || llama-quantize "$G/$N-BF16.gguf" "$G/$N-$q.gguf" $q
done

[ -f "$O/decoder.int8.onnx" ] || $PY work/sherpa-qwen3/export_onnx.py --model-dir "$SRC" --out-dir "$O" --max-total-len 512 --verify

$PY - "$O" "$V" "$SRC" <<'PYEOF'
import shutil, sys
from pathlib import Path
import nncf, openvino as ov
onnx, out, src = map(Path, sys.argv[1:])
for name in ("conv_frontend", "encoder", "decoder"):
    if (out / "int8" / f"{name}.xml").exists():
        continue
    model = ov.convert_model(str(onnx / f"{name}.onnx"))
    ov.save_model(model, str(out / f"{name}.xml"), compress_to_fp16=True)
    small = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM) if name != "conv_frontend" else model
    ov.save_model(small, str(out / "int8" / f"{name}.xml"), compress_to_fp16=True)
for f in src.iterdir():  # processor + tokenizer files next to the graphs, as ov_transcribe.py expects
    if f.is_file() and f.suffix != ".safetensors" and not f.name.startswith("._"):
        for d in (out, out / "int8"):
            shutil.copy(f, d / f.name)
shutil.copy("ov_transcribe.py", out / "ov_transcribe.py")
print("openvino done")
PYEOF
find "$OUT" -name '._*' -delete
ls -l "$G" "$O" "$V" "$V/int8"
