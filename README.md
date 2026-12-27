<div align="center">

# Rumble

Welsh and Swahili speech recognition on top of Rumble-2-Flash, one version at a time.

[Versions](#versions) · [Results](#results) · [Install](#install) · [Use it](#use-it) · [Reproduce](#reproduce)

[![CI](https://github.com/Gitguy268/rumble/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/rumble/actions/workflows/ci.yml)
[![Code licence](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Weights licence](https://img.shields.io/badge/weights-Apache%202.0-blue)](https://huggingface.co/Lucasgitguy-co/Rumble-2.3)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Rumble-2.3)

</div>

This is the code behind my Rumble models. Each one starts from [Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash), a 0.6B Qwen3-ASR model, and tries to make it better at Welsh and Swahili without making it worse at everything else. The weights are on Hugging Face. I publish every version with its gate result, pass or fail.

## Versions

| Version | What it is | Gate | Weights |
|---|---|---|---|
| 2.3 | One LoRA merged at half strength, trained on FLEURS and Common Voice plus replay of the base model's own transcripts in 20 languages. Trained on a 16 GB MacBook. | Failed | [Rumble-2.3](https://huggingface.co/Lucasgitguy-co/Rumble-2.3), [GGUF](https://huggingface.co/Lucasgitguy-co/Rumble-2.3-GGUF), [ONNX](https://huggingface.co/Lucasgitguy-co/Rumble-2.3-ONNX), [OpenVINO](https://huggingface.co/Lucasgitguy-co/Rumble-2.3-OpenVINO) |
| 2.2 | One merged LoRA for Welsh, Swahili and 13 languages distilled from Cohere Transcribe 2.0. | Failed | [Rumble-2.2](https://huggingface.co/Lucasgitguy-co/Rumble-2.2) and its GGUF, ONNX and OpenVINO repos |
| 2.1 | The original model plus two separate LoRA adapters, picked by language. | Passed | [Rumble-2.1](https://huggingface.co/Lucasgitguy-co/Rumble-2.1), code at [rumble-2.1](https://github.com/Gitguy268/rumble-2.1) |

The `main` branch is 2.3. The 2.2 and 2.1 work is in the history.

## Results

Word error rate in percent on the FLEURS and Common Voice 17 test sets, lower is better. All four models were scored on the same clips with the same code.

| Test set | Rumble-2-Flash | 2.1 | 2.2 | 2.3 |
|---|---:|---:|---:|---:|
| Welsh, FLEURS (1,021 clips) | 44.09 | 38.23 | 36.39 | 33.39 |
| Welsh, Common Voice (500) | 47.30 | 56.03 | 38.34 | 34.05 |
| Swahili, FLEURS (487) | 65.84 | 26.63 | 28.39 | 30.80 |
| Swahili, Common Voice (500) | 77.72 | 47.46 | 42.56 | 44.76 |

For Welsh, use 2.3. For Swahili, 2.1 is best on read speech and 2.2 on Common Voice. For any other language, use Rumble-2-Flash itself.

For Welsh and Swahili there is now a better model: [cohere-transcribe-2x2-nano](https://huggingface.co/Lucasgitguy-co/cohere-transcribe-2x2-nano) scores 28.2 and 16.9 on the same FLEURS clips, and 28.5 and 23.8 on Common Voice.

2.3 failed its gate on two counts. Swahili on FLEURS is behind 2.1. Greek, Italian, Russian and Hindi are 0.3 to 0.8 points worse than the base model, with the whole 95% interval above zero. That is less drift than 2.2 had: Hindi went from +1.8 to +0.8 points, and Turkish, Swedish and Indonesian are back within noise. The [Rumble-2.3 card](https://huggingface.co/Lucasgitguy-co/Rumble-2.3) has all 22 FLEURS languages with intervals.

<details>
<summary>What 2.3 changed, and why</summary>

I took these from 2.2's own numbers.

1. I dropped the Cohere distillation. All 13 distilled languages came out equal to or worse than the base in 2.2.
2. I added replay against drift: 100 FLEURS validation clips in each of 20 languages, transcribed by the base model, make up 12% of the training rows. Their target is what the base model already says.
3. Checkpoints are chosen on Welsh and Swahili validation only. Six languages that drifted in 2.2 serve as a guard, and their total errors may not grow more than 3% over the base.
4. I used more Common Voice: 15,000 clips each for Welsh and Swahili.
5. Replay alone did not hold the guard. Every full-strength checkpoint was 26 to 28% over it. So each check was also scored with the LoRA scaled to 0.75 and 0.5. The release is the last checkpoint at 0.5, the strongest setting that stayed inside the guard. At full strength it reached 19 WER on Swahili validation, but the other languages moved too far.

</details>

## Install

You need Python 3.11. The model itself is on Hugging Face; this repo is only needed to run my scripts or retrain.

```sh
git clone https://github.com/Gitguy268/rumble.git
cd rumble
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Use it

Rumble-2.3 is a plain Transformers model, so you don't need this repo to use it:

```python
import librosa, torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

repo = "Lucasgitguy-co/Rumble-2.3"
processor = AutoProcessor.from_pretrained(repo)
model = AutoModelForMultimodalLM.from_pretrained(repo, dtype=torch.bfloat16).eval()

audio, _ = librosa.load("recording.wav", sr=16000, mono=True)
prompt = processor.apply_chat_template([{"role": "user", "content": [{"type": "audio"}]}],
                                       language="Welsh", tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], audio=[audio], return_tensors="pt", sampling_rate=16000).to(model.device, dtype=model.dtype)
ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
print(processor.decode(ids[:, inputs.input_ids.shape[1]:], return_format="transcription_only")[0])
```

For llama.cpp, sherpa-onnx and OpenVINO, each format repo linked above has a run section. `rumble.py` here is the 2.1 transcriber with its per-language adapters.

## Reproduce

I trained 2.3 on a MacBook with an Apple M4 and 16 GB, using torch 2.15, transformers 5.28.0.dev0 and peft 0.22. Everything goes to `data/`, so set `RUMBLE_ROOT` to put it somewhere else. Plan for about 30 GB free.

```sh
export RUMBLE_ROOT=$PWD/data
python prepare23.py        # base model, 2.1 adapters, FLEURS and Common Voice
python local23.py replay   # base-model transcripts for the 20 replay languages
python local23.py build    # the training mix, data/train23.parquet
./train23.sh               # trains, restarting the process after every checkpoint
python local23.py merge    # best checkpoint and scale, merged in BF16
./eval23.sh                # FLEURS and Common Voice test, metrics.json and the gate
./export23.sh              # GGUF, ONNX, OpenVINO
```

`export23.sh` needs a second venv with torch 2.9.1, transformers 5.25.0, onnx, onnxruntime, openvino and nncf, plus a llama.cpp checkout at commit 1579b0254 in `work/llama.cpp`. `check_formats.py` scores each exported file.

2.2 was trained on Modal with `cloud22.py`, and 2.1 with `cloud.py`.

<details>
<summary>Tested / Not tested</summary>

| Tested | How |
|---|---|
| Training, resume and merge on MPS | The full 2.3 run, restarted after every checkpoint |
| Every FLEURS and Common Voice number above | `eval23.sh`; the per-clip logs are in `eval/` on the Hugging Face repo |
| GGUF, ONNX and OpenVINO files | `check_formats.py`, 20 clips × 6 languages; the scores are on each card |
| Unit tests | `pytest tests` (checkpoint choice, gate, batch order on resume) |

| Not tested | Why |
|---|---|
| `prepare23.py` on an empty folder | My data was already on disk from 2.2, so only the 2.3 downloads ran |
| Training on CUDA or CPU | I only ran 2.3 on Apple MPS |
| The GGUF Q8_0 mmproj file | Only the F16 mmproj was scored for 2.3 |
| OpenVINO on GPU or NPU | Only the CPU device was run |
| Long recordings | Everything was scored on FLEURS and Common Voice utterances |

</details>

## Licences

The code is MIT, see [LICENSE](LICENSE). The weights are Apache 2.0, like Rumble-2-Flash. Training and evaluation use [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) and [Common Voice 17](https://commonvoice.mozilla.org) (CC0, through the `fixie-ai/common_voice_17_0` mirror). 2.2 also used [YODAS2.1](https://huggingface.co/datasets/espnet/yodas2.1) (CC BY 4.0), with Cohere Transcribe 2.0 (Apache 2.0) as teacher.

Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).
