"""Gap check: Rumble-2-Flash vs Cohere Transcribe 2.0 and Nano on FLEURS, per language."""
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from rumble import load_base, decode, device_and_dtype
from settings import COHERE, COHERE_LANGS, CHARS
from training import ROOT, read_split, score

LANGS = COHERE_LANGS


def load_cohere(name):
    repo, rev = COHERE[name]
    device, dtype = device_and_dtype()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, revision=rev, dtype=dtype).to(device).eval()
    return model, AutoProcessor.from_pretrained(repo, revision=rev)


@torch.inference_mode()
def cohere_decode(model, processor, waves, language, mode="verbatim"):
    inputs = processor.apply_transcription_request(waves, language=language, transcript_mode=mode)
    inputs = inputs.to(model.device, dtype=model.dtype)
    out = model.generate(**inputs, max_new_tokens=448)
    return processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])


def main(name, split="validation", n=60, base="/Volumes/SDrive/Rumble-2.1/base"):
    n = int(n)
    out = Path("work/gap") / split
    out.mkdir(parents=True, exist_ok=True)
    if name == "rumble":
        model, processor = load_base(base)
    else:
        model, processor = load_cohere(name)
    summary = {}
    for locale, (language, code) in LANGS.items():
        rows = read_split(locale, split)
        rows = random.Random(2202).sample(rows, min(n, len(rows)))
        if name == "rumble":
            r = score(model, processor, rows, language, out / f"{name}-{locale}.jsonl", chars=locale in CHARS)
        else:
            r = score(model, processor, rows, code, out / f"{name}-{locale}.jsonl", cohere_decode, chars=locale in CHARS)
        summary[locale] = r
        (out / f"{name}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
