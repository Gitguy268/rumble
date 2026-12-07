"""Teacher labels: YODAS2 speech transcribed by Cohere Transcribe 2.0, kept only where Nano agrees."""
import io
import json
import tarfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein

from training import tokens

YODAS = "espnet/yodas2.1"
MAX_CHUNK = 20.0   # seconds; Rumble and both teachers handle this without splitting
MIN_CHUNK = 3.0
MAX_GAP = 1.0      # subtitle lines further apart than this start a new chunk
AGREE = 0.10       # keep a clip when 2.0 and Nano differ on at most 10% of tokens
SUBTITLE = 0.50    # and the uploader's caption is close: drops translated captions and other-language speech


def chunks(text):
    """Merge consecutive subtitle lines of one video into 3-20 s spans. Ids end in -start-end (centiseconds)."""
    spans, cur = [], None
    for utt, line in sorted(text.items()):
        start, end = (int(x) / 100 for x in utt.rsplit("-", 2)[1:])
        if cur and start - cur[1] <= MAX_GAP and end - cur[0] <= MAX_CHUNK:
            cur = (cur[0], end, cur[2] + " " + line)
        else:
            if cur:
                spans.append(cur)
            cur = (start, end, line)
    if cur:
        spans.append(cur)
    return [s for s in spans if MIN_CHUNK <= s[1] - s[0] <= MAX_CHUNK]


def yodas_clips(tar_path, text_path, limit, seed=2202):
    """Yield (clip_id, 16 kHz wave, subtitle text) from one downloaded YODAS2 shard."""
    texts = {v["audio_id"]: v["text"] for v in json.loads(Path(text_path).read_text())}
    rng = np.random.default_rng(seed)
    count = 0
    with tarfile.open(tar_path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            video = Path(member.name).stem
            if video not in texts:
                continue
            audio, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            audio = librosa.resample(audio.mean(1), orig_sr=rate, target_sr=16000)
            spans = chunks(texts[video])
            # Up to 40 clips per video keeps speakers and topics varied.
            for i in rng.permutation(len(spans))[:40]:
                start, end, line = spans[i]
                yield f"{video}-{int(start*100):08d}", audio[int(start*16000):int(end*16000)], line
                count += 1
                if count >= limit:
                    return


def agreement(a, b, chars):
    ref = tokens(a, chars)
    return Levenshtein.distance(ref, tokens(b, chars)) / max(len(ref), 1)


def to_flac(wave):
    buf = io.BytesIO()
    sf.write(buf, wave, 16000, format="FLAC")
    return buf.getvalue()


@torch.inference_mode()
def label(clips, code, chars, teacher, nano, batch=16):
    """Transcribe with both teachers in clean mode (no fillers, like Rumble's default prompt)."""
    from gap import cohere_decode
    rows = []
    clips = sorted(clips, key=lambda c: len(c[1]))
    for i in range(0, len(clips), batch):
        part = clips[i:i+batch]
        waves = [c[1] for c in part]
        big = cohere_decode(*teacher, waves, code, "clean")
        small = cohere_decode(*nano, waves, code, "clean")
        for (cid, wave, line), a, b in zip(part, big, small, strict=True):
            rows.append(dict(id=cid, audio=to_flac(wave), seconds=len(wave)/16000, text=a.strip(),
                             nano=b.strip(), subtitle=line, disagreement=agreement(a, b, chars)))
    return rows


def keep(row, chars):
    return bool(row["text"] and row["disagreement"] <= AGREE
                and len(tokens(row["text"], chars)) >= (8 if chars else 3)
                and agreement(row["subtitle"], row["text"], chars) <= SUBTITLE)
