"""Rumble-2.2: one multilingual LoRA (Welsh, Swahili, Cohere-distilled languages) merged into Rumble-2-Flash."""
import gc
import json
import random
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from distill import keep
from rumble import load_base, load_route
from settings import (BASE, REV, LANGUAGES, COHERE_LANGS, CHARS, CONTROLS22, DISTILL, SEED)
from training import ROOT, finished_log, read_split, score, supervised_batch, tokens, wave

RUN = ROOT / "run"
CODE2LOCALE = {code: loc for loc, (_, code) in COHERE_LANGS.items()}
CV_LANGS = {"cy_gb": ("cy", "Welsh"), "sw_ke": ("sw", "Swahili")}
CV_CAP, DISTILL_CAP = 6000, 1000  # clips per language


def cv_rows(code, split):
    files = sorted(f for f in (ROOT / "cv" / code / split).glob("**/*.parquet") if not f.name.startswith("._"))
    rows = []
    for f in files:
        rows += pq.read_table(f, columns=["path", "audio", "sentence"]).to_pylist()
    return rows


def training_rows(rng, strict=True):
    rows = []
    for locale, language in LANGUAGES.items():
        rows += [dict(r, language=language) for r in read_split(locale, "train")]
        code = CV_LANGS[locale][0]
        held = {r["sentence"] for split in ("test", "validation") for r in cv_rows(code, split)}
        cv = [r for r in cv_rows(code, "train") + cv_rows(code, "validated_extra") if r["sentence"] not in held]
        cv = list({r["path"]: r for r in cv}.values())  # validated contains train: drop duplicates
        rng.shuffle(cv)
        rows += [dict(audio=r["audio"], raw_transcription=r["sentence"], language=language, path=r["path"])
                 for r in cv[:CV_CAP]]
    for code in DISTILL:
        locale = CODE2LOCALE[code]
        language, chars = COHERE_LANGS[locale][0], locale in CHARS
        path = ROOT / "distill" / f"{code}.parquet"
        if not strict and not path.exists():
            continue
        table = pq.read_table(path).to_pylist()
        kept = [r for r in table if keep(r, chars)]
        rng.shuffle(kept)
        rows += [dict(audio={"bytes": r["audio"]}, raw_transcription=r["text"], language=language, path=r["id"])
                 for r in kept[:DISTILL_CAP]]
    return rows


def validation_rows(rng, n=48):
    out = []
    for locale, language in LANGUAGES.items():
        out.append((locale, language, rng.sample(read_split(locale, "validation"), n)))
    for code in DISTILL:
        locale = CODE2LOCALE[code]
        out.append((locale, COHERE_LANGS[locale][0], rng.sample(read_split(locale, "validation"), n)))
    return out


def validate(model, processor, sets, tag):
    """Mean of per-language error rates, so no language dominates the checkpoint choice."""
    rates = {}
    for locale, language, rows in sets:
        rates[locale] = score(model, processor, rows, language, RUN / f"val-{tag}-{locale}.jsonl",
                              chars=locale in CHARS)["wer_pct"]
    return sum(rates.values()) / len(rates), rates


def train(commit, epochs=1, checks=2, smoke=False, budget_s=40 * 60):
    global RUN
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    if smoke:  # a few steps end to end, written next to the real run
        RUN = ROOT / "smoke"
    RUN.mkdir(parents=True, exist_ok=True)
    rows = training_rows(rng, strict=not smoke)
    if smoke:
        rows = rng.sample(rows, 64)
    counts = {}
    for r in rows:
        counts[r["language"]] = counts.get(r["language"], 0) + 1
    print("training rows", counts, flush=True)
    sets = validation_rows(rng, 4 if smoke else 48)
    model, processor = load_base(str(ROOT / "base"))
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj|gate_proj))"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    steps = epochs * ((len(rows) + 7) // 8)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps))
    check_at = {steps * (i + 1) // checks for i in range(checks)}
    best, history, step = float("inf"), [], 0
    started = None
    for epoch in range(epochs):
        rng.shuffle(rows)
        # Similar lengths per batch: less padding, steadier memory.
        batches = [rows[i:i+8] for i in range(0, len(rows), 8)]
        batches = [sorted(b, key=lambda r: len(r["raw_transcription"])) for b in batches]
        for batch in batches:
            model.train()
            inputs = supervised_batch(model, processor, batch)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step == 5:
                started = time.time()
            if step == 35 and not smoke:
                # Size the run to the time budget (Modal credit): the schedule and checks follow the new length.
                rate = 30 / (time.time() - started)
                steps = min(steps, int(rate * budget_s))
                check_at = {steps * (i + 1) // checks for i in range(checks)}
                print(f"{rate:.2f} steps/s -> {steps} steps", flush=True)
            if step % 100 == 0:
                print("step", step, "/", steps, "loss", round(loss.item(), 4), flush=True)
            if step > steps:
                break
            if step in check_at:
                model.eval()
                mean, rates = validate(model, processor, sets, step)
                history.append(dict(step=step, mean_wer=mean, per_language=rates))
                print("validation", step, mean, rates, flush=True)
                if mean < best:
                    best = mean
                    model.peft_config["default"].base_model_name_or_path = BASE
                    model.peft_config["default"].revision = REV
                    model.save_pretrained(RUN / "adapter")
                commit()
    (RUN / "train.json").write_text(json.dumps(dict(rows=counts, steps=steps, history=history), indent=2))
    del model, optimizer
    merge()
    commit()
    return history


def merge():
    model, processor = load_base(str(ROOT / "base"))
    model = PeftModel.from_pretrained(model, RUN / "adapter").merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(RUN / "merged")
    processor.save_pretrained(RUN / "merged")
    complete_from_base(ROOT / "base", RUN / "merged")


def complete_from_base(base, dest):
    """Training leaves the tokenizer alone: add the base's tokenizer files that transformers 5 no longer
    writes (vocab.json, merges.txt, ...), which llama.cpp and sherpa-onnx tools read."""
    import shutil
    for f in base.iterdir():
        # tokenizer_config.json too: the slim transformers 5 one lacks the added-token table sherpa-onnx reads
        if f.is_file() and f.suffix != ".safetensors" and (f.name == "tokenizer_config.json" or not (dest / f.name).exists()):
            shutil.copy(f, dest / f.name)


def paired_interval(a, b, seed=SEED):
    """95% bootstrap interval of the corpus error-rate change b - a, in points, resampling utterances."""
    assert [x["path"] for x in a] == [x["path"] for x in b], "logs must cover the same utterances"
    ea, eb = np.array([x["errors"] for x in a]), np.array([x["errors"] for x in b])
    w = np.array([x["words"] for x in a])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), (2000, len(w)))
    deltas = 100 * (eb[idx].sum(1) - ea[idx].sum(1)) / w[idx].sum(1)
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def read_log(path):
    return [json.loads(line) for line in path.open()]


def evaluate(commit, limit=300, only=None, tag="rumble-2.2"):
    """FLEURS test: original vs Rumble-2.2 everywhere, plus Rumble-2.1's routes for Welsh and Swahili.
    Audio is read one set at a time and a model is loaded only if one of its logs is unfinished,
    so a rerun resumes cheaply and the run fits in 16 GB."""
    out = RUN / "eval"
    out.mkdir(parents=True, exist_ok=True)
    sets = {loc: (name, False) for loc, name in LANGUAGES.items()}
    sets |= {loc: (name, loc in CHARS) for loc, (name, _) in COHERE_LANGS.items()}
    sets |= {loc: (name, False) for loc, name in CONTROLS22.items()}
    sets |= {f"cv-{code}": (name, False) for code, name in CV_LANGS.values()}

    def rows_for(key):
        if key.startswith("cv-"):
            rows = random.Random(SEED).sample(cv_rows(key[3:], "test"), 500)
            return [dict(audio=r["audio"], raw_transcription=r["sentence"], path=r["path"],
                         num_samples=len(r["audio"]["bytes"])) for r in rows]
        rows = read_split(key, "test")
        # Welsh and Swahili use the full test split, like Rumble-2.1; the rest a fixed sample.
        return rows if key in LANGUAGES else random.Random(SEED).sample(rows, min(limit, len(rows)))

    routes = set(LANGUAGES) | {f"cv-{code}" for code, _ in CV_LANGS.values()}
    report = {}
    for model_tag, path in (("base", ROOT / "base"), (tag, RUN / "merged")):
        model = processor = None
        for key, (name, chars) in sets.items():
            if only and key not in only:
                continue
            rows = rows_for(key)
            jobs = [(model_tag, False)] + ([("rumble-2.1", True)] if model_tag == "base" and key in routes else [])
            for label, routed in jobs:
                log = out / f"{label}-{key}.jsonl"
                if model is None and finished_log(log, rows) is None:
                    model, processor = load_base(str(path))
                use = model
                if routed and model is not None:
                    use = load_route(model, ROOT / "rumble21" / "results", name)
                report.setdefault(key, {})[label] = score(use, processor, rows, name, log, chars=chars)
                if routed and model is not None:
                    model = use.unload()
            del rows
            gc.collect()
        model = processor = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        commit()
    if only:  # partial run: logs only, metrics come from a full (reusing) run
        return report
    for loc, r in report.items():
        ref = "rumble-2.1" if "rumble-2.1" in r else "base"
        r["reference"] = ref
        r["delta_95pct_points"] = paired_interval(read_log(out / f"{ref}-{loc}.jsonl"),
                                                  read_log(out / f"{tag}-{loc}.jsonl"))
    report["gate"] = gate(report)
    (RUN / "metrics.json").write_text(json.dumps(report, indent=2))
    commit()
    return report


def gate(report):
    """Pass: Welsh, Swahili and every distilled language improve on FLEURS test;
    no other language is worse with the whole 95% interval above zero."""
    trained = set(LANGUAGES) | {CODE2LOCALE[c] for c in DISTILL}
    failures = []
    for loc, r in report.items():
        if loc.startswith("cv-") or not isinstance(r, dict) or "rumble-2.2" not in r:
            continue
        ref = r[r["reference"]]
        if loc in trained and r["rumble-2.2"]["errors"] >= ref["errors"]:
            failures.append(f"{loc}: not better than {r['reference']}")
        if loc not in trained and r["delta_95pct_points"][0] > 0:
            failures.append(f"{loc}: worse than base (95% interval above 0)")
    return dict(passed=not failures, failures=failures)
