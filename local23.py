"""Rumble-2.3 on one Mac (MPS): Welsh + Swahili LoRA with self-replay of 20 other languages, merged into the base.

  python local23.py replay ar_eg de_de ...   base transcripts of FLEURS validation clips (one process per group)
  python local23.py build                    data/train23.parquet, shuffled, small row groups
  python local23.py train [--bench]          resumable; --bench times 40 steps and exits
  python local23.py merge
  python local23.py evaluate [sets...]       sets as in mix.evaluate; no sets = full reusing run + metrics + gate
"""
import io
import json
import random
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict

import mix
from rumble import decode, load_base
from settings import BASE, REV, LANGUAGES, COHERE_LANGS, CONTROLS22, CHARS, SEED
from training import ROOT, read_split, score, supervised_batch, wave

RUN = ROOT / "run23"
TRAIN = ROOT / "train23.parquet"
REPLAY_LANGS = {loc: name for loc, (name, _) in COHERE_LANGS.items()} | CONTROLS22  # 20 locales
GUARD = ["hi_in", "tr_tr", "sv_se", "id_id", "ar_eg", "el_gr"]  # 2.2 drifted here
SELECT_N, GUARD_N, REPLAY_N = 72, 24, 100
CV_CAP, FLEURS_REPEAT, REPLAY_REPEAT = 15000, 2, 3
BATCH, MICRO, LR, SAVE_EVERY, CHECKS = 8, 4, 2e-4, 250, 4
SCALES, RESTART = (1.0, 0.75, 0.5), 75
LOSS_SCALE = 1024.0  # fp16 base on MPS: static scale keeps small activation grads from underflowing


def held_out_validation(locale):
    """FLEURS validation split into a fixed selection/guard sample and the rest (replay source)."""
    rows = read_split(locale, "validation")
    rng = random.Random(f"{SEED}-{locale}")
    rng.shuffle(rows)
    n = SELECT_N if locale in LANGUAGES else GUARD_N
    return rows[:n], rows[n:]


def replay(locales):
    """The base model's own transcripts become the targets: training on them says 'do not change here'."""
    out = ROOT / "replay"
    out.mkdir(exist_ok=True)
    model, processor = load_base(str(ROOT / "base"))
    for locale in locales:
        dest = out / f"{locale}.parquet"
        if dest.exists():
            continue
        rows = sorted(held_out_validation(locale)[1][:REPLAY_N], key=lambda r: r["num_samples"])
        texts = []
        for i in range(0, len(rows), 12):
            texts += decode(model, processor, [wave(r) for r in rows[i:i+12]], REPLAY_LANGS[locale])
            torch.mps.empty_cache()
        pq.write_table(pa.table(dict(audio=[r["audio"]["bytes"] for r in rows], text=texts,
                                     language=[REPLAY_LANGS[locale]] * len(rows), path=[r["path"] for r in rows])),
                       dest)
        print(locale, len(rows), flush=True)


def flac(row):
    buf = io.BytesIO()
    sf.write(buf, wave(row), 16000, format="FLAC")
    return buf.getvalue()


def parquets(folder):
    return sorted(f for f in folder.glob("*.parquet") if not f.name.startswith("._"))  # exFAT AppleDouble files


def cv_train(code, language):
    test = [pq.read_table(f, columns=["client_id", "sentence"]).to_pydict() for f in parquets(ROOT / "cv" / code / "test")]
    # no CV test speaker or sentence leaks into training
    speakers = {c for t in test for c in t["client_id"]}
    sentences = {x for t in test for x in t["sentence"]}
    seen, picks = set(), []
    for split in ("train", "validated"):  # choose on the text columns first, read audio only for the picks
        for f in parquets(ROOT / "cv" / code / split):
            meta = pq.read_table(f, columns=["client_id", "path", "sentence"]).to_pydict()
            for i, (c, path, text) in enumerate(zip(meta["client_id"], meta["path"], meta["sentence"])):
                if c not in speakers and text not in sentences and path not in seen:
                    seen.add(path)
                    picks.append((f, i))
    random.Random(SEED).shuffle(picks)
    picks = picks[:CV_CAP]
    rows = []
    for f in sorted({f for f, _ in picks}):
        table = pq.read_table(f, columns=["path", "audio", "sentence"]).take([i for g, i in picks if g == f])
        rows += [dict(audio=r["audio"]["bytes"], text=r["sentence"], language=language, path=r["path"])
                 for r in table.to_pylist()]
    random.Random(SEED).shuffle(rows)
    return rows


def build():
    rows, counts = [], {}
    for locale, language in LANGUAGES.items():
        fleurs = [dict(audio=flac(r), text=r["raw_transcription"], language=language, path=r["path"])
                  for r in read_split(locale, "train")]
        cv = cv_train({"cy_gb": "cy", "sw_ke": "sw"}[locale], language)
        rows += fleurs * FLEURS_REPEAT + cv
        counts[f"fleurs-{locale}"], counts[f"cv-{locale}"] = len(fleurs), len(cv)
    for locale in REPLAY_LANGS:
        rp = [dict(r, audio=flac(dict(audio={"bytes": r["audio"]})))
              for r in pq.read_table(ROOT / "replay" / f"{locale}.parquet").to_pylist()]
        rows += rp * REPLAY_REPEAT
        counts[f"replay-{locale}"] = len(rp)
    random.Random(SEED).shuffle(rows)
    group = BATCH * 8
    with pq.ParquetWriter(TRAIN, pa.Table.from_pylist(rows[:1]).schema) as writer:
        for i in range(0, len(rows), group):  # one row group per write: no second full copy in memory
            writer.write_table(pa.Table.from_pylist(rows[i:i+group]))
    counts["total_rows"] = len(rows)
    (ROOT / "train23.json").write_text(json.dumps(counts, indent=2))
    print(counts, flush=True)


def batches(start=0):
    """Fixed order (the file is pre-shuffled), one row group in memory at a time; start = batch to begin at."""
    f = pq.ParquetFile(TRAIN)
    per_group = f.metadata.row_group(0).num_rows // BATCH  # 64-row groups hold whole batches
    assert f.metadata.row_group(0).num_rows % BATCH == 0, "row groups must hold whole batches"
    for g in range(start // per_group, f.num_row_groups):
        rows = f.read_row_group(g).to_pylist()
        for i in range(0 if g > start // per_group else start % per_group * BATCH, len(rows), BATCH):
            yield [dict(audio={"bytes": r["audio"]}, raw_transcription=r["text"], language=r["language"])
                   for r in rows[i:i+BATCH]]


def transcript_loss(model, inputs, multiple=32):
    """Same loss as model(**inputs).loss, but logits only for the transcript tail.
    Rows are left-padded, so every transcript ends the row; full logits over the ~150k vocabulary for audio
    positions cost GBs on long clips."""
    labels = inputs.pop("labels")
    first = (labels != -100).float().argmax(1).min().item()  # earliest supervised position in the batch
    keep = min(labels.shape[1], -(-(labels.shape[1] - first + 1) // multiple) * multiple)
    return model(**inputs, labels=labels[:, -keep:], logits_to_keep=keep).loss


def validate(model, processor, tag):
    rates = {}
    for locale in [*LANGUAGES, *GUARD]:
        name = LANGUAGES.get(locale) or REPLAY_LANGS[locale]
        rates[locale] = score(model, processor, held_out_validation(locale)[0], name,
                              RUN / f"val-{tag}-{locale}.jsonl", chars=locale in CHARS)
        torch.mps.empty_cache()
    return dict(select=sum(rates[l]["wer_pct"] for l in LANGUAGES) / len(LANGUAGES),
                guard_errors=sum(rates[l]["errors"] for l in GUARD),
                per_language={l: r["wer_pct"] for l, r in rates.items()})


def choose(history, base):
    """Lowest cy+sw WER among checks whose guard errors stay within 3% of the base; else the safest check."""
    ok = [h for h in history if h["guard_errors"] <= base["guard_errors"] * 1.03]
    return min(ok, key=lambda h: h["select"]) if ok else min(history, key=lambda h: h["guard_errors"])


def train(bench=False, budget_s=8 * 3600):
    torch.manual_seed(SEED)
    RUN.mkdir(exist_ok=True)
    ckpt = RUN / "ckpt"
    model, processor = load_base(str(ROOT / "base"))
    state = json.loads((RUN / "state.json").read_text()) if (RUN / "state.json").exists() else {}
    if "base" not in state and not bench:
        state["base"] = validate(model, processor, "base")
        (RUN / "state.json").write_text(json.dumps(state, indent=2))
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj|gate_proj))"))
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params), "LoRA weights must train in fp32"
    optimizer = torch.optim.AdamW(params, lr=LR)
    total = (pq.ParquetFile(TRAIN).metadata.num_rows + BATCH - 1) // BATCH
    steps = state.get("steps", total)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps))
    step = state.get("step", 0)
    if step:
        set_peft_model_state_dict(model, torch.load(ckpt / "lora.pt", map_location=model.device))
        extra = torch.load(ckpt / "optim.pt", map_location=model.device)
        optimizer.load_state_dict(extra["optimizer"])
        schedule.load_state_dict(extra["schedule"])
        print("resumed at step", step, "of", steps, flush=True)
    history = state.get("history", [])
    check_at = {steps * (i + 1) // CHECKS for i in range(CHECKS)}
    started, skipped, start_step = time.time(), 0, step
    for batch in batches(step):
        if step >= steps:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(batch), MICRO):  # 16 GB: logits over the ~150k vocabulary do not fit for 8 rows
            part = batch[i:i+MICRO]
            loss = transcript_loss(model, supervised_batch(model, processor, part, bucket_s=5, text_multiple=32))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            (loss * LOSS_SCALE * len(part) / len(batch)).backward()
        grads = [p.grad for p in params if p.grad is not None]
        if all(torch.isfinite(g).all() for g in grads):
            for g in grads:
                g.div_(LOSS_SCALE)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        else:
            skipped += 1  # fp16 overflow in this batch: skip it, as a dynamic scaler would
        schedule.step()
        step += 1
        if step % 25 == 0:
            torch.mps.empty_cache()  # one cached graph per padded shape otherwise
            rate = (step - start_step) / (time.time() - started)
            print(f"step {step}/{steps} loss {loss.item():.4f} {rate:.3f} steps/s skipped {skipped} "
                  f"mps {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB", flush=True)
        if bench and step - start_step >= 40:
            rate = 40 / (time.time() - started)
            print(f"BENCH {rate:.3f} steps/s -> {int(rate * budget_s)} steps in {budget_s / 3600:.0f} h "
                  f"(one pass = {total})", flush=True)
            return
        if step == 60 and "steps" not in state:
            # size the run to the time budget; the schedule and checks follow the new length
            steps = state["steps"] = min(total, int(step / (time.time() - started) * budget_s))
            check_at = {steps * (i + 1) // CHECKS for i in range(CHECKS)}
            print("run sized to", steps, "steps", flush=True)
        if step % SAVE_EVERY == 0 or step in check_at or step == steps:
            if step in check_at:
                model.eval()
                lora = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
                for s in SCALES:  # full-scale LoRA drifted the guard languages; a scaled-down merge may not
                    scale_lora(model, lora, s)
                    history.append(dict(step=step, scale=s, **validate(model, processor, f"{step}-s{s}")))
                    print("validation", history[-1], flush=True)
                scale_lora(model, lora, 1.0)
                model.peft_config["default"].base_model_name_or_path = BASE
                model.peft_config["default"].revision = REV
                model.save_pretrained(RUN / f"adapter-{step}")
            ckpt.mkdir(exist_ok=True)
            torch.save(get_peft_model_state_dict(model), ckpt / "lora.pt")
            torch.save(dict(optimizer=optimizer.state_dict(), schedule=schedule.state_dict()), ckpt / "optim.pt")
            state.update(step=step, steps=steps, history=history)
            (RUN / "state.json").write_text(json.dumps(state, indent=2))
            if step < steps:
                sys.exit(RESTART)  # MPS memory creeps into swap (0.31 -> 0.15 steps/s); a fresh process resumes here
    print("trained; chosen", choose(history, state["base"]), flush=True)


def scale_lora(model, lora, s):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in lora:
                p.copy_(lora[n] * s)


def merge():
    state = json.loads((RUN / "state.json").read_text())
    pick = choose(state["history"], state["base"])
    print("merging", pick, flush=True)
    model, processor = load_base(str(ROOT / "base"))
    model = PeftModel.from_pretrained(model, RUN / f"adapter-{pick['step']}")
    scale_lora(model, {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}, pick["scale"])
    model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(RUN / "merged")
    processor.save_pretrained(RUN / "merged")
    mix.complete_from_base(ROOT / "base", RUN / "merged")


def gate(report, tag="rumble-2.3"):
    """Pass: Welsh and Swahili beat Rumble-2.1 on FLEURS and Common Voice test (whole 95% interval below 0);
    no other language is worse than base (whole interval above 0)."""
    failures = []
    for key, r in report.items():
        if not isinstance(r, dict) or tag not in r:
            continue
        lo, hi = r["delta_95pct_points"]
        if r["reference"] == "rumble-2.1" and hi >= 0:
            failures.append(f"{key}: not clearly better than rumble-2.1")
        if r["reference"] == "base" and lo > 0:
            failures.append(f"{key}: worse than base (95% interval above 0)")
    return dict(passed=not failures, failures=failures)


def evaluate(only=None):
    """mix.evaluate with the 2.3 model; base and 2.1 logs from the 2.2 run are reused (same clips)."""
    mix.RUN = RUN
    mix.DISTILL = []
    mix.gate = gate
    out = RUN / "eval"
    out.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "run" / "eval").glob("*.jsonl"):
        if f.name.startswith(("base-", "rumble-2.1-")) and not (out / f.name).exists():
            (out / f.name).write_bytes(f.read_bytes())
    return mix.evaluate(lambda: None, only=only, tag="rumble-2.3")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "replay":
        replay(args or list(REPLAY_LANGS))
    elif cmd == "build":
        build()
    elif cmd == "train":
        train(bench="--bench" in args)
    elif cmd == "merge":
        merge()
    elif cmd == "evaluate":
        r = evaluate(set(args) or None)
        if not args:
            print("GATE", json.dumps(r["gate"]))
