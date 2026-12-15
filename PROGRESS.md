# Rumble-2.2 progress

Goal (user, 2026-12-07): improve Rumble-2.1 using CohereLabs/cohere-transcribe-2.0 and -nano "and more";
Apache-2.0; ship safetensors, GGUF, ONNX, OpenVINO; training on Modal. User said: no questions.

## Plan
1. Gap check (Mac, free): FLEURS validation, Rumble-2-Flash vs Cohere 2.0 vs nano, 14 Cohere languages.
   Distill only languages where Cohere 2.0 wins clearly (>= ~1.5 WER points).
2. Teacher labels: weakly labelled CC-BY audio (YODAS2) labelled by Cohere 2.0, kept only where nano agrees.
   Style matched to Rumble's default prompt (digits, no fillers, verbatim).
3. "More": Common Voice 17 (CC0, fixie-ai mirror) cy + sw train, resampled 48k -> 16k.
4. One multilingual LoRA, merged into the base (exports cannot route adapters).
   Gate: trained languages improve on FLEURS test; controls (en nl ru hi tr sv id th) not worse beyond paired CI.
   Publish whatever the result (failure stated on card).
5. Exports that actually run: merged safetensors; GGUF via llama.cpp convert_hf_to_gguf (text + mmproj), checked with
   llama-mtmd-cli; ONNX via Wasser1462/Qwen3-ASR-onnx (sherpa-onnx layout), checked with sherpa-onnx; OpenVINO via ovc
   from the ONNX graphs.
6. Modal budget: ~$13 left this month on 2026-12-07 (shared with LvW-Embed). Cap this project at ~$5.

## Log
- 2026-12-07: workspace /Volumes/SDrive/Rumble-2.2 (clone of ~/hf-calibrate-round/stage/rumble-2.1, branch rumble-2.2),
  .venv = transformers 5.28.0.dev0 (git main, has cohere_asr_v2 + qwen3_asr), torch 2.15.
- 2026-12-07 gap check (FLEURS validation, 60 clips/lang, seed 2202, work/gap/validation/*.json, Mac MPS bf16):
  Cohere 2.0 beats Rumble-2-Flash by >= 1.5 points in all languages but English (0.7). DISTILL = 13 languages (all but en).
  Arabic 18.08 / Nano 10.81 / 2.0 9.00; Japanese CER 7.12 / 2.82 / 1.25; Chinese CER 9.45 / 8.94 / 6.94.
- Teacher labels: YODAS2 `<code>000` (manual captions) shards, 3-20 s chunks, Cohere 2.0 clean mode, kept if Nano
  disagreement <= 10% AND caption disagreement <= 50% (drops English speech under Dutch captions etc.).
  Yield ~70% for de/es/fr (≈2.5k clips, ≈10 h each); Arabic only 178/1207 (dialect vs caption).
- Export path proven on the BASE model (Modal `export --source /cache/base --name base`):
  GGUF via gguf_convert.py (3 patches for this llama.cpp commit: qwen2 pre-tokenizer, transformers-layout audio +
  projector tensor names, mrope sections [24,20,20]) + gguf_template.jinja (Rumble control tokens + language).
  llama-server (brew build 12977) transcribes Dutch correctly, forced language and auto-detect.
  ONNX via sherpa-onnx scripts/qwen3-asr/export_onnx.py @a6c85a2: sherpa-onnx FP32 + INT8 transcribe correctly.
  OpenVINO: ov.convert_model on the ONNX graphs (FP16 weights) + ov_transcribe.py; same text as ORT.
- Blocked locally: running the cloned llama.cpp converter on the Mac (auto-mode classifier) -> all converters run on Modal.

## 2026-12-08: local evaluation stopped for low memory
- Claude Code stopped the local MPS evaluation (mix.evaluate) because the Mac was low on memory. It was not a code failure.
- Finished logs in data/run/eval (FLEURS test, WER):
  - Welsh: base 44.09, Rumble-2.1 38.23 (1,021 clips)
  - Swahili: base 65.84 (487 clips)
- Not run yet: Rumble-2.1 Swahili, all Rumble-2.2 logs, the 20 other languages, Common Voice, metrics.json and the gate.
- training.score now reuses a finished log for the same clips, so a rerun resumes. Rerun only when the user asks:
  `cd /Volumes/SDrive/Rumble-2.2 && RUMBLE_ROOT=$PWD/data HF_HUB_OFFLINE=1 .venv/bin/python -c "import json, mix; print(json.dumps(mix.evaluate(lambda: None)['gate'], indent=2))"`
- Still to do after it: check_formats.py, the four cards, and the HF upload.

## 2026-12-08: evaluation, formats, release
- The memory stall came from MPS caching a graph per input shape plus all audio held at once. Fixes: lazy per-set loading, per-batch log flush, and eval22.sh, which runs one process per group of sets.
- Gate FAILED (data/run/metrics.json). FLEURS test:
  - Welsh: 36.39, against 2.1 38.23 and base 44.09.
  - Swahili: 28.39, against 2.1 26.63.
  - Every distilled language is worse than base or within noise.
  - Hindi, Turkish, Swedish and Indonesian are worse beyond noise.
- Common Voice test:
  - Welsh: 2.2 38.34, 2.1 56.03, base 47.30.
  - Swahili: 2.2 42.56, 2.1 47.46, base 77.72.
- Thai was rescored by characters (base 8.81, 2.2 9.31; the interval includes 0).
- Format check: 20 clips × 6 languages, in work/formats.json.
  - OpenVINO FP16/INT8 ≈ Transformers.
  - GGUF Q8_0/Q5_K_M are close, but Swahili runs 3–4.5 points worse.
  - GGUF Q4_K_M is bad: about +8 Welsh, +12 Swahili.
  - sherpa-onnx is 3–6 points worse on Welsh. It's a front-end difference: the same graphs in OpenVINO match.
- sherpa-onnx needed the base tokenizer_config.json, because the slim transformers 5 file has no added-token table. It's now copied into all release folders; merge and export always copy it.
- Uploaded Rumble-2.2, -GGUF, -ONNX and -OpenVINO (public). The cards state FAILED. Added a pointer on the Rumble-2.1 card.

# Rumble-2.3 (branch rumble-2.3, started 2026-12-14)

Goal (user): improve Rumble-2.2, train the small model on this Mac (M4, 16 GB, MPS), keep everything on SDrive,
publish public on HF (Rumble-2.3, -GGUF, -ONNX, -OpenVINO) and GitHub (new repo Gitguy268/rumble for all versions).

## Changes against 2.2 (why: data/run/metrics.json)
- No Cohere distillation (13 languages came out equal or worse than base).
- Replay: base-model transcripts of 100 FLEURS validation clips × 20 languages (data/replay), ×3 in the mix,
  so the LoRA learns "no change" there. Selection/guard clips are held out of replay; FLEURS test is never used.
- Data: FLEURS cy/sw train ×2 + Common Voice 17 cy/sw 15k clips each (train + validated, no CV test speakers or
  sentences) + replay = 48,994 rows (data/train23.json), pre-shuffled in data/train23.parquet (row groups of 64).
- Checkpoint choice on cy+sw validation (72 each) with a guard: hi/tr/sv/id/ar/el validation errors within 3% of base.
- Gate: cy and sw beat 2.1 on FLEURS and CV test (interval below 0); nothing else worse than base (interval above 0).
- FLEURS refs/convert/parquet was regenerated after 2.2 (new pin d5f215a); all 38 local val/test files byte-identical.

## Local training notes (MPS)
- fp16 base + fp32 LoRA, static loss scale 1024 (skip step on overflow), batch 8 as 2 micro-batches of 4.
- Memory: full-vocabulary logits on long clips spiked the process to 19 GB and swapped (0.03 steps/s).
  Fix: transcript_loss (logits_to_keep for the left-padded transcript tail; equals the full loss, work/losscheck23.py)
  + audio padded to 5 s buckets and tokens to multiples of 32. Now 0.30 steps/s steady, peak < 10 GB.
- Run: `caffeinate -i ./train23.sh` (local23.py train exits 75 after each save and the loop resumes it, from
  data/run23/ckpt every 250 steps; state in data/run23/state.json). Log: work/train23.log.
- Exports: `export23.sh` (local, venv ~/.venvs/rumble-export); the llama.cpp converter runs locally fine now.

## Log
- 2026-12-14: deleted work/{release,hf,dl,export-base-dl,ov-base} (user approved; all on HF). Replay done, data built.
- 2026-12-14 18:55: training started (one pass ≈ 6,125 steps ≈ 5.7 h).
- 2026-12-14 21:30: step 1531 check: cy 43.9 → 40.8, sw 66.5 → 28.8, but guard errors 416 vs base 325 (+28%);
  sv/el diffs were real content errors, validation was in eval mode, all guard languages were in replay.
  Scale test on that adapter: ×0.75 guard 358, ×0.5 guard 330 with better Welsh. Changed: every check validates the
  LoRA at 1.0/0.75/0.5, keeps adapter-<step>, merge applies the chosen scale. Speed had fallen to ~0.15 steps/s
  (swap creep); the trainer now exits after every save and train23.sh resumes it (back to 0.31).
- 2026-12-15 06:45: trained. No full-scale check passed the guard (410–416). Chosen: step 6125 at 0.5
  (val cy 35.5, sw 28.2, guard 329). Finer scales 0.55–0.65 on 4593/6125 all 340–347, over the limit.
  data/train23.parquet deleted afterwards for disk (rebuild with `local23.py build`).
- Test (eval23.sh, data/run23/metrics.json): **gate FAILED**.
  - FLEURS cy 33.39 (2.1 38.23, 2.2 36.39), CV-cy 34.05 (2.2 38.34): best Welsh so far.
  - FLEURS sw 30.80 (2.1 26.63, 2.2 28.39): fails. CV-sw 44.76 (2.1 47.46, 2.2 42.56).
  - Worse than base beyond the interval: el +0.72, it +0.37, ru +0.53, hi +0.82 (2.2 had hi +1.77, tr/sv/id too).
  - Thai rescored by characters: 9.10 vs base 8.81, within noise.
- Formats (work/formats-2.3.json, 20 clips × 6 langs): ONNX/OpenVINO within ~1.5 of Transformers (the 2.2 sherpa
  Welsh gap did not show up); GGUF Swahili ~3.5 behind; Q5_K_M Welsh −5.6. No Q4_K_M shipped; mmproj Q8_0 unscored.
- Published HF Lucasgitguy-co/Rumble-2.3, -GGUF, -ONNX, -OpenVINO (public, FAILED on cards) and GitHub
  Gitguy268/rumble (public, main = 2.3).
