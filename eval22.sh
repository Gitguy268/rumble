#!/bin/bash
# Rumble-2.2 pass, a few sets per process (MPS graph cache resets), then a reusing full run for metrics.
cd /Volumes/SDrive/Rumble-2.2
export RUMBLE_ROOT=$PWD/data HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for group in "cy_gb" "sw_ke" "ar_eg de_de el_gr en_us" "es_419 fr_fr it_it ja_jp" "ko_kr nl_nl pl_pl pt_br" \
             "vi_vn cmn_hans_cn ru_ru hi_in" "tr_tr sv_se id_id th_th" "cv-cy cv-sw"; do
  .venv/bin/python -c "
import sys, mix
mix.evaluate(lambda: None, only=set(sys.argv[1].split()))" "$group" 2>&1 | grep --line-buffered "rumble-2.2\|Error\|Traceback" || true
done
.venv/bin/python -c "
import json, mix
r = mix.evaluate(lambda: None)
print('GATE', json.dumps(r['gate']))" 2>&1 | grep --line-buffered "GATE\|Error\|Traceback"
