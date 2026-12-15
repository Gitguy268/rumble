#!/bin/bash
# Rumble-2.3 pass, a few sets per process (MPS graph cache resets), then a reusing full run for metrics + gate.
cd "$(dirname "$0")"
export RUMBLE_ROOT=$PWD/data HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for group in "cy_gb" "sw_ke" "ar_eg de_de el_gr en_us" "es_419 fr_fr it_it ja_jp" "ko_kr nl_nl pl_pl pt_br" \
             "vi_vn cmn_hans_cn ru_ru hi_in" "tr_tr sv_se id_id th_th" "cv-cy cv-sw"; do
  .venv/bin/python local23.py evaluate $group 2>&1 | grep --line-buffered "rumble-2.3\|Error\|Traceback" || true
done
.venv/bin/python local23.py evaluate 2>&1 | grep --line-buffered "GATE\|gate\|Error\|Traceback"
