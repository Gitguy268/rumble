#!/bin/bash
# Resume local23 training; the trainer exits 75 after each checkpoint so a fresh process clears MPS swap creep.
cd "$(dirname "$0")"
export RUMBLE_ROOT=$PWD/data HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
while :; do
  .venv/bin/python local23.py train; rc=$?
  [ $rc -eq 75 ] || { echo "train loop finished rc=$rc"; exit $rc; }
done
