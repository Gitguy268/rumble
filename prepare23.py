"""Rumble-2.3 data, downloaded straight into data/ (exFAT: no HF cache symlinks).

FLEURS cy/sw train, Common Voice 17 cy train + validated, sw train + a quarter of validated.
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from settings import DATA, DATA_REV, CV, CV_REV, CONTROLS22

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
MIN_FREE = 5 * 2**30


def fetch(repo, rev, name, dest):
    if shutil.disk_usage(ROOT).free < MIN_FREE:
        raise SystemExit("less than 5 GiB free on the drive, stopping")
    target = dest / "-".join(Path(name).parts[2:])  # validated/ has chunk folders with repeated file names
    if target.exists():
        return
    path = hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=ROOT / "dl")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.move(path, target)
    print(target, flush=True)


for locale in ("cy_gb", "sw_ke"):
    fetch(DATA, DATA_REV, f"{locale}/train/0000.parquet", ROOT / "fleurs" / locale / "train")
for locale in CONTROLS22:  # replay + guard sets come from validation
    fetch(DATA, DATA_REV, f"{locale}/validation/0000.parquet", ROOT / "fleurs" / locale / "validation")

files = sorted(f for f in HfApi().list_repo_files(CV, repo_type="dataset", revision=CV_REV) if f.endswith(".parquet"))
for code, split, share in [("cy", "train", 1), ("cy", "validated", 1), ("sw", "train", 1), ("sw", "validated", 4)]:
    for i, name in enumerate(f for f in files if f.startswith(f"{code}/{split}/")):
        if i % share == 0:
            fetch(CV, CV_REV, name, ROOT / "cv" / code / split)
shutil.rmtree(ROOT / "dl", ignore_errors=True)
print("prepared", flush=True)
