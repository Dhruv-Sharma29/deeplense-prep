"""Kaggle kernel entry point: run train.py for each setup in RUNS, then print a validation summary.

Pushed with the Kaggle CLI (see KAGGLE.md). Edit RUNS and push a new version for the next batch.
"""

import glob
import json
import shutil
import subprocess
import sys

# batch 1 (done): scratch s0, pretrained s0, scratch+rot90 s0 -> pretrained won (val AUC 0.996 vs 0.920 / 0.906)
RUNS = [
    ["--seed", "1", "--pretrained"],
    ["--seed", "2", "--pretrained"],
    ["--seed", "0", "--pretrained", "--rot90"],  # orientation test on the winning setup
]

for f in glob.glob("/kaggle/input/**/train.py", recursive=True) + glob.glob("/kaggle/input/**/data.py", recursive=True):
    shutil.copy(f, "/kaggle/working/")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
subprocess.run([sys.executable, "data.py"], check=True, cwd="/kaggle/working")

for args in RUNS:  # keep going if one run fails (e.g. no internet for --pretrained)
    print("\n=== train.py", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "train.py", *args, "--out", "/kaggle/working/runs"], cwd="/kaggle/working")
    print("exit code", r.returncode, flush=True)

print("\n=== summary (validation only)")
for f in sorted(glob.glob("/kaggle/working/runs/*/log.json")):
    epochs = json.load(open(f))["epochs"]
    b = max(epochs, key=lambda r: r["val_auc"])
    print(f"{f.split('/')[-2]:28s} best epoch {b['epoch']:2d}/{len(epochs):2d}  val AUC {b['val_auc']:.4f}  "
          f"per class {b['val_auc_per_class']}  acc {b['val_acc']:.3f}  ~{epochs[0]['seconds']:.0f}s/epoch")
