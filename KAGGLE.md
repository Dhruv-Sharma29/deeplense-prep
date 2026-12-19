# Training on Kaggle

The MacBook Air has no fan and throttles under long GPU runs, so training happens on a free Kaggle GPU.
Only `train.py` and `data.py` run there. They need torch, torchvision, scikit-learn and numpy, which Kaggle already has, and not `datasets`.

## With the Kaggle CLI (what we use)

Everything is staged under `data/kaggle/` (git-ignored). All three items are **private** to `dhruvsharma2905`.

| Folder | Kaggle item | Contents |
|---|---|---|
| `data/kaggle/deeplense-test1/` | dataset `deeplense-test1` | `deeplense_test1.npz` (hard link to `data/`) |
| `data/kaggle/deeplense-code/` | dataset `deeplense-code` | copies of `notebooks/data.py`, `notebooks/train.py` |
| `data/kaggle/kernel/` | script kernel `deeplense-common-test-1` | copy of `notebooks/kaggle_run.py`, GPU + internet on |

```bash
# after changing data.py / train.py
cp notebooks/data.py notebooks/train.py data/kaggle/deeplense-code/
kaggle datasets version -p data/kaggle/deeplense-code -m "what changed"

# start a run (edit RUNS in notebooks/kaggle_run.py first)
cp notebooks/kaggle_run.py data/kaggle/kernel/
kaggle kernels push -p data/kaggle/kernel --accelerator NvidiaTeslaT4

# check on it, then fetch logs and outputs
kaggle kernels status dhruvsharma2905/deeplense-common-test-1
kaggle kernels output dhruvsharma2905/deeplense-common-test-1 -p runs/kaggle
```

## Web UI alternative: one-time setup

1. **Data dataset.** On kaggle.com: Datasets → New Dataset → upload `data/deeplense_test1.npz` (932 MB). Name it `deeplense-test1` and keep it **Private**.
   It holds the images as float32 plus the fixed train/val/test indices, so Kaggle uses exactly the same split as your Mac. If you ever need to rebuild it: `python notebooks/pack_data.py`.
2. **Code dataset.** New Dataset → upload `notebooks/data.py` and `notebooks/train.py`. Name it `deeplense-code`, Private.
   When the code changes, use "New Version" on this dataset instead of making a new one.
3. **Notebook.** New Notebook → Add Input → both datasets. In the settings panel:
   - Accelerator: **GPU** (P100 or T4; the script uses one GPU).
   - Internet: **On**. Only the `--pretrained` run needs it, to download the ImageNet weights (~45 MB from download.pytorch.org).
   Kaggle asks for phone verification before it enables GPU and internet.

## Notebook cells

```python
# 1. copy the code next to the outputs
!cp $(find /kaggle/input -name train.py -o -name data.py) /kaggle/working/
%cd /kaggle/working
!python data.py   # should print 30375 / 3375 / 3750, balanced
```

```python
# 2. the three setups, seed 0, one after another (each picks its best epoch on val; test is never read)
!python train.py --seed 0              --out /kaggle/working/runs
!python train.py --seed 0 --pretrained --out /kaggle/working/runs
!python train.py --seed 0 --rot90      --out /kaggle/working/runs
```

```python
# 3. compare best val AUC per run
import json, glob
for f in sorted(glob.glob("runs/*/log.json")):
    e = max(json.load(open(f))["epochs"], key=lambda r: r["val_auc"])
    print(f.split("/")[1], "epoch", e["epoch"], "val AUC", round(e["val_auc"], 4), "per class", e["val_auc_per_class"])
```

Then run seeds 1 and 2 for the winning setup, e.g. `!python train.py --seed 1 --pretrained --out /kaggle/working/runs`.

## Tips

- Use **Save Version → Save & Run All** instead of running interactively. It runs in the background (up to 12 h), so you can close the laptop, and everything in `/kaggle/working` is kept as the version's output.
- Download `runs/` from the Output tab into this repo's `runs/` folder. The `best.pt` files are git-ignored; the `log.json` files are small and worth committing.
- Check the first epoch's `seconds` in the log to get the real time per run on Kaggle's GPU.
