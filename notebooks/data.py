"""Common Test I data: the packed file from pack_data.py, with its fixed train/val/test split.

Looks for the file in $DEEPLENSE_NPZ, then data/deeplense_test1.npz, then anywhere under /kaggle/input.
"""

import glob
import os
from pathlib import Path

import numpy as np

CLASSES = ["no", "sphere", "vort"]


def _find():
    if os.environ.get("DEEPLENSE_NPZ"):
        return Path(os.environ["DEEPLENSE_NPZ"])
    local = Path(__file__).resolve().parent.parent / "data" / "deeplense_test1.npz"
    if local.exists():
        return local
    found = glob.glob("/kaggle/input/**/deeplense_test1.npz", recursive=True)
    if found:
        return Path(found[0])
    raise FileNotFoundError("deeplense_test1.npz not found: run pack_data.py, or set DEEPLENSE_NPZ")


def load_splits():
    """Return ((x, y) train, (x, y) val, (x, y) test) as numpy arrays; x is float32 (n, 1, 150, 150).

    test: the 10% hold-out the task asks for (same split as 01_data_exploration). Touch it once, at the end.
    val:  10% of the remaining 90%, for early stopping and choosing between models.
    """
    z = np.load(_find())
    images, labels = z["images"], z["labels"]
    return tuple((images[z[f"{k}_idx"]], labels[z[f"{k}_idx"]]) for k in ["train", "val", "test"])


if __name__ == "__main__":
    for name, (x, y) in zip(["train", "val", "test"], load_splits()):
        print(name, x.shape, x.dtype, np.bincount(y, minlength=3).tolist())
