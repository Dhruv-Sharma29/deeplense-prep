"""One-off: pack the 37,500 .npy files and the fixed split into data/deeplense_test1.npz (~1 GB) for uploading.

The split indices are stored in the file, so every machine uses the same split whatever `datasets` version it has.
They come from the same calls notebook 01 used: stratified train_test_split, seed 42, 10% test, then 10% of the rest as val.
"""

from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, Features, Value

ROOT = Path(__file__).resolve().parent.parent / "data"
CLASSES = ["no", "sphere", "vort"]

items = [
    (f, label)
    for split in ["train", "val"]
    for label, cls in enumerate(CLASSES)
    for f in sorted((ROOT / "dataset" / split / cls).glob("*.npy"))
]
labels = np.array([label for _, label in items], dtype=np.int64)
images = np.empty((len(items), 1, 150, 150), dtype=np.float32)
for i, (f, _) in enumerate(items):
    images[i] = np.load(f)

ds = Dataset.from_dict(
    {"idx": np.arange(len(items)), "label": labels},
    features=Features({"idx": Value("int64"), "label": ClassLabel(names=CLASSES)}),
)
rest_test = ds.train_test_split(test_size=0.1, stratify_by_column="label", seed=42)
train_val = rest_test["train"].train_test_split(test_size=0.1, stratify_by_column="label", seed=42)
idx = {k: np.array(d["idx"]) for k, d in [("train", train_val["train"]), ("val", train_val["test"]), ("test", rest_test["test"])]}

assert sorted(np.concatenate(list(idx.values())).tolist()) == list(range(len(items))), "splits must cover every image once"
np.savez_compressed(
    ROOT / "deeplense_test1.npz",
    images=images,
    labels=labels,
    classes=np.array(CLASSES),
    **{f"{k}_idx": v for k, v in idx.items()},
)
print({k: len(v) for k, v in idx.items()}, "->", ROOT / "deeplense_test1.npz")
