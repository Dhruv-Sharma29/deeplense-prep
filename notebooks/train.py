"""Train ResNet-18 for Common Test I. Picks the best epoch by validation macro AUC; never reads the test split.

    python train.py --seed 0                 # from scratch, flips only
    python train.py --seed 0 --pretrained    # ImageNet weights (downloads ~45 MB on first use)
    python train.py --seed 0 --rot90         # also random 90° rotations
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

from data import load_splits

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--pretrained", action="store_true")
p.add_argument("--rot90", action="store_true")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--patience", type=int, default=6, help="stop after this many epochs without a better val AUC")
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--max-steps", type=int, default=0, help="stop each epoch early; for smoke tests only")
p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "runs"), help="on Kaggle: /kaggle/working/runs")
args = p.parse_args()

name = f"resnet18_{'pre' if args.pretrained else 'scratch'}{'_rot90' if args.rot90 else ''}_s{args.seed}"
out = Path(args.out) / name
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# whole train split in memory as float32: 30,375 x 1 x 150 x 150 ≈ 2.7 GB
(x_tr, y_tr), (x_va, y_va), _ = load_splits()
x_tr, y_tr, x_va = torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(x_va)
MEAN, STD = x_tr.mean().item(), x_tr.std().item()  # train split only, so val/test don't leak into normalization
if device == "cuda":  # 2.7 GB fits on a 16 GB GPU; saves a host->GPU copy every step
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    torch.backends.cudnn.benchmark = True

model = torchvision.models.resnet18(weights="IMAGENET1K_V1" if args.pretrained else None)
w = model.conv1.weight.data.sum(1, keepdim=True)  # 1 input channel; summing RGB = feeding the gray image to all 3
model.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
if args.pretrained:
    model.conv1.weight.data = w
model.fc = torch.nn.Linear(model.fc.in_features, 3)
model.to(device)

steps_per_epoch = len(x_tr) // args.batch_size
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1)


def augment(x):
    # flips keep the horizontal-ellipse orientation of the simulations; 90° rotations don't (see PLAN.md)
    b = len(x)
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-1), x)
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-2), x)
    if args.rot90:  # a transpose plus the two flips gives all 8 rotations/reflections, including 90° rotations
        x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.transpose(-1, -2), x)
    return x


@torch.no_grad()
def predict(x):
    model.eval()
    probs = [F.softmax(model(((xb.to(device)) - MEAN) / STD), 1).cpu() for xb in x.split(512)]
    return torch.cat(probs).numpy()


log, best, bad = [], -1.0, 0
for epoch in range(args.epochs):
    model.train()
    t0, losses = time.time(), []
    perm = torch.randperm(len(x_tr), device=x_tr.device)
    for step in range(steps_per_epoch):
        if args.max_steps and step >= args.max_steps:
            break
        idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
        xb = augment((x_tr[idx].to(device) - MEAN) / STD)
        loss = F.cross_entropy(model(xb), y_tr[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    p_va = predict(x_va)
    per_class = roc_auc_score(y_va, p_va, multi_class="ovr", average=None)
    row = {
        "epoch": epoch + 1,
        "train_loss": float(np.mean(losses)),
        "val_auc": float(per_class.mean()),
        "val_auc_per_class": per_class.round(4).tolist(),
        "val_acc": float((p_va.argmax(1) == y_va).mean()),
        "seconds": round(time.time() - t0, 1),
    }
    log.append(row)
    print(json.dumps(row), flush=True)
    (out / "log.json").write_text(json.dumps({"args": vars(args), "device": device, "epochs": log}, indent=1))
    if row["val_auc"] > best:
        best, bad = row["val_auc"], 0
        torch.save({"model": model.state_dict(), "mean": MEAN, "std": STD, "args": vars(args), "epoch": epoch + 1}, out / "best.pt")
    else:
        bad += 1
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs", flush=True)
            break

print(f"best val macro AUC {best:.4f} -> {out / 'best.pt'}")
