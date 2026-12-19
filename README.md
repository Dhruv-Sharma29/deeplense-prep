# DeepLense Common Test I: multi-class lensing classification

Solution to ML4SCI DeepLense **Common Test I**: classify simulated strong-lensing images into three classes. `no` has no substructure, `sphere` has subhalo substructure, and `vort` has vortex substructure. PyTorch, scored by one-vs-rest ROC AUC.

## Result (held-out test set, 3,750 images)

| Model | Macro AUC | no | sphere | vort | Accuracy |
|---|---|---|---|---|---|
| Logistic regression, 50×50 pixels | 0.586 | 0.622 | 0.525 | 0.612 | 0.405 |
| Logistic regression, radial profile | 0.587 | 0.607 | 0.515 | 0.637 | 0.403 |
| **ResNet-18, ImageNet init (3 seeds, mean ± std)** | **0.9950 ± 0.0002** | **0.9958 ± 0.0001** | **0.9912 ± 0.0004** | **0.9981 ± 0.0000** | **0.963 ± 0.003** |

The test set was scored once, after the final setup was chosen on validation (validation macro AUC 0.9960 ± 0.0005).

<p>
<img src="figures/roc_test.png" width="48%" alt="One-vs-rest ROC curves per class for three seeds, with a zoomed inset of the top-left corner">
<img src="figures/confusion_test.png" width="42%" alt="Confusion matrix summed over three seeds">
</p>

## What I found

- **Linear models are close to chance (AUC ≈ 0.59), and `sphere` is at chance (0.52).** A 106-number radial profile matches 2,500 pixels. So the little linear signal there is comes from ring size, and the substructure itself is not linearly visible. The CNN takes `sphere` from 0.52 to 0.991, which points to local, spatially placed perturbations that a convolutional model can pick up.
- **`sphere` is the hard class.** It is involved in 94% of the test errors (387 of 413, summed over 3 seeds). The largest single error is `sphere` predicted as `no` (139). `no` and `vort` are almost never confused (26). This fits the data: the mean `vort − no` image shows a coherent ring pattern, while `sphere − no` is weaker and noisy.
- **The images have a preferred orientation.** The mean image of every class is a horizontal ellipse, so I augment with horizontal and vertical flips only. Adding 90° rotations did not help on validation (0.9954 vs 0.9955–0.9963 for the flips-only seeds, from one seed).
- **ImageNet initialization helps a lot at this budget.** Pretrained weights reach 0.97 validation AUC in 3 epochs. Training from scratch reached 0.920 after 25 epochs and was still improving, so this is a 25-epoch comparison, not a claim that scratch training can't catch up.

## Method

- **Data:** 37,500 single-channel 150×150 images (12,500 per class), each min-max scaled to [0, 1]. The provided train and val folders are pooled and re-split **90:10 stratified** (seed 42), with 10% of the training part held out for validation. The result is 30,375 train / 3,375 val / 3,750 test, balanced. A SHA-1 hash check finds no duplicate images within or across splits.
- **Model:** torchvision ResNet-18. `conv1` takes 1 channel, using the pretrained RGB filters summed, and `fc` has 3 outputs. Inputs are normalized with the train-split mean and std only.
- **Training:** AdamW (lr 1e-3, weight decay 0.01), OneCycle schedule, batch 128, 25 epochs. The best epoch is kept by validation macro AUC. Runs took about 46 s per epoch on a Kaggle T4.
- **Selection:** every choice (pretrained vs scratch, rotations, best epoch) was made on validation. The test split is read only in `notebooks/03_evaluation.ipynb`.

## Files

| Path | What |
|---|---|
| `notebooks/01_data_exploration.ipynb` | class balance, sample images, per-class mean and difference maps |
| `notebooks/02_baseline.ipynb` | leakage check and linear baselines (validation) |
| `notebooks/03_evaluation.ipynb` | test-set ROC, AUC, confusion matrix, baselines on test |
| `notebooks/pack_data.py` | packs the `.npy` files and fixed split indices into one `.npz` |
| `notebooks/train.py` | training script, one run per seed |
| `notebooks/data.py` | loads the packed splits |
| `runs/kaggle_v*/runs/*/log.json` | per-epoch training logs for every run |
| `runs/test_results.json` | test metrics per seed |
| `PLAN.md`, `KAGGLE.md` | working plan with validation results, Kaggle workflow |

## Reproduce

```bash
pip install -r requirements.txt
# unzip the Common Test I dataset into data/dataset/{train,val}/{no,sphere,vort}/*.npy
python notebooks/pack_data.py                                     # -> data/deeplense_test1.npz
cd notebooks && for s in 0 1 2; do python train.py --pretrained --seed $s; done
```

Then point `CKPTS` in `03_evaluation.ipynb` at `runs/resnet18_pre_s{0,1,2}/best.pt` and run it. Model weights (`*.pt`) and data are not in git because of their size.

## Limitations

- Three seeds of one architecture. There is no hyperparameter search, and the rotation result rests on a single seed.
- Simulated data only. Nothing here tests how the model transfers to real observations.
- At about 0.995 AUC, macro AUC barely separates models. The confusion matrix and the `sphere` errors are more informative than the third decimal.
