# Common Test I plan

Task: classify lensing images into `no` / `sphere` (subhalo) / `vort` (vortex), PyTorch, 90:10 split, report ROC curves and AUC. Check the 2027 test page when it's posted in case the wording changes.

What's already settled (notebook `01_data_exploration.ipynb`):
- 37,500 images, 12,500 per class, `(1, 150, 150)` float64 → cast to float32.
- Pooled train+val, stratified 90:10 with seed 42 → 33,750 / 3,750, balanced.
- Each image is already min-max scaled to [0, 1] (checked on 300 samples). Mostly dark: mean ≈ 0.06, std ≈ 0.12.
- Hardware: M4, 16 GB, MPS available.

## Step 0: housekeeping (10 min)
- ~~Add `datasets==5.2.0` to `requirements.txt`~~ (done)
- Commit the notebook once sections 2–4 are filled in.

## Step 1: finish exploration (sections 2–4 are empty)
- Show 4–5 images per class and the **mean image per class**.
- Per-class pixel statistics.
- Decide: is the extra per-pixel standardization (mean 0.06, std 0.12) worth it on top of the existing [0,1] scaling? Write down why.
- Question to answer in writing: what visual feature separates `sphere` from `vort`? That was the guess; the baselines and CNN both say sphere is the hardest class overall (vs `no` as much as vs `vort`); check with the confusion matrix in Step 5.

## Step 2: hold out properly before training anything (done: `notebooks/data.py`, 30,375 / 3,375 / 3,750, no duplicates across splits)
- The 10% split is the **test set**. Don't look at it until the end.
- Split 10% of the 90% off again as validation, for early stopping and choosing between models.
- Otherwise the test AUC is selected on the test set and looks better than it really is.

## Step 3: baseline (sets the floor)
- Logistic regression on images downsampled to 50×50 (sklearn), or a 3-layer CNN.
- If the baseline already reaches ~0.99 AUC, the task is easy and your write-up should say so. If it's ~0.6, the CNN's gain is the story.
- **Done (`notebooks/02_baseline.ipynb`, validation split):**

  | Features | Macro AUC | no | sphere | vort | Acc |
  |---|---|---|---|---|---|
  | Pixels 50×50 (2,500) | 0.594 | 0.637 | 0.519 | 0.625 | 0.410 |
  | Radial profile (106) | 0.596 | 0.628 | 0.509 | 0.652 | 0.408 |

  Linear models are close to chance. Sphere is at chance. The radial profile alone matches the pixel model, so the little linear signal there is comes from ring size. The "big ring = vort" shortcut exists but is weak. Re-score both baselines on the test set in Step 5, next to the CNN.

## Step 4: main model
- ResNet-18, `conv1` changed to 1 input channel, 3 outputs, AdamW, cosine LR schedule, ~20–30 epochs with early stopping on val AUC.
- Compare: trained from scratch vs ImageNet-pretrained (copy the single channel into all 3, or average the conv1 weights). Pick one based on validation, not on the test set.
- Augmentation: start with horizontal + vertical flips. The mean image is a horizontal ellipse in every class, so the simulations have a preferred orientation, and flips keep it. 90° rotations break it: try them as a validation-set experiment, not as the default. Avoid arbitrary-angle rotations unless you handle the corners.
- Pick a batch size that fits on MPS. Log time per epoch.
- **Status:** `notebooks/train.py` is ready. A local from-scratch run was stopped after 5 epochs (val AUC 0.555) because the fanless Air throttles. Training moves to Kaggle: see `KAGGLE.md`.
- **Batch 1 (Kaggle T4, seed 0, 25 epochs, ~46 s/epoch; logs in `runs/kaggle_v1/runs/`), validation:**

  | Setup | Best val AUC | no | sphere | vort | Acc | Notes |
  |---|---|---|---|---|---|---|
  | Pretrained (ImageNet), flips | **0.9963** | 0.9966 | 0.9937 | 0.9985 | 0.971 | 0.97 after 3 epochs; smooth curve |
  | Scratch, flips | 0.9196 | 0.9714 | 0.8705 | 0.9170 | 0.782 | below baseline until epoch 7; noisy; still rising at 25 |
  | Scratch, flips + rot90 | 0.9057 | 0.9604 | 0.8549 | 0.9018 | 0.761 | same shape as scratch |

  Pretrained wins. Scratch is undertrained at 25 epochs, so "pretrained > scratch" holds for this budget, not in general. Scratch vs scratch+rot90 (0.920 vs 0.906) is one seed of a noisy curve: inconclusive.
- **Batch 2 (Kaggle T4, 25 epochs; logs in `runs/kaggle_v2/runs/`), validation:**

  | Setup | Val AUC | no | sphere | vort | Acc |
  |---|---|---|---|---|---|
  | pretrained, flips, seeds 0/1/2 (mean ± std) | 0.9960 ± 0.0005 | 0.9965 ± 0.0001 | 0.9933 ± 0.0007 | 0.9983 ± 0.0006 | 0.968 ± 0.003 |
  | pretrained + rot90, seed 0 | 0.9954 | 0.9962 | 0.9924 | 0.9976 | 0.966 |

  rot90 lands just under the lowest flips seed (0.9955), so it doesn't help; it may cost a little, which fits the horizontal-ellipse orientation, but one seed can't show that. **Final setup: pretrained ResNet-18, flips only, seeds 0/1/2.** Best epochs were 22–25, as expected with OneCycle annealing to the end.

## Step 5: evaluation (on the test set, once) (done, `notebooks/03_evaluation.ipynb`)
- **Test macro AUC 0.9950 ± 0.0002** (no 0.9958, sphere 0.9912, vort 0.9981; acc 0.963), 3 seeds. Baselines on test: 0.586 (pixels), 0.587 (radial).
- Errors: 94% involve sphere (387 of 413 over 3 seeds); sphere→no is the largest (139); no↔vort only 26.
- One-vs-rest ROC curve per class on one plot. Per-class AUC + macro AUC.
- Confusion matrix + accuracy.
- 3 seeds → report mean ± std. One run is not a result.

## Step 6: failure analysis (skipped: DeepLense is the backup proposal; the confusion matrix covers the main point)
- Show the most confidently wrong test images per class pair.
- Is the error mostly sphere↔vort? Is it the faint or off-centre ones? One paragraph about what the model can't see.

## Step 7: write-up (README) (done)
- Strategy and why, a results table (baseline vs model, mean ± std AUC), ROC plot, failure examples, the command to reproduce.
- Keep it to one page. Reviewers read dozens of these.

## Out of scope for now
- Vision transformers, ensembles, hyperparameter sweeps. Add them only if the Step 6 analysis points to a specific gap.
- The specific test for your chosen project idea: do it after this one.
