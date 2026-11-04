# Multi-organ Nuclei Segmentation (MoNuSeg)

A compact U-Net (1.94 M parameters) that segments cell nuclei in 1000 × 1000 H&E tissue tiles of the
MoNuSeg 2018 dataset, followed by marker-controlled watershed to split touching nuclei into instances.
It started as a course project notebook (`MoNuSeg.ipynb`, kept unchanged with its saved outputs); the notebook
logic now also lives in a small, tested Python package (`src/monuseg/`) with a command-line interface.

Course: the original README said "CS725 (Foundation to machine learning)", while the notebook's Google Drive
paths say `EE610_monuseg`. **TODO(you):** state which course (or both) this was for.

**What this is NOT**

- Not a clinical or diagnostic tool, and not validated for any medical use.
- Not a state-of-the-art or leaderboard result. No official MoNuSeg challenge evaluation was run.
- No new trained model. Training was only smoke-tested here (2 epochs on 4 images, CPU) to check that the
  pipeline runs end to end. No Dice score in this README comes from a newly trained model.
- Not a clean held-out estimate for the committed checkpoint. The notebook monitored the test images during
  training, and the checkpoint seems to have seen patches of one test image (see [Results](#results)).

## Repository layout

| Path | Content |
|---|---|
| `MoNuSeg.ipynb` | Original Colab notebook, byte-identical with its saved outputs (Colab/Drive paths, clones a teammate's repo). Kept as a demo and historical record. |
| `src/monuseg/` | `dataset.py`, `model.py`, `losses.py`, `metrics.py`, `infer.py`, `postprocess.py`, `train.py`, `evaluate.py`, `cli.py` |
| `tests/` | 73 pytest tests on synthetic arrays; three of them also read committed files (test masks, the checkpoint) and skip if those are absent |
| `scripts/` | `reproduce_notebook_inference.py` (re-runs notebook cells 52/53 + 57–61 exactly as written: 0–255 input, uint8 formulas), `tile_grid_sensitivity.py` (memorisation check), `summarize_results.py` (README table) |
| `splits/train_val_seed0.json` | Deterministic 24/6 train/validation split of the 30 training images |
| `results/committed_checkpoint_98_44/` | `metrics.json` + `per_image.csv` from re-evaluating the committed checkpoint (see Results) |
| `data/` | MoNuSeg images, binary masks and colour (instance) masks: 30 training + 14 test, 1000 × 1000 PNG. Has its own licence (see [Licence](#licence)). |
| `model/my_checkpoint_98_44.pth.tar` | Committed notebook-era checkpoint (U-Net weights + Adam state, 23.3 MB). Origin unknown, see below. |
| `images/` | Architecture figure and saved training-log screenshots / prediction grids from the original runs |

## Quick start (CPU; tested with Python 3.14 on Linux/WSL)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
export NO_ALBUMENTATIONS_UPDATE=1        # stop albumentations from checking for updates over the network

pytest -q                                 # 73 tests; 5-60 s on CPU depending on load
ruff check . && ruff format --check .

monuseg audit-notebook-metrics            # corrected confusion matrix of the notebook (no model needed)
monuseg inspect-masks                     # Color-Mask -> instance maps, counts, agreement with binary masks
monuseg evaluate --checkpoint model/my_checkpoint_98_44.pth.tar --split test --out-dir runs/eval_committed
monuseg predict  --checkpoint model/my_checkpoint_98_44.pth.tar \
                 --image data/MoNuSeg-Test-Data/Tissue-Images/TCGA-2Z-A9J9-01A-01-TS1.png --out-dir outputs/
python scripts/reproduce_notebook_inference.py   # notebook-faithful inference + buggy vs fixed metrics

# training (validation = 6 held-out TRAINING images; the test images are never read)
monuseg train --split-file splits/train_val_seed0.json --out-dir runs/exp1            # defaults below
monuseg evaluate --checkpoint runs/exp1/best.pt --split test --out-dir runs/exp1/test  # run once, at the end
# smoke run actually executed here (shared CPU: ~80 s training + ~5 min test evaluation; not a result):
monuseg train --epochs 2 --max-train-images 4 --max-val-images 2 --patches-per-image 4 --batch-size 4 \
              --split-file splits/train_val_seed0.json --out-dir runs/smoke
```

All commands above were run while preparing this version, except the full-length `monuseg train ... runs/exp1`
and the evaluation of its checkpoint, which need a GPU or many CPU hours. The committed-checkpoint evaluation was
run with `--out-dir results/committed_checkpoint_98_44/...` instead of `runs/eval_committed`.
`--device auto` (default) uses CUDA when available. The CUDA and AMP paths were **not** tested here because
no GPU was available.

## Evaluation protocol

1. **Train/validation split by image.** `monuseg split` (or `train`) holds out 20 % of the 30 *training* images
   (seed 0, grouped by TCGA patient; every training image here is a different patient) → `splits/train_val_seed0.json`.
2. **Model selection on validation only.** Each epoch, full-image tiled inference on the 6 validation images;
   `best.pt` = highest mean validation Dice. `train` has no option to read the test directory.
3. **Test once.** `monuseg evaluate --split test` prints a warning and reports per-image metrics plus mean ± sample
   std (ddof = 1) over images.
4. **Metrics** (`src/monuseg/metrics.py`). Pixel level: TP/FP/FN/TN computed on boolean masks in int64, with the
   check TP+FP+FN+TN = number of pixels, and Dice, IoU, precision, recall, specificity and accuracy. Every row
   also has the all-background baseline accuracy. Object level: AJI (Kumar et al. 2017, the MoNuSeg metric) and
   PQ = DQ × SQ (IoU > 0.5 matching), computed against **ground-truth instances decoded from `Color-Mask`**.
   Ratios with a zero denominator are reported as NaN, not as 0.

The notebook did something different: it used the 14 test images as its validation set (random crops checked
every epoch) and chose the "best" checkpoint `my_checkpoint_98` while watching them (cells 32/34). It reported
full-image metrics for one test image only.

## Results

### 1. Historical notebook numbers (saved outputs, not re-run)

| What | Value | Where |
|---|---|---|
| Patch-level "validation" (random 128² crops of the **test** images), Dice + MS-SSIM run, 9 epochs × 120 batches, 64 aug/img | Dice 0.770, MS-SSIM 0.761, pixel acc 91.00 % | `images/Results/dice_ssim_train1_patch_16bs.jpg` (last epoch) |
| Same, Dice-only run | Dice 0.772, MS-SSIM 0.748, acc 90.61 % | `images/Results/dice_train1_patch_16bs.png.jpg` (last epoch) |
| Resumed run in the notebook (4 epochs, 16 aug/img, loss ratio 0.6) | Dice 0.773, MS-SSIM 0.720, acc 89.97 % | `MoNuSeg.ipynb` cell 35 |
| Full-image, one test image (TCGA-2Z-A9J9-01A-01-TS1), `my_checkpoint_98` | see the corrected table below | cells 57–61 |

The patch-level Dice is averaged over batches, and it was measured on the same test images that were used to
pick the checkpoint, so it is optimistic.

### 2. The uint8 overflow in notebook cells 59–61, corrected

`mask_gt` (from `cv.imread(..., 0)`) and `mask_pred` (`np.ones_like(mask_gt)`) are `uint8`, so `1 + 255` wraps
to `0`. The printed "TN" is really TN + TP and the printed "FN" is really FN + FP. The four printed counts add up
to 1,217,395 pixels for an image of 1,000,000 pixels. The printed TP and FP are correct, so
TN = 933,125 − 176,009 = 757,116 and FN = 66,875 − 41,386 = 25,489. As a cross-check, TP + FN = 201,498 is
exactly the number of foreground pixels in the committed GT mask. Command: `monuseg audit-notebook-metrics`.
Regression tests: `tests/test_metrics.py`. The verbatim cell-59 code, applied to masks with the corrected counts,
prints exactly the notebook's numbers.

| TCGA-2Z-A9J9-01A-01-TS1 | Notebook printed | Corrected | All-background baseline |
|---|---|---|---|
| TP / FP / FN / TN | 176,009 / 41,386 / 66,875 / 933,125 | 176,009 / 41,386 / 25,489 / 757,116 | 0 / 0 / 201,498 / 798,502 |
| Dice (= F1) | 0.840 (cell 57), 0.765 (cells 60–61) | **0.840** | 0.000 |
| IoU | – | 0.725 | 0.000 |
| Precision | 0.810 | 0.810 | undefined |
| Recall | 0.725 (this is the IoU) | **0.874** | 0.000 |
| Specificity | – | 0.948 | 1.000 |
| Pixel accuracy | 93.31 % | 93.31 % | 79.85 % |

These numbers were reconstructed from the printed counts. They were **not** recomputed from model predictions.
The committed checkpoint does not reproduce the notebook's masks (next section), and the notebook's own
`my_checkpoint_98.pth.tar` is not in the repository.

### 3. Re-evaluation of the committed checkpoint `model/my_checkpoint_98_44.pth.tar` (run here, CPU)

The notebook loads `my_checkpoint_98.pth.tar` from Google Drive. The repository instead contains
`my_checkpoint_98_44.pth.tar`. It loads into the notebook's architecture (1,939,633 parameters; its Adam state is
at step 3,240). However, its state-dict key order (`ups` before `downs`) differs from the notebook's class, so it
was saved from a different version of the code. **TODO(you):** say where `_98_44` comes from.

What re-running it shows:

- **It does not reproduce the notebook.** Notebook cells 52/53 run exactly as written on TCGA-2Z-A9J9
  (`scripts/reproduce_notebook_inference.py`) give TP 183,263 / FP 7,314 (cell-52 tiling) or TP 167,828 /
  FP 21,611 (cell-53 tiling), not 176,009 / 41,386.
- **It looks contaminated on TCGA-2Z-A9J9 (a test image).** Only on this image does the prediction quality
  depend strongly on the exact 124-px tile grid that notebook cells 21/52 used. The pooled Dice of 49 tiles is
  0.961 on that grid and falls to 0.945, 0.884 and 0.803 when the grid is shifted by 2, 8 and 62 px
  (`python scripts/tile_grid_sensitivity.py`). On each of the other 13 test images the Dice moves by at most
  0.021, up or down, and the mean over the 30 training images moves by at most 0.004. This pattern suggests the
  checkpoint was trained on exactly those test-image patches. It is strong evidence, not proof.
- Its selection already involved the test set (notebook protocol). So the numbers below describe this artefact.
  They are not an unbiased estimate of generalisation, and they were not used to choose anything.

Pipeline: full 1000² images, 128-px tiles with 64-px overlap and Gaussian blending, threshold 0.5, watershed on
the logit map (`min_distance` 12), AJI/PQ against Color-Mask instances. Mean ± sample std over images:

| Metric (mean ± std) | /255 input (training parity), 14 images | same, 13 images (excluding TCGA-2Z-A9J9) | 0–255 input (notebook), 14 images | same, 13 images |
|---|---|---|---|---|
| Dice | 0.776 ± 0.051 | 0.769 ± 0.046 | 0.756 ± 0.067 | 0.748 ± 0.062 |
| IoU | 0.636 ± 0.070 | 0.627 ± 0.062 | 0.612 ± 0.087 | 0.600 ± 0.080 |
| Precision | 0.829 ± 0.041 | 0.827 ± 0.042 | 0.853 ± 0.039 | 0.852 ± 0.040 |
| Recall | 0.736 ± 0.091 | 0.725 ± 0.085 | 0.687 ± 0.112 | 0.675 ± 0.105 |
| Specificity | 0.961 ± 0.019 | 0.961 ± 0.019 | 0.969 ± 0.016 | 0.970 ± 0.017 |
| Pixel accuracy | 0.917 ± 0.029 | 0.915 ± 0.029 | 0.914 ± 0.030 | 0.912 ± 0.030 |
| All-background accuracy | 0.802 ± 0.049 | 0.803 ± 0.051 | 0.802 ± 0.049 | 0.803 ± 0.051 |
| AJI | 0.573 ± 0.072 | 0.563 ± 0.063 | 0.558 ± 0.083 | 0.546 ± 0.074 |
| PQ | 0.533 ± 0.081 | 0.521 ± 0.071 | 0.514 ± 0.091 | 0.502 ± 0.082 |

Sources: `results/committed_checkpoint_98_44/test_fixed_pipeline/` and `.../test_legacy_unscaled_input/` (per-image
CSV + JSON). These were produced by `monuseg evaluate --checkpoint model/my_checkpoint_98_44.pth.tar --split test
[--legacy-unscaled-input] --out-dir ...`, and the table was printed by
`python scripts/summarize_results.py results/committed_checkpoint_98_44/*/metrics.json --exclude TCGA-2Z-A9J9-01A-01-TS1`.
The all-background row is the accuracy of predicting "no nucleus" everywhere. It shows that ~92 % pixel
accuracy is only ~11 points above a trivial predictor.

Changing the normalisation from the notebook's 0–255 inference input to the training normalisation (/255) was
decided on correctness grounds (train/inference parity). It was not chosen from these test numbers.

### 4. Smoke training run (not a result)

`monuseg train --epochs 2 --max-train-images 4 --max-val-images 2 --patches-per-image 4 --batch-size 4 --split-file
splits/train_val_seed0.json --out-dir runs/smoke` and then `monuseg evaluate --checkpoint runs/smoke/best.pt --split
test` ran end to end on CPU: training, then `best.pt` chosen on validation, then a test metrics JSON. The run was only
8 optimiser steps, so the model is effectively untrained and labels almost every pixel as nucleus. Its numbers only
show that the pipeline runs, and they are deliberately not reported.

## Configuration: notebook vs this code

| Setting | Notebook code | Notebook markdown / screenshots | Default here |
|---|---|---|---|
| Epochs | 4 (cell 34, resumed from a checkpoint) | 9 (cell 36, screenshots) | 9 (`--epochs`) |
| Augmented patches per image | 16, pre-computed once (cell 27) | 64 (cell 36, screenshots: 120 batches × 16) | 64 per epoch, re-drawn **on the fly** (`--patches-per-image`) |
| Loss | 0.6·Dice + 0.4·(1 − MS-SSIM) (cell 32) | "equal weights" 0.5 (cell 36) | 0.6 (`--loss-ratio`; **TODO(you):** which ratio produced the screenshots / checkpoint?) |
| Validation | 14 test images (random crops) | – | 6 held-out training images, full-image tiled |
| Inference input | raw 0–255 (cells 41/52/53) | – | /255 like training (`--legacy-unscaled-input` reproduces the notebook) |
| Device / AMP | no `.to(device)`; CPU tensors; autocast/GradScaler inactive | – | `--device auto` (CUDA if available); `--amp` effective on CUDA only, loss in float32 |
| Tiling | 4-px overlap with AND (cell 52) or shifted last tile (cell 53) | – | 64-px overlap, Gaussian-weighted blending (`--overlap`, `--blend`) |
| Watershed peaks | `peak_local_max(indices=False)` (removed in new scikit-image) | `min_distance` 6 "worked best" (cell 47) | coordinates → marker mask; `--min-distance 12` as in cell 63; border peaks kept; components without a marker kept |
| GT instances | watershed on the binary mask (cell 64): 562 on TCGA-2Z-A9J9 | – | decoded from `Color-Mask`: 589 colours → **590** instances (one colour reused for two nuclei) |
| Architecture | bias-free 3×3 convs and **no** BatchNorm (comment says "bias=False for batch norm") | – | unchanged by default (1,939,633 params); `--batchnorm` adds BatchNorm (1,942,577 params, not checkpoint-compatible) |
| Augmentation library | albumentations 1.x (Colab, version not recorded) | – | albumentations 2.x with the 1.x defaults pinned (Rotate reflect border, GaussNoise var 10–50, ColorJitter 0.2) |

## Ground-truth instances from `Color-Mask`

Each nucleus in `Color-Mask/*.png` has a random colour on a black background.
`dataset.color_mask_to_instances` maps each colour to an instance ID. When a colour appears as two or more
separate components of at least 30 px each, the same colour was reused for different nuclei, so the components
are split. Smaller fragments stay with their nucleus. `monuseg inspect-masks` checks all 44 masks: the foreground
matches `Binary-Mask` exactly (agreement 1.00000 on every image). Counts are 24,302 instances in the 30 training
images and 6,985 in the 14 test images. Some instances are under 30 px; most of these touch a neighbour and are
probably remnants of overlapping annotation polygons. These masks are a rendering of the original annotations
(XML polygons). The XML files are not in this repository, so counts may differ slightly from the official
annotation counts.

## Requirements

Python ≥ 3.10; `torch>=2.3`, `numpy>=1.24,<3`, `scipy>=1.10`, `scikit-image>=0.20`, `pillow>=10`,
`opencv-python-headless>=4.8`, `albumentations>=2.0,<3`, `torchmetrics>=1.0,<2` (MS-SSIM); dev: `pytest>=8`,
`ruff>=0.6`. Versions tested here: Python 3.14.4, torch 2.15.0+cpu, numpy 2.5.4, scipy 1.18.1, scikit-image
0.26.0, albumentations 2.0.8, torchmetrics 1.9.0, opencv-python-headless 5.0.0.93, pillow 13.0.0.
CI (`.github/workflows/ci.yml`, Python 3.10 and 3.12, CPU torch) runs ruff and pytest. CI was not run from here;
the same commands were run locally.

## Limitations

- Results for the committed checkpoint are contaminated: test-set monitoring, plus the likely exposure to
  TCGA-2Z-A9J9 patches described above. A clean number requires retraining with the protocol above and testing
  once (not done: no GPU here).
- 30 training images from 7 organs; no stain normalisation; no per-organ analysis (organ labels are not in the repo).
- Watershed seeds come from the logit map of a binary model. Touching nuclei are often merged or over-split.
  Boundary-aware targets (3-class, distance maps) would be better.
- MS-SSIM on binary masks resized from 128 to 200 px is an unusual loss term, kept for faithfulness.
- Large binary files (80 MB `data/`, 23 MB checkpoint) are stored in plain git. **TODO(you):** consider Git LFS or
  release assets for future additions. History was not rewritten.

## Credits and provenance

- **Code structure:** the notebook's utilities (`save_checkpoint`, `load_checkpoint`, `check_accuracy`,
  `save_predictions_as_imgs`), training loop with AMP and the `UNET`/`DoubleConv` classes follow Aladdin Persson's
  PyTorch U-Net tutorial ([Machine-Learning-Collection, `semantic_segmentation_unet`](https://github.com/aladdinpersson/Machine-Learning-Collection/tree/master/ML/Pytorch/image_segmentation/semantic_segmentation_unet)).
  That version has BatchNorm after each bias-free convolution, which explains the notebook's leftover
  "bias=False for batch norm" comment. The match was checked against the public files on 2026-11-04.
- **Teammate repository:** notebook cell 2 clones `UNet_segmentation` by GitHub user `prashantkhatri23`
  (https://github.com/prashantkhatri23/UNet_segmentation, which returned HTTP 404 on 2026-11-04 and may be private).
  The notebook's data paths (`/content/UNet_segmentation/data/...`) match this repository's `data/` layout.
  **TODO(you):** confirm the credit wording, and say what this teammate contributed (they/them) and what you wrote.
- Loss: the Dice-loss code follows the Kaggle "Loss Function Library - Keras & PyTorch" notebook (cited in cells 30 and 68).
  The augmentation set follows the albumentations Kaggle-salt example and IEEE Xplore document 8880654 (cited in cell 68).
- **Dataset:** MoNuSeg (https://monuseg.grand-challenge.org/). The challenge asks users to cite N. Kumar et al.,
  "A Multi-organ Nucleus Segmentation Challenge", IEEE TMI, and N. Kumar et al., "A Dataset and a Technique for
  Generalized Nuclear Segmentation for Computational Pathology", IEEE TMI 36(7):1550–1560, 2017.
- Metrics: AJI as in Kumar et al. 2017, following HoVer-Net's `get_fast_aji`. PQ as in Kirillov et al., CVPR 2019.

## Licence

The **code** in this repository is under the MIT licence (`LICENSE`). The **dataset** under `data/` is **not**
covered by the MIT licence. The MoNuSeg challenge data page says the data is released under
CC BY-NC-SA 4.0 (non-commercial, share-alike; checked 2026-11-04). **TODO(you):** confirm these terms apply to the
copies in `data/` and that redistributing them here is allowed. Also decide which terms apply to the trained
weights in `model/`, since they were trained on that data.
