"""Re-run the notebook's full-image inference (cells 52/53) and metric cells (57-61) with a checkpoint.

Faithful to the notebook on purpose: 0-255 (unscaled) input, 128-px tiles, cell 52's 4-px
overlap combined by multiplication, cell 53's non-overlapping tiles with a shifted last tile, and
cell 59's uint8 formulas - printed next to the overflow-safe counts.

    python scripts/reproduce_notebook_inference.py --checkpoint model/my_checkpoint_98_44.pth.tar

Note: the notebook loaded ``my_checkpoint_98.pth.tar`` from Google Drive (cell 39); the repository
contains ``model/my_checkpoint_98_44.pth.tar``. Whether they are the same file is unknown.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from monuseg.dataset import TEST_DIR, load_image
from monuseg.metrics import confusion_counts, notebook_uint8_counts, pixel_metrics
from monuseg.model import load_checkpoint


def tile_pred(model, img, r, c, scale):
    x = torch.from_numpy(img[r : r + 128, c : c + 128].astype(np.float32).transpose(2, 0, 1) / scale)[None]
    with torch.no_grad():
        logit = model(x)[0, 0].numpy()
    return (logit > 0).astype(np.float32), logit  # sigmoid(logit) > 0.5


def stitch_cell52(model, img, mask_gt, scale):
    mask_pred = np.ones_like(mask_gt)
    for i1 in range(8):
        for i2 in range(8):
            r, c = i1 * 124 + (4 if i1 == 7 else 0), i2 * 124 + (4 if i2 == 7 else 0)
            m, _ = tile_pred(model, img, r, c, scale)
            mask_pred[r : r + 128, c : c + 128] = m * mask_pred[r : r + 128, c : c + 128]
    return mask_pred


def stitch_cell53(model, img, mask_gt, scale):
    mask_pred = np.ones_like(mask_gt)
    for i1 in range(8):
        for i2 in range(8):
            r, c = (872 if i1 == 7 else i1 * 128), (872 if i2 == 7 else i2 * 128)
            m, _ = tile_pred(model, img, r, c, scale)
            rr, cc = (24 if i1 == 7 else 0), (24 if i2 == 7 else 0)
            mask_pred[r + rr : r + 128, c + cc : c + 128] = m[rr:, cc:]
    return mask_pred


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="model/my_checkpoint_98_44.pth.tar")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--image", default="TCGA-2Z-A9J9-01A-01-TS1")
    a = ap.parse_args()
    model, _ = load_checkpoint(a.checkpoint)
    model.eval()
    d = Path(a.data_root) / TEST_DIR
    img = load_image(d / "Tissue-Images" / f"{a.image}.png")
    from PIL import Image

    mask_gt = np.array(Image.open(d / "Binary-Mask" / f"{a.image}.png").convert("L"))  # uint8 {0,255}
    print("notebook (cells 57-61, my_checkpoint_98): Dice 0.840; cell 59 TP 176009 TN 933125 FP 41386 FN 66875")
    for label, scale in [("0-255 input (notebook)", 1.0), ("/255 input (training parity)", 255.0)]:
        for name, fn in [("cell52", stitch_cell52), ("cell53", stitch_cell53)]:
            mask_pred = fn(model, img, mask_gt, scale)
            dice57 = 2 * np.sum(mask_pred * mask_gt == 255) / (np.sum(mask_pred == 1) + np.sum(mask_gt == 255))
            legacy = notebook_uint8_counts(mask_pred, mask_gt)
            cm = confusion_counts(mask_pred, mask_gt)
            m = pixel_metrics(cm)
            print(
                f"{label:30s} {name}: cell57 Dice {dice57:.4f} | cell59 {legacy} | int64 TP {cm.tp} FP {cm.fp} "
                f"FN {cm.fn} TN {cm.tn} -> Dice {m['dice']:.4f} IoU {m['iou']:.4f} P {m['precision']:.4f} "
                f"R {m['recall']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
