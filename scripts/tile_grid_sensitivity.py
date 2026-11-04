"""Pooled Dice of the 49 interior tiles of the notebook's 124-px tile grid (cells 21/52), with the grid
shifted by a few pixels. A model that generalises should be almost insensitive to the shift; a large drop
on one image means the model has seen exactly those patches.

    python scripts/tile_grid_sensitivity.py --split MoNuSeg-Test-Data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from monuseg.dataset import list_names, load_sample, to_model_input
from monuseg.model import load_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="model/my_checkpoint_98_44.pth.tar")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", default="MoNuSeg-Test-Data")
    ap.add_argument("--offsets", default="0,2,8,62")
    a = ap.parse_args()
    offsets = [int(o) for o in a.offsets.split(",")]
    model, _ = load_checkpoint(a.checkpoint)
    model.eval()
    split_dir = Path(a.data_root) / a.split
    print("image " + " ".join(f"offset{o}" for o in offsets))
    for name in list_names(split_dir):
        s = load_sample(split_dir, name)
        x = to_model_input(s.image)
        dice = []
        for o in offsets:
            starts = [min(i * 124 + o, s.mask.shape[0] - 128) for i in range(7)]
            coords = [(r, c) for r in starts for c in starts]
            with torch.no_grad():
                p = (model(torch.stack([x[:, r : r + 128, c : c + 128] for r, c in coords]))[:, 0] > 0).numpy()
            g = np.stack([s.mask[r : r + 128, c : c + 128] for r, c in coords])
            dice.append(2 * (p & g).sum() / (p.sum() + g.sum()))
        print(name, " ".join(f"{d:.4f}" for d in dice))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
