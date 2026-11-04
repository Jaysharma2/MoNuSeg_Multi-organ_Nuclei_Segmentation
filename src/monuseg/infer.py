"""Whole-image inference by overlapping tiles with weighted blending.

The notebook (cells 52-53) tiled the 1000x1000 image into 128x128 patches with a 4-px overlap
combined by multiplication (logical AND, cell 52) or with no overlap except a shifted last
tile (cell 53). Tile borders see zero padding instead of real context, so predictions are
least reliable there. Here every pixel is predicted by several overlapping tiles and their
logits are averaged with a weight that is largest in the tile centre (Gaussian, as in
nnU-Net) or uniform (``blend="mean"``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import to_model_input


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets so that tiles of size ``tile`` cover ``[0, length)``; the last tile is
    shifted to end exactly at ``length``."""
    if stride <= 0:
        raise ValueError("stride must be positive")
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def blend_weights(tile: int, mode: str = "gaussian", sigma_scale: float = 0.125) -> np.ndarray:
    if mode == "mean":
        return np.ones((tile, tile), dtype=np.float32)
    if mode != "gaussian":
        raise ValueError(f"unknown blend mode {mode!r}")
    c = (tile - 1) / 2.0
    ax = np.arange(tile) - c
    sigma = tile * sigma_scale
    g = np.exp(-(ax**2) / (2 * sigma**2))
    w = np.outer(g, g)
    w /= w.max()
    return np.maximum(w, 1e-3).astype(np.float32)  # strictly positive: every covered pixel gets weight


@torch.no_grad()
def predict_tiled(
    model: nn.Module,
    x: torch.Tensor,
    tile: int = 128,
    overlap: int = 64,
    blend: str = "gaussian",
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Apply ``model`` to a (C, H, W) tensor tile by tile and stitch the outputs.

    Returns a (C_out, H, W) float32 CPU tensor. Images smaller than ``tile`` are reflect-padded.
    The model is put in ``eval()`` mode and moved to ``device`` (default: the model's device).
    """
    if x.dim() != 3:
        raise ValueError(f"expected (C, H, W), got {tuple(x.shape)}")
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be in [0, tile)")
    if device is None:
        p = next(model.parameters(), None)
        device = p.device if p is not None else torch.device("cpu")
    device = torch.device(device)
    model.eval().to(device)

    _, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        mode = "reflect" if ph < h and pw < w else "replicate"
        x = F.pad(x[None], (0, pw, 0, ph), mode=mode)[0]
    _, H, W = x.shape
    stride = tile - overlap
    coords = [(r, c) for r in tile_starts(H, tile, stride) for c in tile_starts(W, tile, stride)]
    weight = torch.from_numpy(blend_weights(tile, blend))
    acc = None
    norm = torch.zeros((H, W), dtype=torch.float32)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        batch = torch.stack([x[:, r : r + tile, c : c + tile] for r, c in chunk]).to(device)
        out = model(batch).float().cpu()
        if acc is None:
            acc = torch.zeros((out.shape[1], H, W), dtype=torch.float32)
        for (r, c), o in zip(chunk, out, strict=True):
            acc[:, r : r + tile, c : c + tile] += o * weight
            norm[r : r + tile, c : c + tile] += weight
    out = acc / norm
    return out[:, :h, :w].contiguous()


def predict_logits(
    model: nn.Module,
    image: np.ndarray,
    tile: int = 128,
    overlap: int = 64,
    blend: str = "gaussian",
    batch_size: int = 16,
    device: torch.device | str | None = None,
    legacy_unscaled_input: bool = False,
) -> np.ndarray:
    """Logit map (H, W) for an RGB ``uint8`` image, using the *training* normalisation
    (:func:`monuseg.dataset.to_model_input`) unless ``legacy_unscaled_input`` reproduces the
    notebook's 0-255 inference input."""
    x = to_model_input(image, legacy_unscaled=legacy_unscaled_input)
    return predict_tiled(model, x, tile, overlap, blend, batch_size, device)[0].numpy()
