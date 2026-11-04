"""Training with an image-level train/validation split of the 30 MoNuSeg *training* images.

Protocol (differs from the notebook, which validated on and selected checkpoints with the 14
*test* images):

1. :func:`monuseg.dataset.make_split` holds out ``val_fraction`` of the training images
   (deterministic, grouped by TCGA patient).
2. Each epoch: on-the-fly augmented random patches from the train images; then full-image tiled
   inference on the validation images; ``best.pt`` = highest mean validation Dice.
3. The test images are not read here at all. Evaluate ``best.pt`` on them once with
   ``monuseg evaluate --split test``.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import (
    TRAIN_DIR,
    PatchDataset,
    Split,
    list_names,
    load_sample,
    make_split,
    seed_worker,
    train_augmentation,
)
from .evaluate import EvalConfig, evaluate_split
from .losses import DiceMSSSIMLoss
from .model import UNet, count_parameters, resolve_device, save_checkpoint


@dataclass
class TrainConfig:
    data_root: str = "data"
    out_dir: str = "runs/train"
    epochs: int = 9  # notebook markdown (cell 36) and screenshot run; notebook code had 4 (resumed run)
    batch_size: int = 16
    lr: float = 1e-4
    loss_ratio: float = 0.6  # notebook code (cell 32); notebook markdown says 0.5
    patches_per_image: int = 64  # screenshot run "64 augmentations per image"; notebook code had 16
    patch_size: int = 128
    val_fraction: float = 0.2
    split_seed: int = 0
    split_file: str | None = None
    seed: int = 0
    batchnorm: bool = False
    amp: bool = False
    device: str = "auto"
    num_workers: int = 0
    max_train_images: int | None = None  # for smoke tests only
    max_val_images: int | None = None  # for smoke tests only
    val_overlap: int = 64
    instances_in_val: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler, use_amp: bool) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)  # loss (incl. MS-SSIM) always in float32
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * x.shape[0]
        n += x.shape[0]
    return total / max(n, 1)


def fit(cfg: TrainConfig, log=print) -> dict:
    seed_everything(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp and device.type == "cuda")
    if cfg.amp and not use_amp:
        log("AMP requested but CUDA is not available -> training in float32 (AMP only affects CUDA ops).")

    split_dir = Path(cfg.data_root) / TRAIN_DIR
    if cfg.split_file:
        split = Split.from_json(cfg.split_file)
    else:
        split = make_split(list_names(split_dir), cfg.val_fraction, cfg.split_seed)
    split.to_json(out / "split.json")
    train_names = split.train[: cfg.max_train_images] if cfg.max_train_images else split.train
    val_names = split.val[: cfg.max_val_images] if cfg.max_val_images else split.val
    log(f"device={device} amp={use_amp} | train images {len(train_names)} | val images {len(val_names)}")

    samples = [load_sample(split_dir, n) for n in train_names]
    ds = PatchDataset(
        [s.image for s in samples],
        [s.mask for s in samples],
        patches_per_image=cfg.patches_per_image,
        patch_size=cfg.patch_size,
        augment=train_augmentation(cfg.patch_size, seed=cfg.seed),
        seed=cfg.seed,
    )
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=g,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = UNet(batchnorm=cfg.batchnorm).to(device)
    log(f"model parameters: {count_parameters(model):,} (batchnorm={cfg.batchnorm})")
    loss_fn = DiceMSSSIMLoss(cfg.loss_ratio)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    eval_cfg = EvalConfig(overlap=cfg.val_overlap, instances=cfg.instances_in_val)
    config = asdict(cfg)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    history = []
    best = -1.0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loader, optimizer, loss_fn, device, scaler, use_amp)
        val = evaluate_split(model, split_dir, val_names, eval_cfg, device, log=lambda *_: None)
        val_dice = val["summary"]["dice"]["mean"]
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_dice_mean": val_dice,
            "val_dice_std": val["summary"]["dice"]["std"],
            "seconds": round(time.time() - t0, 1),
        }
        history.append(rec)
        log(json.dumps(rec))
        meta = {"epoch": epoch, "val_dice_mean": val_dice, "config": config, "val_images": list(val_names)}
        save_checkpoint(out / "last.pt", model, optimizer, **meta)
        if val_dice > best:
            best = val_dice
            save_checkpoint(out / "best.pt", model, optimizer, **meta)
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    summary = {"best_val_dice_mean": best, "epochs": cfg.epochs, "device": str(device), "amp": use_amp}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
