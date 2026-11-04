"""Full-image evaluation: per-image pixel and instance metrics, mean ± std, all-background baseline."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .dataset import load_sample
from .infer import predict_logits
from .metrics import (
    aggregated_jaccard_index,
    all_background_baseline,
    confusion_counts,
    count_instances,
    panoptic_quality,
    pixel_metrics,
    summarize,
)
from .postprocess import watershed_instances

PIXEL_KEYS = ["dice", "iou", "precision", "recall", "specificity", "accuracy"]
INSTANCE_KEYS = ["aji", "pq", "dq", "sq", "n_pred_instances", "n_gt_instances"]


@dataclass
class EvalConfig:
    tile: int = 128
    overlap: int = 64
    blend: str = "gaussian"
    threshold: float = 0.5
    min_distance: int = 12
    legacy_unscaled_input: bool = False
    instances: bool = True


def evaluate_image(model: torch.nn.Module, sample, cfg: EvalConfig, device) -> dict:
    logits = predict_logits(
        model,
        sample.image,
        tile=cfg.tile,
        overlap=cfg.overlap,
        blend=cfg.blend,
        device=device,
        legacy_unscaled_input=cfg.legacy_unscaled_input,
    )
    prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    pred = prob > cfg.threshold
    row: dict = {"image": sample.name}
    row.update(pixel_metrics(confusion_counts(pred, sample.mask)))
    base = all_background_baseline(sample.mask)
    row["baseline_accuracy"] = base["accuracy"]
    row["gt_foreground_fraction"] = float(sample.mask.mean())
    if cfg.instances and sample.instances is not None:
        pred_inst = watershed_instances(logits, pred, min_distance=cfg.min_distance)
        row["aji"] = aggregated_jaccard_index(sample.instances, pred_inst)
        pq = panoptic_quality(sample.instances, pred_inst)
        row.update({"pq": pq["pq"], "dq": pq["dq"], "sq": pq["sq"]})
        row["n_pred_instances"] = count_instances(pred_inst)
        row["n_gt_instances"] = count_instances(sample.instances)
    return row


def evaluate_split(
    model: torch.nn.Module,
    split_dir: str | Path,
    names: Sequence[str],
    cfg: EvalConfig,
    device,
    out_dir: str | Path | None = None,
    extra_meta: dict | None = None,
    log=print,
) -> dict:
    rows = []
    t0 = time.time()
    for i, name in enumerate(names):
        sample = load_sample(split_dir, name, with_instances=cfg.instances)
        row = evaluate_image(model, sample, cfg, device)
        rows.append(row)
        msg = f"[{i + 1}/{len(names)}] {name}: dice {row['dice']:.4f} iou {row['iou']:.4f}"
        if "aji" in row:
            msg += f" aji {row['aji']:.4f} pq {row['pq']:.4f} ({row['n_pred_instances']}/{row['n_gt_instances']} inst)"
        log(msg)
    keys = PIXEL_KEYS + ["baseline_accuracy"] + (INSTANCE_KEYS if cfg.instances else [])
    result = {
        "meta": {"eval_config": asdict(cfg), "n_images": len(rows), "seconds": round(time.time() - t0, 1)},
        "summary": summarize(rows, keys),
        "per_image": rows,
    }
    if extra_meta:
        result["meta"].update(extra_meta)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
        fields = list(rows[0].keys()) if rows else []
        with open(out / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return result
