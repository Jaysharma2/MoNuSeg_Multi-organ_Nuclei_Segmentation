"""Command-line interface: ``monuseg <command> --help`` (or ``python -m monuseg``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import metrics as M
from .dataset import (
    COLOR_SUBDIR,
    TEST_DIR,
    TRAIN_DIR,
    Split,
    list_names,
    load_binary_mask,
    load_image,
    load_instance_mask,
    make_split,
)

# Counts printed by MoNuSeg.ipynb cell 59 for TCGA-2Z-A9J9-01A-01-TS1 (1000 x 1000 px).
NOTEBOOK_CELL59 = {"tp": 176_009, "tn": 933_125, "fp": 41_386, "fn": 66_875}


def _cmd_split(a) -> int:
    names = list_names(Path(a.data_root) / TRAIN_DIR)
    split = make_split(names, a.val_fraction, a.seed)
    split.to_json(a.out)
    test = set(list_names(Path(a.data_root) / TEST_DIR))
    assert not test & set(names), "train/test overlap"
    print(f"wrote {a.out}: {len(split.train)} train / {len(split.val)} val images (seed {a.seed})")
    return 0


def _cmd_train(a) -> int:
    from .train import TrainConfig, fit

    cfg = TrainConfig(
        data_root=a.data_root,
        out_dir=a.out_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        loss_ratio=a.loss_ratio,
        patches_per_image=a.patches_per_image,
        val_fraction=a.val_fraction,
        split_seed=a.split_seed,
        split_file=a.split_file,
        seed=a.seed,
        batchnorm=a.batchnorm,
        amp=a.amp,
        device=a.device,
        num_workers=a.num_workers,
        max_train_images=a.max_train_images,
        max_val_images=a.max_val_images,
        val_overlap=a.overlap,
    )
    print(json.dumps(fit(cfg), indent=2))
    return 0


def _cmd_evaluate(a) -> int:
    from .evaluate import EvalConfig, evaluate_split
    from .model import load_checkpoint, resolve_device

    device = resolve_device(a.device)
    model, meta = load_checkpoint(a.checkpoint, map_location=device)
    if a.split == "test":
        split_dir = Path(a.data_root) / TEST_DIR
        names = list_names(split_dir)
        print(
            "NOTE: evaluating on the MoNuSeg TEST images - use this once, for the final report, never for "
            "model selection.",
            file=sys.stderr,
        )
    else:
        split_dir = Path(a.data_root) / TRAIN_DIR
        names = Split.from_json(a.split_file).val if a.split_file else meta.get("val_images")
        if not names:
            raise SystemExit("--split val needs --split-file or a checkpoint that records its val_images")
    if a.exclude:
        unknown = set(a.exclude) - set(names)
        if unknown:
            raise SystemExit(f"--exclude: unknown image(s) {sorted(unknown)}")
        names = [n for n in names if n not in set(a.exclude)]
    if a.max_images:
        names = names[: a.max_images]
    cfg = EvalConfig(
        tile=a.tile,
        overlap=a.overlap,
        blend=a.blend,
        threshold=a.threshold,
        min_distance=a.min_distance,
        legacy_unscaled_input=a.legacy_unscaled_input,
        instances=not a.no_instances,
    )
    extra = {
        "checkpoint": str(a.checkpoint),
        "checkpoint_format": meta.get("format"),
        "split": a.split,
        "excluded": list(a.exclude),
        "device": str(device),
    }
    res = evaluate_split(model, split_dir, names, cfg, device, out_dir=a.out_dir, extra_meta=extra)
    s = res["summary"]
    print(f"\n{len(names)} images ({a.split}); mean ± sample std:")
    for k in ["dice", "iou", "precision", "recall", "specificity", "accuracy", "baseline_accuracy", "aji", "pq"]:
        if k in s:
            print(f"  {k:18s} {M.fmt_mean_std(s[k], 4)}")
    if a.out_dir:
        print(f"wrote {a.out_dir}/metrics.json and per_image.csv")
    return 0


def _cmd_predict(a) -> int:
    from PIL import Image

    from .infer import predict_logits
    from .model import load_checkpoint, resolve_device
    from .postprocess import watershed_instances

    device = resolve_device(a.device)
    model, _ = load_checkpoint(a.checkpoint, map_location=device)
    image = load_image(a.image)
    logits = predict_logits(
        model,
        image,
        tile=a.tile,
        overlap=a.overlap,
        blend=a.blend,
        device=device,
        legacy_unscaled_input=a.legacy_unscaled_input,
    )
    mask = logits > 0  # sigmoid(logit) > 0.5
    inst = watershed_instances(logits, mask, min_distance=a.min_distance)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{stem}_mask.png")
    np.save(out / f"{stem}_instances.npy", inst)
    np.save(out / f"{stem}_logits.npy", logits.astype(np.float32))
    print(f"{stem}: {int(mask.sum())} foreground px, {M.count_instances(inst)} instances -> {out}")
    return 0


def _cmd_inspect_masks(a) -> int:
    rows = []
    for split in (TRAIN_DIR, TEST_DIR):
        d = Path(a.data_root) / split
        for name in list_names(d):
            inst, st = load_instance_mask(d / COLOR_SUBDIR / f"{name}.png", min_split_size=a.min_split_size)
            binary = load_binary_mask(d / "Binary-Mask" / f"{name}.png")
            agree = float(((inst > 0) == binary).mean())
            rows.append(
                {
                    "split": split,
                    "image": name,
                    "colours": st.n_colours,
                    "instances": st.n_instances,
                    "split_colours": st.n_split_colours,
                    "small_instances": st.n_small_instances,
                    "binary_agreement": agree,
                }
            )
    print(f"{'split':22s} {'image':25s} {'colours':>7s} {'inst':>5s} {'split':>5s} {'small':>5s} {'agree':>8s}")
    for r in rows:
        print(
            f"{r['split']:22s} {r['image']:25s} {r['colours']:7d} {r['instances']:5d} {r['split_colours']:5d} "
            f"{r['small_instances']:5d} {r['binary_agreement']:8.5f}"
        )
    for split in (TRAIN_DIR, TEST_DIR):
        rs = [r for r in rows if r["split"] == split]
        print(
            f"{split}: {len(rs)} images, {sum(r['instances'] for r in rs)} instances, "
            f"min binary agreement {min(r['binary_agreement'] for r in rs):.5f}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2) + "\n")
    return 0


def _cmd_audit_notebook(a) -> int:
    c = NOTEBOOK_CELL59
    n = 1_000_000
    print("Notebook cell 59 printed (uint8 arithmetic):", c, "sum =", sum(c.values()), "for", n, "pixels")
    cm = M.correct_notebook_printout(c["tp"], c["tn"], c["fp"], c["fn"], n)
    print(f"printed 'TN' = TN + TP  ->  TN = {c['tn']:,} - {c['tp']:,} = {cm.tn:,}")
    print(f"printed 'FN' = FN + FP  ->  FN = {c['fn']:,} - {c['fp']:,} = {cm.fn:,}")
    print(f"corrected: TP {cm.tp:,}  FP {cm.fp:,}  FN {cm.fn:,}  TN {cm.tn:,}  (sum {cm.total:,})")
    pm = M.pixel_metrics(cm)
    base = M.pixel_metrics(M.Confusion(tp=0, fp=0, fn=cm.tp + cm.fn, tn=cm.fp + cm.tn))
    print(f"{'metric':12s} {'notebook':>9s} {'corrected':>9s} {'all-background':>14s}")
    printed = {"dice": "0.840/0.765", "precision": "0.810", "recall": "0.725", "accuracy": "0.9331"}
    for k in ["dice", "iou", "precision", "recall", "specificity", "accuracy"]:
        print(f"{k:12s} {printed.get(k, '-'):>9s} {pm[k]:9.4f} {base[k]:14.4f}")
    if a.data_root:
        gt = load_binary_mask(Path(a.data_root) / TEST_DIR / "Binary-Mask" / "TCGA-2Z-A9J9-01A-01-TS1.png")
        fg = int(gt.sum())
        print(
            f"cross-check with committed GT mask: foreground {fg:,} px (TP+FN = {cm.tp + cm.fn:,}), "
            f"background {gt.size - fg:,} px (FP+TN = {cm.fp + cm.tn:,})"
        )
        if fg != cm.tp + cm.fn:
            print("MISMATCH", file=sys.stderr)
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="monuseg", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_infer(sp):
        sp.add_argument("--device", default="auto", help="auto (CUDA if available), cpu, cuda, cuda:1 ...")
        sp.add_argument("--tile", type=int, default=128)
        sp.add_argument("--overlap", type=int, default=64, help="tile overlap in px (stride = tile - overlap)")
        sp.add_argument("--blend", choices=["gaussian", "mean"], default="gaussian")
        sp.add_argument("--min-distance", type=int, default=12, help="watershed peak distance (notebook: 12)")
        sp.add_argument(
            "--legacy-unscaled-input",
            action="store_true",
            help="feed raw 0-255 values like the notebook's inference cells (train/inference mismatch)",
        )

    s = sub.add_parser("split", help="write the deterministic train/val split of the training images")
    s.add_argument("--data-root", default="data")
    s.add_argument("--val-fraction", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="splits/train_val_seed0.json")
    s.set_defaults(func=_cmd_split)

    t = sub.add_parser("train", help="train with train/val split (never touches the test images)")
    t.add_argument("--data-root", default="data")
    t.add_argument("--out-dir", default="runs/train")
    t.add_argument("--epochs", type=int, default=9)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--loss-ratio", type=float, default=0.6, help="weight of soft-Dice vs (1 - MS-SSIM)")
    t.add_argument("--patches-per-image", type=int, default=64, help="random augmented patches per image per epoch")
    t.add_argument("--val-fraction", type=float, default=0.2)
    t.add_argument("--split-seed", type=int, default=0)
    t.add_argument("--split-file", default=None, help="use a saved split JSON (e.g. splits/train_val_seed0.json)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--batchnorm", action="store_true", help="add BatchNorm2d after each 3x3 conv (not the original)")
    t.add_argument("--amp", action="store_true", help="float16 autocast + GradScaler (CUDA only)")
    t.add_argument("--device", default="auto")
    t.add_argument("--num-workers", type=int, default=0)
    t.add_argument("--overlap", type=int, default=64, help="tile overlap for full-image validation")
    t.add_argument("--max-train-images", type=int, default=None, help="smoke tests only")
    t.add_argument("--max-val-images", type=int, default=None, help="smoke tests only")
    t.set_defaults(func=_cmd_train)

    e = sub.add_parser("evaluate", help="per-image + mean±std metrics on full images")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--data-root", default="data")
    e.add_argument("--split", choices=["test", "val"], default="test")
    e.add_argument("--split-file", default=None)
    e.add_argument("--out-dir", default=None)
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--no-instances", action="store_true", help="skip watershed/AJI/PQ")
    e.add_argument("--max-images", type=int, default=None)
    e.add_argument("--exclude", action="append", default=[], metavar="NAME", help="skip an image (repeatable)")
    common_infer(e)
    e.set_defaults(func=_cmd_evaluate)

    pr = sub.add_parser("predict", help="predict mask + instances for one image")
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--image", required=True)
    pr.add_argument("--out-dir", default="outputs")
    common_infer(pr)
    pr.set_defaults(func=_cmd_predict)

    im = sub.add_parser("inspect-masks", help="Color-Mask -> instance maps: counts and binary-mask agreement")
    im.add_argument("--data-root", default="data")
    im.add_argument("--min-split-size", type=int, default=30)
    im.add_argument("--json", default=None)
    im.set_defaults(func=_cmd_inspect_masks)

    au = sub.add_parser("audit-notebook-metrics", help="correct the notebook's uint8-overflow confusion matrix")
    au.add_argument("--data-root", default="data", help="cross-check against the committed GT mask ('' to skip)")
    au.set_defaults(func=_cmd_audit_notebook)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
