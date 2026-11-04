"""End-to-end pipeline on a tiny synthetic MoNuSeg-like data root (no real data, CPU, seconds)."""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from monuseg.cli import main


def make_fake_root(root: Path, n_train=5, n_test=2, size=160, seed=0):
    rng = np.random.default_rng(seed)
    for split, n in [("MoNuSeg-Training-Data", n_train), ("MoNuSeg-Test-Data", n_test)]:
        for sub in ["Tissue-Images", "Binary-Mask", "Color-Mask"]:
            (root / split / sub).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            name = f"TCGA-{split[8:10]}-{i:04d}-01Z-00-DX1"
            colour = np.zeros((size, size, 3), np.uint8)
            yy, xx = np.mgrid[:size, :size]
            for _ in range(12):
                cy, cx, r = rng.integers(10, size - 10), rng.integers(10, size - 10), rng.integers(4, 9)
                colour[(yy - cy) ** 2 + (xx - cx) ** 2 < r**2] = rng.integers(1, 256, 3)
            fg = colour.any(axis=2)
            img = np.where(fg[..., None], [90, 40, 140], [230, 180, 210]).astype(np.uint8)
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(root / split / "Tissue-Images" / f"{name}.png")
            Image.fromarray((fg * 255).astype(np.uint8)).save(root / split / "Binary-Mask" / f"{name}.png")
            Image.fromarray(colour).save(root / split / "Color-Mask" / f"{name}.png")


def test_train_then_evaluate_once_on_test(tmp_path, capsys):
    root = tmp_path / "data"
    make_fake_root(root)
    run = tmp_path / "run"
    assert main(["split", "--data-root", str(root), "--out", str(tmp_path / "split.json")]) == 0
    split = json.loads((tmp_path / "split.json").read_text())
    assert len(split["val"]) == 1 and len(split["train"]) == 4
    split_file = str(tmp_path / "split.json")
    # protocol check: training must not need (or read) the test images at all
    hidden = tmp_path / "hidden_test"
    shutil.move(root / "MoNuSeg-Test-Data", hidden)
    args = "train --epochs 2 --batch-size 2 --patches-per-image 1 --device cpu".split()
    rc = main(args + ["--data-root", str(root), "--out-dir", str(run), "--split-file", split_file])
    assert rc == 0
    shutil.move(hidden, root / "MoNuSeg-Test-Data")
    hist = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [1, 2]
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    assert json.loads((run / "split.json").read_text())["val"] == split["val"]
    out = tmp_path / "eval"
    ckpt = ["--checkpoint", str(run / "best.pt"), "--data-root", str(root), "--device", "cpu"]
    assert main(["evaluate", *ckpt, "--out-dir", str(out)]) == 0
    res = json.loads((out / "metrics.json").read_text())
    assert res["meta"]["n_images"] == 2 and res["meta"]["split"] == "test"
    for k in ["dice", "iou", "precision", "recall", "specificity", "aji", "pq", "baseline_accuracy"]:
        assert k in res["summary"]
    assert (out / "per_image.csv").read_text().count("\n") == 3
    # validation re-evaluation from the names recorded in the checkpoint
    assert main(["evaluate", *ckpt, "--split", "val", "--no-instances"]) == 0
    first = res["per_image"][0]["image"]
    assert main(["evaluate", *ckpt, "--no-instances", "--exclude", first, "--out-dir", str(tmp_path / "e2")]) == 0
    res2 = json.loads((tmp_path / "e2" / "metrics.json").read_text())
    assert res2["meta"]["n_images"] == 1 and res2["meta"]["excluded"] == [first]


def test_audit_notebook_metrics_cli(capsys):
    repo = Path(__file__).resolve().parents[1]
    data = repo / "data"
    assert main(["audit-notebook-metrics", "--data-root", str(data) if data.exists() else ""]) == 0
    text = capsys.readouterr().out
    assert "TP 176,009  FP 41,386  FN 25,489  TN 757,116" in text
