import math

import numpy as np
import pytest

from monuseg import metrics as M

# Notebook cell 59 output for TCGA-2Z-A9J9-01A-01-TS1 (1000 x 1000 pixels)
PRINTED = {"tp": 176_009, "tn": 933_125, "fp": 41_386, "fn": 66_875}
CORRECT = M.Confusion(tp=176_009, fp=41_386, fn=25_489, tn=757_116)


def notebook_style_masks(cm: M.Confusion, shape=(1000, 1000)):
    """uint8 masks exactly like the notebook: pred in {0,1} (np.ones_like(mask_gt)), gt in {0,255}."""
    n = shape[0] * shape[1]
    assert cm.total == n
    pred = np.zeros(n, np.uint8)
    gt = np.zeros(n, np.uint8)
    i = 0
    for p, g, k in [(1, 255, cm.tp), (1, 0, cm.fp), (0, 255, cm.fn), (0, 0, cm.tn)]:
        pred[i : i + k], gt[i : i + k] = p, g
        i += k
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    return pred[perm].reshape(shape), gt[perm].reshape(shape)


def test_uint8_overflow_reproduced_on_four_pixels():
    pred = np.array([1, 1, 0, 0], np.uint8)  # TP, FP, FN, TN
    gt = np.array([255, 0, 255, 0], np.uint8)
    legacy = M.notebook_uint8_counts(pred, gt)
    assert legacy == {"tp": 1, "tn": 2, "fp": 1, "fn": 2}  # TP counted as TN, FP counted as FN
    assert sum(legacy.values()) == 6 != pred.size
    assert M.confusion_counts(pred, gt) == M.Confusion(tp=1, fp=1, fn=1, tn=1)


def test_legacy_formulas_print_exactly_the_notebook_numbers_and_new_code_fixes_them():
    pred, gt = notebook_style_masks(CORRECT)
    assert M.notebook_uint8_counts(pred, gt) == PRINTED  # the bug reproduces cell 59 bit for bit
    cm = M.confusion_counts(pred, gt)
    assert cm == CORRECT
    assert cm.total == gt.size == 1_000_000


def test_reconstruct_from_printout_algebra():
    cm = M.correct_notebook_printout(PRINTED["tp"], PRINTED["tn"], PRINTED["fp"], PRINTED["fn"], 1_000_000)
    assert sum(PRINTED.values()) == 1_217_395
    assert cm.tn == 933_125 - 176_009 == 757_116
    assert cm.fn == 66_875 - 41_386 == 25_489
    assert cm == CORRECT


def test_corrected_metrics_values():
    m = M.pixel_metrics(CORRECT)
    assert round(m["dice"], 3) == 0.840
    assert round(m["iou"], 3) == 0.725
    assert round(m["precision"], 3) == 0.810
    assert round(m["recall"], 3) == 0.874
    assert round(m["specificity"], 3) == 0.948
    assert round(100 * m["accuracy"], 2) == 93.31
    # Dice/IoU identity D = 2J / (1 + J)
    assert m["dice"] == pytest.approx(2 * m["iou"] / (1 + m["iou"]))
    # the buggy notebook values: cell-60 "dice" 0.765 and the printed "recall" 0.725 (= IoU)
    assert round(2 * PRINTED["tp"] / (2 * PRINTED["tp"] + PRINTED["fn"] + PRINTED["fp"]), 3) == 0.765
    assert PRINTED["tp"] / (PRINTED["fn"] + PRINTED["tp"]) == pytest.approx(m["iou"])


def test_all_background_baseline():
    _, gt = notebook_style_masks(CORRECT)
    b = M.all_background_baseline(gt)
    assert round(100 * b["accuracy"], 2) == 79.85
    assert b["dice"] == 0.0 and b["recall"] == 0.0 and b["specificity"] == 1.0
    assert math.isnan(b["precision"])  # nothing predicted -> undefined


def test_confusion_accepts_any_encoding_and_checks_shape():
    a = np.array([[0, 1], [1, 0]])
    assert M.confusion_counts(a.astype(bool), a * 255) == M.Confusion(tp=2, fp=0, fn=0, tn=2)
    assert M.confusion_counts(a.astype(np.float32), a) == M.Confusion(tp=2, fp=0, fn=0, tn=2)
    with pytest.raises(ValueError):
        M.confusion_counts(np.zeros((2, 2)), np.zeros((2, 3)))


def test_large_mask_no_overflow():
    # 70,000 x 1,000 = 7e7 foreground pixels: far beyond uint8/uint16 and safe in int64
    gt = np.ones((70_000, 1_000), dtype=np.uint8)
    cm = M.confusion_counts(gt, gt)
    assert cm.tp == 70_000_000 and cm.total == gt.size


def test_empty_masks_are_undefined_not_zero():
    z = np.zeros((4, 4), bool)
    m = M.pixel_metrics(M.confusion_counts(z, z))
    assert math.isnan(m["dice"]) and math.isnan(m["iou"]) and m["accuracy"] == 1.0


# ------------------------------------------------------------------ instance metrics
def squares(shape, boxes):
    lab = np.zeros(shape, np.int32)
    for i, (r0, r1, c0, c1) in enumerate(boxes, start=1):
        lab[r0:r1, c0:c1] = i
    return lab


def test_perfect_instances():
    gt = squares((40, 40), [(0, 10, 0, 10), (20, 30, 20, 30)])
    assert M.aggregated_jaccard_index(gt, gt) == 1.0
    pq = M.panoptic_quality(gt, gt)
    assert pq["pq"] == 1.0 and pq["dq"] == 1.0 and pq["sq"] == 1.0 and pq["tp"] == 2


def test_merge_of_two_touching_nuclei_is_free_for_dice_but_not_for_aji_pq():
    gt = squares((20, 30), [(0, 10, 0, 10), (0, 10, 10, 20)])  # two touching 10x10 nuclei
    pred = (gt > 0).astype(np.int32)  # one merged 10x20 blob
    assert M.pixel_metrics(M.confusion_counts(pred, gt))["dice"] == 1.0
    assert M.aggregated_jaccard_index(gt, pred) == pytest.approx(200 / 400)  # each GT: |G|=100, |G u P|=200
    pq = M.panoptic_quality(gt, pred)  # IoU = 0.5 is not > 0.5 -> no match
    assert (pq["tp"], pq["fp"], pq["fn"], pq["pq"]) == (0, 1, 2, 0.0)


def test_shifted_nucleus():
    gt = squares((20, 20), [(0, 10, 0, 10)])
    pred = squares((20, 20), [(0, 10, 2, 12)])  # intersection 80, union 120
    assert M.aggregated_jaccard_index(gt, pred) == pytest.approx(80 / 120)
    pq = M.panoptic_quality(gt, pred)
    assert pq["tp"] == 1 and pq["sq"] == pytest.approx(2 / 3) and pq["pq"] == pytest.approx(2 / 3)


def test_false_positive_and_missed_nucleus():
    gt = squares((30, 30), [(0, 10, 0, 10)])
    pred = squares((30, 30), [(0, 10, 0, 10), (20, 25, 20, 25)])  # extra 25-px FP
    assert M.aggregated_jaccard_index(gt, pred) == pytest.approx(100 / 125)
    pq = M.panoptic_quality(gt, pred)
    assert pq["dq"] == pytest.approx(1 / 1.5) and pq["pq"] == pytest.approx(2 / 3)

    gt2 = squares((30, 30), [(0, 10, 0, 10), (20, 30, 20, 30)])
    pred2 = squares((30, 30), [(0, 10, 0, 10)])  # second GT missed
    assert M.aggregated_jaccard_index(gt2, pred2) == pytest.approx(100 / 200)
    assert M.panoptic_quality(gt2, pred2)["fn"] == 1


def test_label_values_do_not_matter():
    gt = squares((30, 30), [(0, 10, 0, 10), (12, 20, 12, 25)])
    pred = squares((30, 30), [(1, 10, 0, 9), (12, 21, 13, 25)])
    relabelled = np.select([pred == 1, pred == 2], [907, 3], 0)
    assert M.aggregated_jaccard_index(gt, pred) == pytest.approx(M.aggregated_jaccard_index(gt * 5, relabelled))
    assert M.panoptic_quality(gt, pred)["pq"] == pytest.approx(M.panoptic_quality(gt * 5, relabelled)["pq"])


def test_empty_cases():
    z = np.zeros((10, 10), np.int32)
    gt = squares((10, 10), [(0, 5, 0, 5)])
    assert M.aggregated_jaccard_index(gt, z) == 0.0
    assert M.panoptic_quality(gt, z)["pq"] == 0.0
    assert math.isnan(M.aggregated_jaccard_index(z, z))
    assert math.isnan(M.panoptic_quality(z, z)["pq"])


def test_low_threshold_uses_one_to_one_matching():
    gt = squares((20, 30), [(0, 10, 0, 10), (0, 10, 10, 20)])
    pred = (gt > 0).astype(np.int32)
    pq = M.panoptic_quality(gt, pred, iou_threshold=0.3)  # one prediction may match only one GT
    assert (pq["tp"], pq["fp"], pq["fn"]) == (1, 0, 1)


def test_summarize_mean_std_ignores_nan():
    rows = [{"dice": 0.8}, {"dice": 0.6}, {"dice": float("nan")}]
    s = M.summarize(rows, ["dice"])["dice"]
    assert s["n"] == 2 and s["mean"] == pytest.approx(0.7) and s["std"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    assert M.fmt_mean_std(s, 2) == "0.70 ± 0.14"
