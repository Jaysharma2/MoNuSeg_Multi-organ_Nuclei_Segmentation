"""Pixel-level and object-level segmentation metrics.

Pixel counts are computed on boolean masks and accumulated as Python ints (int64),
so they cannot overflow. The original notebook (``MoNuSeg.ipynb`` cells 59-61) added
``uint8`` arrays, where ``1 + 255`` wraps to ``0``; :func:`notebook_uint8_counts`
re-implements that buggy code verbatim so the regression tests can demonstrate it.

Conventions
-----------
* Any non-zero value in a mask is foreground (works for {0,1}, {0,255}, bool, float).
* A ratio whose denominator is zero is *undefined* and returned as ``nan``
  (e.g. precision when nothing is predicted). Aggregation uses ``nanmean``/``nanstd``
  and reports how many images contributed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

NAN = float("nan")


# --------------------------------------------------------------------------- pixel level
@dataclass(frozen=True)
class Confusion:
    """Binary confusion matrix (pixel counts)."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def to_bool(mask: np.ndarray) -> np.ndarray:
    """Return a boolean foreground mask (non-zero == foreground)."""
    return np.asarray(mask) != 0


def confusion_counts(pred: np.ndarray, gt: np.ndarray) -> Confusion:
    """Overflow-safe confusion matrix of two binary masks of identical shape.

    Raises ``AssertionError`` if the invariant ``TP + FP + FN + TN == gt.size`` is violated
    (the check is explicit, so it also runs under ``python -O``).
    """
    p = to_bool(pred)
    g = to_bool(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred {p.shape} vs gt {g.shape}")
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(np.count_nonzero(~p & ~g))
    cm = Confusion(tp=tp, fp=fp, fn=fn, tn=tn)
    if cm.total != g.size:
        raise AssertionError(f"confusion matrix sums to {cm.total}, expected {g.size} pixels")
    return cm


def _ratio(num: float, den: float) -> float:
    return num / den if den else NAN


def pixel_metrics(cm: Confusion) -> dict[str, float]:
    """Dice (=F1), IoU (Jaccard), precision, recall (sensitivity), specificity, accuracy."""
    tp, fp, fn, tn = cm.tp, cm.fp, cm.fn, cm.tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "accuracy": _ratio(tp + tn, cm.total),
    }


def all_background_baseline(gt: np.ndarray) -> dict[str, float]:
    """Metrics of a trivial predictor that labels every pixel as background."""
    g = to_bool(gt)
    return pixel_metrics(confusion_counts(np.zeros_like(g), g))


# --------------------------------------------------------------- legacy notebook formulas
def notebook_uint8_counts(mask_pred: np.ndarray, mask_gt: np.ndarray) -> dict[str, int]:
    """Verbatim copy of notebook cell 59 (**buggy**, kept only to document the bug).

    ``mask_gt`` is the ``uint8`` {0, 255} mask from ``cv.imread(path, 0)`` and ``mask_pred``
    is ``np.ones_like(mask_gt)`` filled with {0, 1}. Because ``uint8 + uint8`` wraps modulo 256,
    a TP pixel (1 + 255) is counted as TN and an FP pixel (1 + (255 - 0)) is counted as FN.
    """
    true_pos = np.sum(mask_pred * mask_gt == 255)
    true_neg = np.sum(mask_pred + mask_gt == 0)
    false_pos = np.sum(mask_pred * (255 - mask_gt) == 255)
    false_neg = np.sum(mask_pred + (255 - mask_gt) == 0)
    return {"tp": int(true_pos), "tn": int(true_neg), "fp": int(false_pos), "fn": int(false_neg)}


def correct_notebook_printout(tp: int, printed_tn: int, fp: int, printed_fn: int, n_pixels: int) -> Confusion:
    """Recover the true confusion matrix from counts printed by the buggy cell 59.

    Under uint8 wrap-around the printed "TN" equals TN + TP and the printed "FN" equals FN + FP,
    while the printed TP and FP are correct. Hence TN = printed_TN - TP and FN = printed_FN - FP.
    """
    cm = Confusion(tp=tp, fp=fp, fn=printed_fn - fp, tn=printed_tn - tp)
    if min(cm.tp, cm.fp, cm.fn, cm.tn) < 0 or cm.total != n_pixels:
        raise AssertionError(f"reconstructed counts {cm} do not sum to {n_pixels}")
    return cm


# --------------------------------------------------------------------------- object level
@dataclass(frozen=True)
class _Pairwise:
    inter: np.ndarray  # (n_gt, n_pred) intersection areas
    gt_area: np.ndarray  # (n_gt,)
    pred_area: np.ndarray  # (n_pred,)

    @property
    def union(self) -> np.ndarray:
        return self.gt_area[:, None] + self.pred_area[None, :] - self.inter

    @property
    def iou(self) -> np.ndarray:
        union = self.union
        return np.divide(self.inter, union, out=np.zeros_like(self.inter, dtype=np.float64), where=union > 0)


def _pairwise(gt_labels: np.ndarray, pred_labels: np.ndarray) -> _Pairwise:
    """Intersection table between all GT and predicted instances (label 0 = background).

    Labels need not be consecutive. Cost is O(#pixels + n_gt * n_pred).
    """
    g = np.asarray(gt_labels)
    p = np.asarray(pred_labels)
    if g.shape != p.shape:
        raise ValueError(f"shape mismatch: gt {g.shape} vs pred {p.shape}")
    gu, gi = np.unique(g.ravel(), return_inverse=True)
    pu, pi = np.unique(p.ravel(), return_inverse=True)
    joint = np.bincount(gi.astype(np.int64) * len(pu) + pi, minlength=len(gu) * len(pu)).reshape(len(gu), len(pu))
    gt_area = joint.sum(axis=1)
    pred_area = joint.sum(axis=0)
    g_keep = gu != 0
    p_keep = pu != 0
    return _Pairwise(
        inter=joint[np.ix_(g_keep, p_keep)].astype(np.int64),
        gt_area=gt_area[g_keep].astype(np.int64),
        pred_area=pred_area[p_keep].astype(np.int64),
    )


def aggregated_jaccard_index(gt_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Aggregated Jaccard Index (Kumar et al., IEEE TMI 2017), the MoNuSeg challenge metric.

    For every GT nucleus the predicted nucleus with the highest IoU is selected; the
    intersections and unions of these pairs are summed (a prediction may be selected by several
    GT nuclei). GT nuclei that overlap no prediction add their area to the union, and every
    prediction that was never selected adds its area to the union. This follows the widely
    used ``get_fast_aji`` implementation of HoVer-Net (Graham et al., 2019).

    Returns ``nan`` if both label maps are empty.
    """
    pw = _pairwise(gt_labels, pred_labels)
    n_gt, n_pred = pw.inter.shape
    if n_gt == 0 and n_pred == 0:
        return NAN
    if n_gt == 0 or n_pred == 0:
        return 0.0
    iou = pw.iou
    best = iou.argmax(axis=1)
    rows = np.arange(n_gt)
    matched = iou[rows, best] > 0
    inter_sum = int(pw.inter[rows[matched], best[matched]].sum())
    union_sum = int(pw.union[rows[matched], best[matched]].sum())
    union_sum += int(pw.gt_area[~matched].sum())
    used = np.zeros(n_pred, dtype=bool)
    used[best[matched]] = True
    union_sum += int(pw.pred_area[~used].sum())
    return inter_sum / union_sum


def panoptic_quality(gt_labels: np.ndarray, pred_labels: np.ndarray, iou_threshold: float = 0.5) -> dict[str, float]:
    """Panoptic Quality PQ = DQ x SQ (Kirillov et al., CVPR 2019) for a single "nucleus" class.

    A GT/prediction pair is a true positive if IoU > ``iou_threshold``. For thresholds >= 0.5
    the matching is unique by construction; for lower thresholds a maximum-IoU one-to-one
    assignment (Hungarian algorithm) is used. DQ is the object-level F1 score, SQ the mean IoU
    of matched pairs. Returns ``nan`` scores if both label maps are empty.
    """
    pw = _pairwise(gt_labels, pred_labels)
    n_gt, n_pred = pw.inter.shape
    iou = pw.iou
    if n_gt and n_pred:
        if iou_threshold >= 0.5:
            gi, pj = np.nonzero(iou > iou_threshold)
        else:
            gi, pj = linear_sum_assignment(-iou)
            keep = iou[gi, pj] > iou_threshold
            gi, pj = gi[keep], pj[keep]
        matched_iou = iou[gi, pj]
    else:
        matched_iou = np.zeros(0)
    tp = int(matched_iou.size)
    fp = n_pred - tp
    fn = n_gt - tp
    den = tp + 0.5 * fp + 0.5 * fn
    dq = tp / den if den else NAN
    sq = float(matched_iou.mean()) if tp else (NAN if den == 0 else 0.0)
    pq = dq * sq if den else NAN
    return {"pq": pq, "dq": dq, "sq": sq, "tp": tp, "fp": fp, "fn": fn, "n_gt": n_gt, "n_pred": n_pred}


def count_instances(labels: np.ndarray) -> int:
    u = np.unique(np.asarray(labels))
    return int(np.count_nonzero(u))


# ----------------------------------------------------------------------------- reporting
def summarize(rows: Iterable[Mapping[str, float]], keys: Iterable[str]) -> dict[str, dict[str, float]]:
    """Mean, sample standard deviation (ddof=1), min, max and count per metric, ignoring NaNs."""
    rows = list(rows)
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows if k in r], dtype=np.float64)
        finite = vals[~np.isnan(vals)]
        n = int(finite.size)
        out[k] = {
            "mean": float(finite.mean()) if n else NAN,
            "std": float(finite.std(ddof=1)) if n > 1 else NAN,
            "min": float(finite.min()) if n else NAN,
            "max": float(finite.max()) if n else NAN,
            "n": n,
        }
    return out


def fmt_mean_std(stats: Mapping[str, float], digits: int = 3) -> str:
    mean, std = stats["mean"], stats["std"]
    if math.isnan(mean):
        return "n/a"
    if math.isnan(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
