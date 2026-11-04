"""Instance separation by marker-controlled watershed (notebook cells 48 and 63).

The notebook called ``peak_local_max(D, indices=False, ...)``; the ``indices`` argument was
deprecated in scikit-image 0.20 and later removed. Here the peak *coordinates* are converted
to a boolean marker image explicitly, which works on old and new scikit-image versions.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def peak_mask(score: np.ndarray, foreground: np.ndarray, min_distance: int, exclude_border: bool = False) -> np.ndarray:
    """Boolean image with True at local maxima of ``score`` inside ``foreground``
    (replacement for ``peak_local_max(..., indices=False)``)."""
    fg = np.asarray(foreground).astype(bool)
    coords = peak_local_max(
        np.asarray(score, dtype=np.float64),
        min_distance=min_distance,
        labels=fg.astype(np.int32),
        exclude_border=exclude_border,
    )
    out = np.zeros(fg.shape, dtype=bool)
    if len(coords):
        out[tuple(coords.T)] = True
    return out


def watershed_instances(
    score: np.ndarray,
    foreground: np.ndarray,
    min_distance: int = 12,
    exclude_border: bool = False,
    fill_unseeded: bool = True,
) -> np.ndarray:
    """Split a binary foreground into instances.

    ``score`` is high inside nuclei (the notebook used the raw logit map for predictions and the
    Euclidean distance transform for ground truth). Peaks closer than ``min_distance`` are
    suppressed; 8-connected peak groups form one marker; ``watershed(-score, markers,
    mask=foreground)`` floods from the markers.

    Differences from the notebook (documented defaults): ``exclude_border=False`` (the old default
    ``True`` drops peaks within ``min_distance`` of the image edge, so border nuclei could vanish)
    and ``fill_unseeded=True`` (foreground components that received no marker become their own
    instance instead of being silently dropped).
    """
    fg = np.asarray(foreground).astype(bool)
    markers, _ = ndi.label(peak_mask(score, fg, min_distance, exclude_border), structure=np.ones((3, 3)))
    labels = watershed(-np.asarray(score, dtype=np.float64), markers, mask=fg)
    if fill_unseeded:
        missing = fg & (labels == 0)
        if missing.any():
            extra, n_extra = ndi.label(missing, structure=np.ones((3, 3)))
            labels = np.where(extra > 0, extra + labels.max(), labels)
    return labels.astype(np.int32)


def distance_watershed(foreground: np.ndarray, min_distance: int = 11) -> np.ndarray:
    """The notebook's way of deriving "ground-truth" instances from a binary mask (cell 64).
    Kept for comparison only: real GT instances come from the Color-Mask
    (:func:`monuseg.dataset.color_mask_to_instances`)."""
    fg = np.asarray(foreground).astype(bool)
    return watershed_instances(ndi.distance_transform_edt(fg), fg, min_distance=min_distance)
