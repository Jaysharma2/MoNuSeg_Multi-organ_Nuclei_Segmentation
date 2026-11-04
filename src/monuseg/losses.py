"""Training loss of the notebook (cell 30): ``r * soft-Dice loss + (1 - r) * (1 - MS-SSIM)``.

* Soft Dice is computed over the whole batch (all pixels flattened), ``smooth = 1``.
* MS-SSIM (torchmetrics, 5 scales, 11-px Gaussian window) needs images larger than 160 px,
  so probabilities and targets are bilinearly resized from 128x128 to 200x200 first, as in the
  notebook. MS-SSIM is always evaluated in float32 (it is fragile in float16).
* ``loss_ratio``: the notebook *code* uses 0.6 (cell 32); its *markdown* (cell 36) says equal
  weights (0.5). The default here is the executed code value; pass ``--loss-ratio 0.5`` for the
  markdown variant and ``1.0`` for the pure-Dice run described in cell 36.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    p = prob.reshape(-1)
    t = target.reshape(-1)
    inter = (p * t).sum()
    return 1 - (2.0 * inter + smooth) / (p.sum() + t.sum() + smooth)


def ms_ssim(prob: torch.Tensor, target: torch.Tensor, size: int = 200) -> torch.Tensor:
    from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

    p = F.interpolate(prob.float(), size=(size, size), mode="bilinear", align_corners=False)
    t = F.interpolate(target.float(), size=(size, size), mode="bilinear", align_corners=False)
    return multiscale_structural_similarity_index_measure(p, t, data_range=1.0)


class DiceMSSSIMLoss(nn.Module):
    def __init__(self, loss_ratio: float = 0.6, smooth: float = 1.0, ssim_size: int = 200) -> None:
        super().__init__()
        if not 0.0 <= loss_ratio <= 1.0:
            raise ValueError("loss_ratio must be in [0, 1]")
        self.loss_ratio = loss_ratio
        self.smooth = smooth
        self.ssim_size = ssim_size

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == logits.dim() - 1:
            targets = targets.unsqueeze(1)
        prob = torch.sigmoid(logits.float())
        targets = targets.float()
        loss = self.loss_ratio * soft_dice_loss(prob, targets, self.smooth)
        if self.loss_ratio < 1.0:
            loss = loss + (1.0 - self.loss_ratio) * (1.0 - ms_ssim(prob, targets, self.ssim_size))
        return loss
