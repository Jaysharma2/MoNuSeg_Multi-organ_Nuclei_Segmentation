"""U-Net used in ``MoNuSeg.ipynb`` (cells 23-24), plus checkpoint helpers.

The default configuration is faithful to the notebook: features [16, 32, 64, 128], a
256-channel bottleneck, 'same' 3x3 convolutions **without bias and without BatchNorm**
(the notebook's comment says "bias=False for batch norm" but no BatchNorm layer exists),
ConvTranspose2d up-sampling and a 1x1 output convolution: 1,939,633 parameters. This is
the architecture of the committed checkpoint ``model/my_checkpoint_98_44.pth.tar``.

``batchnorm=True`` inserts ``BatchNorm2d`` after every 3x3 convolution (as in the tutorial
the notebook's code structure follows) and is *not* checkpoint-compatible with the original.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PARAMS_NOTEBOOK = 1_939_633


class DoubleConv(nn.Module):
    """(3x3 conv -> [BN] -> ReLU) x 2, 'same' padding, conv bias disabled (as in the notebook)."""

    def __init__(self, in_channels: int, out_channels: int, batchnorm: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)]
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)]
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """Compact U-Net returning **logits** (apply ``sigmoid`` for probabilities)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: Sequence[int] = (16, 32, 64, 128),
        batchnorm: bool = False,
    ) -> None:
        super().__init__()
        features = list(features)
        self.batchnorm = batchnorm
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.ups = nn.ModuleList()
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, batchnorm)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature, batchnorm))
            in_channels = feature
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature, batchnorm))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skips[idx // 2]
            if x.shape[2:] != skip.shape[2:]:  # only for inputs not divisible by 16
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = self.ups[idx + 1](torch.cat((skip, x), dim=1))
        return self.final_conv(x)


UNET = UNet  # name used in the notebook


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def resolve_device(device: str = "auto") -> torch.device:
    """'auto' -> CUDA if available, else CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def save_checkpoint(path: str | Path, model: nn.Module, optimizer=None, **meta: Any) -> None:
    """Save ``{"format": "monuseg-v1", "state_dict", "optimizer", **meta}``; meta must be plain
    Python types so that :func:`load_checkpoint` can use ``torch.load(weights_only=True)``."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {"format": "monuseg-v1", "state_dict": model.state_dict(), **meta}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[UNet, dict[str, Any]]:
    """Load a checkpoint written by this package or by the original notebook.

    Notebook checkpoints (``{"state_dict", "optimizer"}``, e.g. ``model/my_checkpoint_98_44.pth.tar``)
    are loaded into the faithful architecture. Uses ``weights_only=True`` (no arbitrary pickles).
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"{path}: not a checkpoint dict with a 'state_dict'")
    config = ckpt.get("config") or {}
    model = UNet(batchnorm=bool(config.get("batchnorm", False)))
    model.load_state_dict(ckpt["state_dict"])
    meta = {k: v for k, v in ckpt.items() if k not in ("state_dict", "optimizer")}
    meta.setdefault("format", "notebook-legacy")
    return model, meta
