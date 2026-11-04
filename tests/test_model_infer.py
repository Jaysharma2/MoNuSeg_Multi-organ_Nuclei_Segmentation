from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from monuseg.infer import blend_weights, predict_logits, predict_tiled, tile_starts
from monuseg.model import N_PARAMS_NOTEBOOK, UNet, count_parameters, load_checkpoint, save_checkpoint

REPO = Path(__file__).resolve().parents[1]
LEGACY_CKPT = REPO / "model" / "my_checkpoint_98_44.pth.tar"


def test_parameter_count_matches_notebook():
    assert count_parameters(UNet()) == N_PARAMS_NOTEBOOK == 1_939_633


def test_doubleconv_is_bias_free_without_batchnorm_by_default():
    m = UNet()
    convs3 = [mod for mod in m.modules() if isinstance(mod, nn.Conv2d) and mod.kernel_size == (3, 3)]
    assert len(convs3) == 18 and all(c.bias is None for c in convs3)
    assert not any(isinstance(mod, nn.BatchNorm2d) for mod in m.modules())


def test_batchnorm_option():
    m = UNet(batchnorm=True)
    n_bn = sum(isinstance(mod, nn.BatchNorm2d) for mod in m.modules())
    assert n_bn == 18
    # 9 DoubleConvs with out-channels 16+32+64+128+256+128+64+32+16 = 736, 2 BN x (weight+bias) each
    assert count_parameters(m) == N_PARAMS_NOTEBOOK + 4 * 736


@pytest.mark.parametrize("size", [128, 100])
def test_forward_shape(size):
    m = UNet().eval()
    with torch.no_grad():
        y = m(torch.randn(2, 3, size, size))
    assert y.shape == (2, 1, size, size)


def test_checkpoint_roundtrip(tmp_path):
    m = UNet()
    save_checkpoint(tmp_path / "c.pt", m, epoch=3, config={"batchnorm": False})
    m2, meta = load_checkpoint(tmp_path / "c.pt")
    assert meta["epoch"] == 3 and meta["format"] == "monuseg-v1"
    for a, b in zip(m.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(not LEGACY_CKPT.exists(), reason="committed notebook checkpoint not present")
def test_committed_notebook_checkpoint_loads_into_faithful_architecture():
    m, meta = load_checkpoint(LEGACY_CKPT)
    assert meta["format"] == "notebook-legacy"
    assert count_parameters(m) == N_PARAMS_NOTEBOOK


# ------------------------------------------------------------------------------- tiling
def test_tile_starts():
    assert tile_starts(1000, 128, 128) == [0, 128, 256, 384, 512, 640, 768, 872]
    assert tile_starts(1000, 128, 64)[-1] == 872
    assert tile_starts(128, 128, 64) == [0]
    assert tile_starts(100, 128, 64) == [0]


class Identity(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + 0 * self.dummy


class Constant(Identity):
    def forward(self, x):
        return torch.full_like(x[:, :1], 3.0)


@pytest.mark.parametrize("blend", ["gaussian", "mean"])
@pytest.mark.parametrize("overlap", [0, 32, 64, 100])
@pytest.mark.parametrize("hw", [(300, 257), (1000, 1000), (128, 128), (100, 90)])
def test_identity_model_tile_stitch_reproduces_input(blend, overlap, hw):
    x = torch.rand(3, *hw)
    y = predict_tiled(Identity(), x, tile=128, overlap=overlap, blend=blend, batch_size=7)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-5)


def test_constant_model_gives_constant_map():
    y = predict_tiled(Constant(), torch.rand(3, 333, 210), tile=128, overlap=48)
    assert torch.allclose(y, torch.full_like(y, 3.0))


def test_blend_weights_positive_and_peaked():
    w = blend_weights(128, "gaussian")
    assert w.min() > 0 and w[64, 64] == pytest.approx(w.max())


class RecordRange(Identity):
    seen_max = 0.0

    def forward(self, x):
        RecordRange.seen_max = max(RecordRange.seen_max, float(x.max()))
        return x[:, :1]


def test_inference_uses_training_normalisation():
    img = np.full((130, 140, 3), 255, np.uint8)
    RecordRange.seen_max = 0.0
    out = predict_logits(RecordRange(), img, overlap=32)
    assert RecordRange.seen_max == pytest.approx(1.0) and out.max() == pytest.approx(1.0)
    RecordRange.seen_max = 0.0
    predict_logits(RecordRange(), img, overlap=32, legacy_unscaled_input=True)
    assert RecordRange.seen_max == pytest.approx(255.0)


def test_device_argument_cpu():
    y = predict_tiled(Identity(), torch.rand(3, 130, 130), device="cpu")
    assert y.device.type == "cpu"
