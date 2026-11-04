from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from monuseg.dataset import (
    PatchDataset,
    color_mask_to_instances,
    load_binary_mask,
    load_instance_mask,
    make_split,
    patient_id,
    to_model_input,
    train_augmentation,
)
from monuseg.losses import DiceMSSSIMLoss, soft_dice_loss
from monuseg.metrics import count_instances
from monuseg.postprocess import distance_watershed, peak_mask, watershed_instances

REPO = Path(__file__).resolve().parents[1]
TEST_IMG = "TCGA-2Z-A9J9-01A-01-TS1"


# ------------------------------------------------------------------------ colour masks
def test_color_mask_to_instances_synthetic():
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[0:10, 0:10] = (255, 0, 0)  # nucleus A
    rgb[0:10, 10:20] = (0, 255, 0)  # nucleus B touching A
    rgb[30:40, 30:40] = (0, 0, 255)  # colour collision: two separate nuclei, same colour
    rgb[50:60, 0:10] = (0, 0, 255)
    rgb[20:28, 50:58] = (9, 9, 9)  # nucleus C ...
    rgb[29, 59] = (9, 9, 9)  # ... with a 1-px fragment of the same colour (stays with C)
    labels, st = color_mask_to_instances(rgb, min_split_size=30)
    assert st.n_colours == 4 and st.n_instances == 5 and st.n_split_colours == 1
    assert count_instances(labels) == 5
    assert labels[0, 0] != labels[0, 15]  # touching nuclei stay separate (binary mask would merge them)
    assert labels[35, 35] != labels[55, 5]
    assert labels[29, 59] == labels[22, 52]
    assert ((labels > 0) == rgb.any(axis=2)).all()


@pytest.mark.skipif(not (REPO / "data").exists(), reason="data/ not present")
def test_committed_test_color_mask_matches_binary_mask():
    d = REPO / "data" / "MoNuSeg-Test-Data"
    labels, st = load_instance_mask(d / "Color-Mask" / f"{TEST_IMG}.png")
    binary = load_binary_mask(d / "Binary-Mask" / f"{TEST_IMG}.png")
    assert ((labels > 0) == binary).all()
    assert int(binary.sum()) == 201_498  # = TP + FN of the corrected notebook confusion matrix
    assert st.n_colours == 589 and st.n_split_colours == 1 and st.n_instances == 590


# ---------------------------------------------------------------------------- splits
def test_split_is_deterministic_disjoint_and_by_patient():
    names = [f"TCGA-{i:02d}-{1000 + i}-01Z-00-DX1" for i in range(30)] + ["TCGA-00-1000-01Z-00-DX2"]
    s1, s2 = make_split(names, 0.2, seed=0), make_split(list(reversed(names)), 0.2, seed=0)
    assert s1 == s2
    assert not set(s1.train) & set(s1.val) and sorted(s1.train + s1.val) == sorted(names)
    assert len({patient_id(n) for n in s1.val}) == 6  # 20 % of 30 patients
    pair = {"TCGA-00-1000-01Z-00-DX1", "TCGA-00-1000-01Z-00-DX2"}  # same patient, two slides
    for seed in range(10):
        s = make_split(names, 0.2, seed=seed)
        assert pair <= set(s.val) or pair <= set(s.train)
    assert make_split(names, 0.2, seed=1) != s1


# ------------------------------------------------------------------- dataset / input
def test_to_model_input_matches_albumentations_normalize():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    x = to_model_input(img)
    assert x.shape == (3, 16, 16) and x.dtype == torch.float32
    assert torch.allclose(x, torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0))


def test_patch_dataset_on_the_fly():
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 256, (200, 220, 3), dtype=np.uint8) for _ in range(2)]
    masks = [rng.random((200, 220)) > 0.7 for _ in range(2)]
    ds = PatchDataset(imgs, masks, patches_per_image=3, patch_size=128, augment=train_augmentation(128, seed=0))
    assert len(ds) == 6
    x, y = ds[4]
    assert x.shape == (3, 128, 128) and y.shape == (128, 128)
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert set(np.unique(y.numpy())) <= {0.0, 1.0}
    a, _ = ds[0]
    b, _ = ds[0]
    assert not torch.equal(a, b)  # a fresh random patch on every access


# ----------------------------------------------------------------------- watershed
def two_touching_discs(shape=(80, 120)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return ((yy - 40) ** 2 + (xx - 40) ** 2 < 20**2) | ((yy - 40) ** 2 + (xx - 75) ** 2 < 20**2)


def test_peak_mask_replaces_indices_false():
    fg = two_touching_discs()
    pk = peak_mask(ndi.distance_transform_edt(fg), fg, min_distance=10)
    assert pk.dtype == bool and pk.shape == fg.shape and 2 <= pk.sum() <= 4


def test_watershed_separates_touching_discs():
    fg = two_touching_discs()
    labels = distance_watershed(fg, min_distance=10)
    assert count_instances(labels) == 2
    assert ((labels > 0) == fg).all()


def test_fill_unseeded_keeps_components_without_markers():
    fg = np.zeros((40, 40), bool)
    fg[5:25, 5:25] = True
    fg[27:29, 27:29] = True  # tiny blob within min_distance of the big one's peak region
    score = ndi.distance_transform_edt(fg)
    kept = watershed_instances(score, fg, min_distance=15, fill_unseeded=True)
    assert ((kept > 0) == fg).all() and count_instances(kept) == 2


# ---------------------------------------------------------------------------- losses
def test_loss_near_zero_for_perfect_logits_and_has_gradients():
    t = torch.zeros(2, 1, 128, 128)
    t[:, :, 30:70, 40:90] = 1
    logits = (t * 2 - 1) * 30
    loss = DiceMSSSIMLoss(0.6)(logits, t.squeeze(1))
    assert float(loss) < 1e-2
    p = torch.zeros(2, 1, 128, 128, requires_grad=True)
    loss2 = DiceMSSSIMLoss(0.6)(p, t)
    loss2.backward()
    assert 0 < float(loss2.detach()) <= 1 and torch.isfinite(p.grad).all()


def test_loss_ratio_one_is_pure_dice():
    t = (torch.rand(1, 1, 64, 64) > 0.5).float()
    lg = torch.randn(1, 1, 64, 64)
    assert torch.allclose(DiceMSSSIMLoss(1.0)(lg, t), soft_dice_loss(torch.sigmoid(lg), t))
    with pytest.raises(ValueError):
        DiceMSSSIMLoss(1.5)


def test_dataloader_workers_draw_different_patches():
    from torch.utils.data import DataLoader

    from monuseg.dataset import seed_worker

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    mask = rng.random((300, 300)) > 0.7
    ds = PatchDataset([img, img], [mask, mask], patches_per_image=1, augment=train_augmentation(128, seed=0))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, worker_init_fn=seed_worker)
    (a, _), (b, _) = list(loader)  # item 0 -> worker 0, item 1 -> worker 1, both from the same image
    assert not torch.equal(a, b)  # without per-worker reseeding both workers replay the same random stream
