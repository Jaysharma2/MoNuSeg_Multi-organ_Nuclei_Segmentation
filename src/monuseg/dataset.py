"""MoNuSeg file discovery, image/mask/instance loading, image-level splits and patch datasets.

Expected layout (as committed under ``data/``)::

    <data-root>/MoNuSeg-Training-Data/{Tissue-Images,Binary-Mask,Color-Mask}/<name>.png   (30 images)
    <data-root>/MoNuSeg-Test-Data/{Tissue-Images,Binary-Mask,Color-Mask}/<name>.png       (14 images)

Normalisation is defined once, in :func:`to_model_input`, and used by both the training
dataset and the tiled inference (the notebook trained on ``/255`` inputs via
``A.Normalize(mean=0, std=1, max_pixel_value=255)`` but fed raw 0-255 floats at inference).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.utils.data import Dataset

TRAIN_DIR = "MoNuSeg-Training-Data"
TEST_DIR = "MoNuSeg-Test-Data"
IMAGE_SUBDIR = "Tissue-Images"
BINARY_SUBDIR = "Binary-Mask"
COLOR_SUBDIR = "Color-Mask"


# ------------------------------------------------------------------------------- loading
def list_names(split_dir: str | Path) -> list[str]:
    """Sorted image stems that have an image, a binary mask and a colour mask."""
    split_dir = Path(split_dir)
    names = []
    for p in sorted((split_dir / IMAGE_SUBDIR).glob("*.png")):
        if (split_dir / BINARY_SUBDIR / p.name).exists():
            names.append(p.stem)
    if not names:
        raise FileNotFoundError(f"no images with masks under {split_dir}")
    return names


def load_image(path: str | Path) -> np.ndarray:
    """RGB image as ``uint8`` array (H, W, 3)."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_binary_mask(path: str | Path) -> np.ndarray:
    """Binary nucleus mask as ``bool`` array (H, W); any non-zero grey value is foreground."""
    return np.array(Image.open(path).convert("L")) > 0


def to_model_input(image: np.ndarray, legacy_unscaled: bool = False) -> torch.Tensor:
    """HWC ``uint8`` RGB image -> CHW ``float32`` tensor in [0, 1].

    Identical to the notebook's training transform ``A.Normalize(mean=0, std=1,
    max_pixel_value=255)`` + ``ToTensorV2``. ``legacy_unscaled=True`` reproduces the notebook's
    *inference* path (cells 41/52/53), which skipped the division and fed 0-255 values.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got {image.shape}")
    x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
    return x if legacy_unscaled else x / 255.0


# ----------------------------------------------------------------------- instance masks
def _rgb_codes(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int64)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


@dataclass
class InstanceStats:
    n_colours: int
    n_instances: int
    n_split_colours: int  # colours that contained >1 sizeable connected component (colour collisions)
    n_small_instances: int  # instances smaller than min_split_size pixels
    binary_agreement: float | None = None  # fraction of pixels where instance fg == binary mask


def color_mask_to_instances(rgb: np.ndarray, min_split_size: int = 30) -> tuple[np.ndarray, InstanceStats]:
    """Convert a MoNuSeg ``Color-Mask`` PNG (one random colour per nucleus, black background)
    into an ``int32`` instance label map (0 = background, 1..N = nuclei).

    Each distinct non-black colour is one nucleus, with one correction: if a colour occurs as
    several 8-connected components and at least two of them have ``>= min_split_size`` pixels,
    the colour was reused for different nuclei (a colour collision) and each sizeable component
    becomes its own instance; smaller fragments of that colour join the largest component.
    Small fragments of an otherwise single nucleus (e.g. 1-pixel remnants where an overlapping
    polygon was drawn on top) stay with their nucleus.
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected HxWx3 colour mask, got {rgb.shape}")
    codes = _rgb_codes(rgb[..., :3])
    colours, inverse = np.unique(codes.ravel(), return_inverse=True)
    inverse = inverse.reshape(codes.shape)
    labels = np.zeros(codes.shape, dtype=np.int32)
    structure = np.ones((3, 3), dtype=bool)
    next_id = 1
    n_split = 0
    objects = ndi.find_objects(inverse + 1)  # bounding boxes per colour index (index 0 may be black)
    for ci, colour in enumerate(colours):
        if colour == 0:
            continue
        sl = objects[ci]
        region = inverse[sl] == ci
        cc, k = ndi.label(region, structure=structure)
        target = labels[sl]
        if k <= 1:
            target[region] = next_id
            next_id += 1
            continue
        sizes = np.bincount(cc.ravel())[1:]
        big = np.nonzero(sizes >= min_split_size)[0] + 1
        if len(big) <= 1:
            target[region] = next_id
            next_id += 1
            continue
        n_split += 1
        largest = int(np.argmax(sizes)) + 1
        ids = {}
        for comp in big:
            ids[int(comp)] = next_id
            next_id += 1
        for comp in range(1, k + 1):
            target[cc == comp] = ids.get(comp, ids[largest])
    areas = np.bincount(labels.ravel())[1:]
    stats = InstanceStats(
        n_colours=int(np.count_nonzero(colours)),
        n_instances=int(next_id - 1),
        n_split_colours=n_split,
        n_small_instances=int(np.count_nonzero(areas < min_split_size)),
    )
    return labels, stats


def load_instance_mask(path: str | Path, min_split_size: int = 30) -> tuple[np.ndarray, InstanceStats]:
    return color_mask_to_instances(np.array(Image.open(path).convert("RGB")), min_split_size=min_split_size)


@dataclass
class Sample:
    name: str
    image: np.ndarray  # uint8 HxWx3 RGB
    mask: np.ndarray  # bool HxW
    instances: np.ndarray | None = None  # int32 HxW


def load_sample(split_dir: str | Path, name: str, with_instances: bool = False) -> Sample:
    split_dir = Path(split_dir)
    image = load_image(split_dir / IMAGE_SUBDIR / f"{name}.png")
    mask = load_binary_mask(split_dir / BINARY_SUBDIR / f"{name}.png")
    inst = None
    if with_instances:
        inst, _ = load_instance_mask(split_dir / COLOR_SUBDIR / f"{name}.png")
    return Sample(name=name, image=image, mask=mask, instances=inst)


# --------------------------------------------------------------------------------- splits
def patient_id(name: str) -> str:
    """TCGA barcode prefix ``TCGA-<site>-<participant>`` (one patient)."""
    parts = name.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else name


@dataclass
class Split:
    train: list[str]
    val: list[str]
    seed: int
    val_fraction: float
    group_by: str = "patient (TCGA-<site>-<participant>)"

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> Split:
        return cls(**json.loads(Path(path).read_text()))


def make_split(names: Sequence[str], val_fraction: float = 0.2, seed: int = 0) -> Split:
    """Deterministic image-level train/validation split of the *training* images.

    Images are grouped by TCGA patient so that no patient appears on both sides (in the
    committed data every training image is a different patient, so this equals an image split).
    The MoNuSeg test images must never be passed here.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    groups: dict[str, list[str]] = {}
    for n in sorted(names):
        groups.setdefault(patient_id(n), []).append(n)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(val_fraction * len(keys)))
    val_keys = set(keys[:n_val])
    val = sorted(n for k in val_keys for n in groups[k])
    train = sorted(n for k in keys if k not in val_keys for n in groups[k])
    return Split(train=train, val=val, seed=seed, val_fraction=val_fraction)


# ------------------------------------------------------------------------- augmentation
def train_augmentation(patch_size: int = 128, seed: int | None = None):
    """The notebook's training augmentation (cell 32), re-expressed for albumentations 2.x.

    albumentations 2.x changed several defaults; the parameters below pin the 1.x defaults the
    notebook relied on (Rotate border_mode=BORDER_REFLECT_101; GaussNoise var_limit=(10, 50) on
    the 0-255 scale, i.e. std 3.2-7.1 = 0.0124-0.0277 of 255; ColorJitter 0.2 for all four
    factors). Normalisation is *not* part of this pipeline; it is applied by
    :func:`to_model_input` so that training and inference share one code path.
    """
    import albumentations as A
    import cv2

    return A.Compose(
        [
            A.RandomRotate90(p=1.0),
            A.Rotate(limit=35, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0), A.Transpose(p=1.0)], p=0.5),
            A.RandomCrop(height=patch_size, width=patch_size),
            A.GaussNoise(std_range=(0.0124, 0.0277), p=0.15),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=0.15),
        ],
        seed=seed,
    )


def random_crop(
    image: np.ndarray, mask: np.ndarray, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape
    r = int(rng.integers(0, h - size + 1))
    c = int(rng.integers(0, w - size + 1))
    return image[r : r + size, c : c + size], mask[r : r + size, c : c + size]


class PatchDataset(Dataset):
    """Random training patches, augmented **on the fly** (the notebook pre-computed a fixed set of
    16 augmentations per image once, so every epoch saw the same patches).

    ``len(ds) == n_images * patches_per_image``; item ``i`` is drawn from image
    ``i // patches_per_image``. Returns ``(x, y)`` with ``x`` float32 (3, P, P) in [0, 1] and
    ``y`` float32 (P, P) in {0, 1}.
    """

    def __init__(
        self,
        images: Sequence[np.ndarray],
        masks: Sequence[np.ndarray],
        patches_per_image: int = 64,
        patch_size: int = 128,
        augment: Callable | None = None,
        seed: int = 0,
    ) -> None:
        if len(images) != len(masks) or not images:
            raise ValueError("need the same, non-zero number of images and masks")
        self.images = list(images)
        self.masks = [np.asarray(m).astype(np.uint8) for m in masks]
        self.patches_per_image = patches_per_image
        self.patch_size = patch_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = index // self.patches_per_image
        image, mask = self.images[k], self.masks[k]
        if self.augment is not None:
            out = self.augment(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        else:
            image, mask = random_crop(image, mask, self.patch_size, self.rng)
        if image.shape[:2] != (self.patch_size, self.patch_size):
            raise ValueError(f"augmentation returned {image.shape[:2]}, expected {self.patch_size}")
        x = to_model_input(np.ascontiguousarray(image))
        y = torch.from_numpy(np.ascontiguousarray(mask)).float()
        return x, y


def seed_worker(worker_id: int) -> None:
    """``DataLoader(worker_init_fn=...)``: give every worker (and every epoch) its own random stream.

    Each worker receives a copy of the dataset, including the seeded albumentations pipeline and
    NumPy generator; without reseeding all workers would replay identical "random" patches, and
    non-persistent workers would replay them again every epoch. ``torch`` assigns each worker a
    distinct seed derived from the loader's generator, which changes from epoch to epoch.
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    seed = int(info.seed % 2**32)
    ds = info.dataset
    if hasattr(ds, "rng"):
        ds.rng = np.random.default_rng(seed)
    if getattr(ds, "augment", None) is not None and hasattr(ds.augment, "set_random_seed"):
        ds.augment.set_random_seed(seed)
