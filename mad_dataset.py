"""Synthetic Multi-Attribute Digit (MAD) dataset built on MNIST + OpenCV.

Canonical 26 concepts across 6 attributes:
    - digit (10):          0..9
    - color (7):           red, green, blue, yellow, cyan, magenta, white
    - thickthinning (3):   thickening, thinning, nothickthinning
    - swelling (2):        swelling, noswelling
    - scaling (2):         scaling, noscaling
    - fracture (2):        fracture, nofracture

Transform order:
    thickthinning -> swelling -> scaling -> fracture -> resize (if img_size != 28) -> color

Partial captions consist of [digit] + 3 randomly sampled non-digit attributes,
permuted across positions 1..4 so every concept appears uniformly across text
positions and single-concept zero-shot prompts avoid positional OOD shift.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST


ATTRIBUTES: Dict[str, List[str]] = {
    "digit": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "color": ["red", "green", "blue", "yellow", "cyan", "magenta", "white"],
    "thickthinning": ["thickening", "thinning", "nothickthinning"],
    "swelling": ["swelling", "noswelling"],
    "scaling": ["scaling", "noscaling"],
    "fracture": ["fracture", "nofracture"],
}

ATTR_NAMES: List[str] = list(ATTRIBUTES.keys())
NON_DIGIT_ATTRS: List[str] = [a for a in ATTR_NAMES if a != "digit"]

CONCEPT_LIST: List[str] = []
ATTR_SLICES: Dict[str, Tuple[int, int]] = {}
for _attr_name in ATTR_NAMES:
    _start = len(CONCEPT_LIST)
    CONCEPT_LIST.extend(ATTRIBUTES[_attr_name])
    ATTR_SLICES[_attr_name] = (_start, len(CONCEPT_LIST))

CONCEPT_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(CONCEPT_LIST)}
NUM_CONCEPTS: int = len(CONCEPT_LIST)
assert NUM_CONCEPTS == 26, f"Expected 26 canonical concepts, got {NUM_CONCEPTS}"

COLOR_RGB: Dict[str, Tuple[float, float, float]] = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "white": (1.0, 1.0, 1.0),
}

_MORPH_KERNEL_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_GRID_Y, _GRID_X = np.mgrid[0:28, 0:28].astype(np.float32)


class MADTokenizer:
    """Fixed-vocabulary tokenizer for the 26 MAD concepts plus <BOS>/<EOS>."""

    BOS_ID: int = 26
    EOS_ID: int = 27
    vocab_size: int = 28
    max_len: int = 6

    def encode(self, concepts: List[str]) -> torch.Tensor:
        """Encode up to 4 concept strings as [BOS, c1, ..., cm, EOS, ...EOS]."""
        ids = [self.BOS_ID]
        for c in concepts[: self.max_len - 2]:
            ids.append(CONCEPT_TO_ID[c])
        ids.append(self.EOS_ID)
        while len(ids) < self.max_len:
            ids.append(self.EOS_ID)
        return torch.tensor(ids, dtype=torch.long)

    def encode_single_concept(self, concept: str) -> torch.Tensor:
        return self.encode([concept])

    def encode_all_concepts(self) -> torch.Tensor:
        """Return [26, 6] prompt token tensor for all 26 canonical concepts.

        For evaluation only — never used to initialize, freeze, or supervise W_D.
        """
        return torch.stack([self.encode([c]) for c in CONCEPT_LIST], dim=0)

    def decode(self, token_ids: torch.Tensor | List[int]) -> str:
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().tolist()
        else:
            ids = list(token_ids)
        words: List[str] = []
        for tid in ids:
            if tid == self.BOS_ID:
                continue
            if tid == self.EOS_ID:
                break
            if 0 <= tid < NUM_CONCEPTS:
                words.append(CONCEPT_LIST[tid])
        return " ".join(words)


def _foreground_centroid(img: np.ndarray, threshold: int = 60) -> Tuple[float, float]:
    ys, xs = np.nonzero(img > threshold)
    if len(ys) == 0:
        return 13.5, 13.5
    return float(ys.mean()), float(xs.mean())


def apply_mad_transforms(
    gray_img: np.ndarray,
    color_name: str,
    thick_name: str,
    swell_name: str,
    scale_name: str,
    fracture_name: str,
    rng: np.random.Generator,
    img_size: int = 28,
) -> np.ndarray:
    """Apply morphological, geometric, resize, and color transforms.

    Exact order:
        thickthinning -> swelling -> scaling -> fracture -> resize -> color
    Returns uint8 RGB array of shape (img_size, img_size, 3).
    """
    img = gray_img.copy()

    # 1. thickthinning (done at 2x resolution for cleaner strokes)
    if thick_name == "thinning":
        up = cv2.resize(img, (56, 56), interpolation=cv2.INTER_LINEAR)
        eroded = cv2.erode(up, _MORPH_KERNEL_3X3, iterations=1)
        if eroded.max() >= 25:
            img = cv2.resize(eroded, (28, 28), interpolation=cv2.INTER_AREA)
    elif thick_name == "thickening":
        up = cv2.resize(img, (56, 56), interpolation=cv2.INTER_LINEAR)
        dilated = cv2.dilate(up, _MORPH_KERNEL_3X3, iterations=2)
        img = cv2.resize(dilated, (28, 28), interpolation=cv2.INTER_AREA)
    elif thick_name != "nothickthinning":
        raise ValueError(f"Unknown thickthinning value: {thick_name!r}")

    # 2. swelling (radial outward bulge warp around foreground centroid + jitter)
    if swell_name == "swelling":
        cy, cx = _foreground_centroid(img)
        cy = float(np.clip(cy + rng.uniform(-1.5, 1.5), 6.0, 21.0))
        cx = float(np.clip(cx + rng.uniform(-1.5, 1.5), 6.0, 21.0))
        radius = 7.5
        strength = 2.5
        dx = _GRID_X - cx
        dy = _GRID_Y - cy
        r = np.sqrt(dx * dx + dy * dy)
        mask = (r > 1e-5) & (r < radius)
        scale = np.ones_like(r)
        scale[mask] = (r[mask] / radius) ** (strength - 1.0)
        map_x = (cx + dx * scale).astype(np.float32)
        map_y = (cy + dy * scale).astype(np.float32)
        warped = cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if warped.max() >= 25:
            img = warped
    elif swell_name != "noswelling":
        raise ValueError(f"Unknown swelling value: {swell_name!r}")

    # 3. scaling (16x16 centered on 28x28 canvas)
    if scale_name == "scaling":
        small = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        canvas[6:22, 6:22] = small
        img = canvas
    elif scale_name != "noscaling":
        raise ValueError(f"Unknown scaling value: {scale_name!r}")

    # 4. fracture (crisp black cut through foreground centroid)
    if fracture_name == "fracture":
        cy, cx = _foreground_centroid(img)
        angle = float(rng.uniform(0.0, math.pi))
        offset = float(rng.uniform(-2.0, 2.0))
        nx, ny = -math.sin(angle), math.cos(angle)
        ocx = cx + offset * nx
        ocy = cy + offset * ny
        dx = 14.0 * math.cos(angle)
        dy = 14.0 * math.sin(angle)
        pt1 = (int(round(ocx - dx)), int(round(ocy - dy)))
        pt2 = (int(round(ocx + dx)), int(round(ocy + dy)))
        cut = img.copy()
        cv2.line(cut, pt1, pt2, color=0, thickness=2)
        if cut.max() < 25:
            cut = img.copy()
            cv2.line(cut, pt1, pt2, color=0, thickness=1)
        if cut.max() >= 25:
            img = cut
    elif fracture_name != "nofracture":
        raise ValueError(f"Unknown fracture value: {fracture_name!r}")

    # 5. resize (if img_size != 28)
    if img_size != 28:
        interp = cv2.INTER_LINEAR if img_size > 28 else cv2.INTER_AREA
        img = cv2.resize(img, (img_size, img_size), interpolation=interp)

    # 6. color mapping -> uint8 RGB [img_size, img_size, 3]
    if color_name not in COLOR_RGB:
        raise ValueError(f"Unknown color value: {color_name!r}")
    r_c, g_c, b_c = COLOR_RGB[color_name]
    img_f = img.astype(np.float32)
    rgb = np.stack([img_f * r_c, img_f * g_c, img_f * b_c], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


class MADDataset(Dataset):
    """Multi-Attribute Digit dataset with deterministic attribute assignments."""

    def __init__(
        self,
        data_dir: str | Path = "./data",
        split: str = "train",
        seed: int = 42,
        img_size: int = 28,
        download: bool = True,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if img_size <= 0:
            raise ValueError(f"img_size must be positive, got {img_size}")

        self.split = split
        self.img_size = int(img_size)
        self.tokenizer = MADTokenizer()
        is_train = split == "train"
        mnist = MNIST(root=str(Path(data_dir)), train=is_train, download=download)
        raw_images = mnist.data.numpy()  # [N, 28, 28] uint8
        digits = mnist.targets.numpy().astype(np.int64)  # [N]

        if max_samples is not None:
            n_limit = min(int(max_samples), len(digits))
            raw_images = raw_images[:n_limit]
            digits = digits[:n_limit]

        n = len(digits)
        split_seed = seed + (0 if is_train else 100000)
        rng = np.random.default_rng(split_seed)

        # Deterministic attribute class indices (local to each attribute)
        attr_class_ids = np.zeros((n, len(ATTR_NAMES)), dtype=np.int64)
        attr_class_ids[:, 0] = digits
        for col, attr_name in enumerate(ATTR_NAMES[1:], start=1):
            attr_class_ids[:, col] = rng.integers(
                0, len(ATTRIBUTES[attr_name]), size=n, dtype=np.int64
            )

        # Ground-truth 26-D multihot vectors (for evaluation ONLY)
        gt_multihot = np.zeros((n, NUM_CONCEPTS), dtype=np.float32)
        for col, attr_name in enumerate(ATTR_NAMES):
            start, _ = ATTR_SLICES[attr_name]
            gt_multihot[np.arange(n), start + attr_class_ids[:, col]] = 1.0

        # Pre-generate transformed RGB uint8 images in RAM for fast, repeatable training
        images_rgb = np.empty((n, self.img_size, self.img_size, 3), dtype=np.uint8)
        for i in range(n):
            color_name = ATTRIBUTES["color"][attr_class_ids[i, 1]]
            thick_name = ATTRIBUTES["thickthinning"][attr_class_ids[i, 2]]
            swell_name = ATTRIBUTES["swelling"][attr_class_ids[i, 3]]
            scale_name = ATTRIBUTES["scaling"][attr_class_ids[i, 4]]
            fracture_name = ATTRIBUTES["fracture"][attr_class_ids[i, 5]]
            images_rgb[i] = apply_mad_transforms(
                raw_images[i],
                color_name=color_name,
                thick_name=thick_name,
                swell_name=swell_name,
                scale_name=scale_name,
                fracture_name=fracture_name,
                rng=rng,
                img_size=self.img_size,
            )

        self.images_rgb = images_rgb
        self.gt_class_ids = torch.from_numpy(attr_class_ids)
        self.gt_multihot = torch.from_numpy(gt_multihot)

        # Pre-generate deterministic partial captions for the test split
        self._test_tokens: Optional[torch.Tensor] = None
        self._test_captions: Optional[List[str]] = None
        if not is_train:
            test_tokens = torch.empty((n, self.tokenizer.max_len), dtype=torch.long)
            test_captions: List[str] = []
            for i in range(n):
                concepts = self._sample_partial_concepts(i, rng)
                test_tokens[i] = self.tokenizer.encode(concepts)
                test_captions.append(" ".join(concepts))
            self._test_tokens = test_tokens
            self._test_captions = test_captions

    def _sample_partial_concepts(
        self, idx: int, rng: Optional[np.random.Generator] = None
    ) -> List[str]:
        row = self.gt_class_ids[idx].tolist()
        digit_concept = ATTRIBUTES["digit"][row[0]]
        if rng is None:
            chosen_cols = np.random.choice(len(NON_DIGIT_ATTRS), size=3, replace=False) + 1
            perm = np.random.permutation(4)
        else:
            chosen_cols = rng.choice(len(NON_DIGIT_ATTRS), size=3, replace=False) + 1
            perm = rng.permutation(4)
        concepts = [digit_concept] + [
            ATTRIBUTES[ATTR_NAMES[int(c)]][row[int(c)]] for c in chosen_cols
        ]
        return [concepts[int(p)] for p in perm]

    def __len__(self) -> int:
        return len(self.images_rgb)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_hwc = self.images_rgb[idx]
        img_chw = torch.from_numpy(img_hwc).permute(2, 0, 1).float() / 255.0

        if self._test_tokens is not None and self._test_captions is not None:
            tokens = self._test_tokens[idx]
            caption_str = self._test_captions[idx]
        else:
            concepts = self._sample_partial_concepts(idx)
            tokens = self.tokenizer.encode(concepts)
            caption_str = " ".join(concepts)

        return {
            "image": img_chw,
            "tokens": tokens,
            "caption_str": caption_str,
            "gt_multihot": self.gt_multihot[idx],
            "gt_class_ids": self.gt_class_ids[idx],
        }


def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed + worker_id)


def get_mad_dataloaders(
    data_dir: str | Path = "./data",
    batch_size: int = 512,
    num_workers: int = 4,
    seed: int = 42,
    img_size: int = 28,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, MADTokenizer]:
    """Build deterministic train/test DataLoaders and return MADTokenizer."""
    train_ds = MADDataset(
        data_dir=data_dir,
        split="train",
        seed=seed,
        img_size=img_size,
        download=True,
        max_samples=max_samples,
    )
    test_ds = MADDataset(
        data_dir=data_dir,
        split="test",
        seed=seed,
        img_size=img_size,
        download=True,
        max_samples=max_samples,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init_fn,
        generator=g,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    return train_loader, test_loader, train_ds.tokenizer
