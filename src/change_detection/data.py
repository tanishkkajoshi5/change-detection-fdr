"""LEVIR-style dataset loading, deterministic splits, and synthetic fixtures."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


def _image_path(folder: Path, stem: str) -> Path:
    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidate = folder / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image for {stem!r} in {folder}")


class ChangeDataset(Dataset):
    """Reads matched images from A/, B/, label/ using list/<split>.txt."""

    def __init__(self, root: str | Path, split: str, size: int | None = None,
                 augment: bool = False):
        self.root, self.split, self.size, self.augment = Path(root), split, size, augment
        list_file = self.root / "list" / f"{split}.txt"
        if not list_file.exists():
            raise FileNotFoundError(f"Missing split list: {list_file}")
        self.ids = [line.strip().split()[0] for line in list_file.read_text().splitlines() if line.strip()]
        if not self.ids:
            raise ValueError(f"Split {split!r} is empty")
        for image_id in self.ids:
            stem = Path(image_id).stem
            _image_path(self.root / "A", stem)
            _image_path(self.root / "B", stem)
            _image_path(self.root / "label", stem)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        stem = Path(image_id).stem
        before = Image.open(_image_path(self.root / "A", stem)).convert("RGB")
        after = Image.open(_image_path(self.root / "B", stem)).convert("RGB")
        mask = Image.open(_image_path(self.root / "label", stem)).convert("L")
        if before.size != after.size or before.size != mask.size:
            raise ValueError(f"Spatial mismatch for {image_id}: A={before.size}, B={after.size}, label={mask.size}")
        if self.size:
            dimensions = (self.size, self.size)
            before = before.resize(dimensions, Image.Resampling.BILINEAR)
            after = after.resize(dimensions, Image.Resampling.BILINEAR)
            mask = mask.resize(dimensions, Image.Resampling.NEAREST)
        # Augmentation is synchronized across both times and the mask.
        if self.augment:
            if random.random() < 0.5:
                before, after, mask = (x.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for x in (before, after, mask))
            if random.random() < 0.5:
                before, after, mask = (x.transpose(Image.Transpose.FLIP_TOP_BOTTOM) for x in (before, after, mask))
        x1 = np.asarray(before, dtype=np.float32) / 255.0
        x2 = np.asarray(after, dtype=np.float32) / 255.0
        y = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        return (torch.from_numpy(x1).permute(2, 0, 1),
                torch.from_numpy(x2).permute(2, 0, 1),
                torch.from_numpy(y[None]), image_id)


def create_synthetic_dataset(root: str | Path, count: int = 20, size: int = 64, seed: int = 7):
    """Create a tiny, deterministic paired-image fixture; never real-data evidence."""
    root = Path(root)
    for folder in ("A", "B", "label", "list"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    ids = []
    rng = np.random.default_rng(seed)
    for i in range(count):
        name = f"synthetic_{i:03d}.png"
        base = rng.integers(35, 190, (size, size, 3), dtype=np.uint8)
        before, after = Image.fromarray(base), Image.fromarray(base.copy())
        mask = Image.new("L", (size, size), 0)
        if i % 3:
            x, y = int(rng.integers(8, size - 20)), int(rng.integers(8, size - 20))
            w = int(rng.integers(8, min(17, size - x)))
            h = int(rng.integers(8, min(17, size - y)))
            ImageDraw.Draw(after).rectangle((x, y, x + w, y + h), fill=(230, 220, 90))
            ImageDraw.Draw(mask).rectangle((x, y, x + w, y + h), fill=255)
        before.save(root / "A" / name)
        after.save(root / "B" / name)
        mask.save(root / "label" / name)
        ids.append(name)
    rng.shuffle(ids)
    # Image-level disjoint partitions; calibration is drawn only from train candidates.
    n_test = max(1, count // 5)
    n_val = max(1, count // 5)
    n_cal = max(1, count // 5)
    partitions = {"test": ids[:n_test], "val": ids[n_test:n_test + n_val],
                  "calibration": ids[n_test + n_val:n_test + n_val + n_cal],
                  "train": ids[n_test + n_val + n_cal:]}
    for split, names in partitions.items():
        (root / "list" / f"{split}.txt").write_text("\n".join(names) + "\n")
    return partitions


def create_splits(root: str | Path, seed: int = 7, calibration_fraction: float = 0.15):
    """Split a LEVIR-style training list into train/calibration by image ID."""
    root = Path(root)
    train_file = root / "list" / "train.txt"
    names = [x.strip() for x in train_file.read_text().splitlines() if x.strip()]
    random.Random(seed).shuffle(names)
    n_cal = max(1, round(len(names) * calibration_fraction))
    if len(names) < 3 or n_cal >= len(names):
        raise ValueError("Need at least 3 training image pairs for train/calibration split")
    (root / "list" / "train_model.txt").write_text("\n".join(names[n_cal:]) + "\n")
    (root / "list" / "calibration.txt").write_text("\n".join(names[:n_cal]) + "\n")
