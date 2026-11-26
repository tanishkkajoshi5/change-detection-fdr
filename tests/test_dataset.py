import numpy as np
from PIL import Image
import pytest
from change_detection.data import ChangeDataset, create_synthetic_dataset


def test_synthetic_pairs_load_and_split(tmp_path):
    parts = create_synthetic_dataset(tmp_path / "toy", count=10, size=32)
    assert not (set(parts["train"]) & set(parts["calibration"]))
    data = ChangeDataset(tmp_path / "toy", "train", size=32, augment=True)
    a, b, mask, image_id = data[0]
    assert a.shape == b.shape == (3, 32, 32)
    assert mask.shape == (1, 32, 32) and image_id in parts["train"]


def test_spatial_mismatch_is_reported(tmp_path):
    root = tmp_path / "bad"
    for folder in ("A", "B", "label", "list"): (root / folder).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "A" / "x.png")
    Image.new("RGB", (9, 8)).save(root / "B" / "x.png")
    Image.new("L", (8, 8)).save(root / "label" / "x.png")
    (root / "list" / "test.txt").write_text("x.png\n")
    with pytest.raises(ValueError, match="Spatial mismatch"):
        ChangeDataset(root, "test")[0]
