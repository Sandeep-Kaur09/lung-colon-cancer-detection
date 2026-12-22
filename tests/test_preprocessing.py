import numpy as np
import pytest
from PIL import Image

from src.preprocessing import discover_classes, load_image


def test_load_image_resizes_to_224(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (10, 12), (255, 0, 0)).save(path)

    array = load_image(path)

    assert array.shape == (224, 224, 3)
    assert array.dtype == np.float32
    assert array.max() <= 1.0
    assert array.min() >= 0.0


def test_discover_classes_returns_sorted_folders(tmp_path):
    for class_name in ["lung_n", "lung_aca", "lung_scc"]:
        (tmp_path / class_name).mkdir()
    (tmp_path / "notes.txt").write_text("not a class", encoding="utf-8")

    assert discover_classes(tmp_path) == ["lung_aca", "lung_n", "lung_scc"]


def test_discover_classes_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_classes(tmp_path / "missing")
