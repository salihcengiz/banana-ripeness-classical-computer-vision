"""io_utils.py testleri: okuma, listeleme ve yakın kopya gruplama."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import (list_images, load_dataset_index, near_duplicate_groups,
                          read_image, write_image)


def _noise(seed: int) -> np.ndarray:
    """Küçültülünce de birbirinden farklı kalan blok desenli görüntü."""
    blocks = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return blocks.repeat(8, axis=0).repeat(8, axis=1)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    for folder in config.CLASS_MAP:
        write_image(tmp_path / folder / "a.jpg", _noise(0))
    return tmp_path


# --- okuma / yazma ---

def test_read_returns_bgr_and_handles_turkish_path(tmp_path: Path) -> None:
    blue = np.zeros((20, 30, 3), dtype=np.uint8)
    blue[..., 0] = 255
    write_image(tmp_path / "görüntü_şğı" / "mavi.png", blue)
    assert np.array_equal(read_image(tmp_path / "görüntü_şğı" / "mavi.png"), blue)


@pytest.mark.parametrize("content", [b"", b"resim degil"])
def test_corrupt_file_raises(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "x.jpg").write_bytes(content)
    with pytest.raises(ValueError):
        read_image(tmp_path / "x.jpg")


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "yok.jpg")


# --- listeleme ---

def test_list_filters_extensions_and_excluded(raw_dir: Path) -> None:
    write_image(raw_dir / "Ripe" / "b.JPG", _noise(1))
    write_image(raw_dir / "Ripe" / "c.jpeg", _noise(2))
    (raw_dir / "Ripe" / ".gitkeep").touch()
    for name in config.EXCLUDED_FILES:
        write_image(raw_dir / name, _noise(3))
    index = list_images(raw_dir)
    assert list(index.loc[index["label"] == "ripe", "path"]) == [
        "Ripe/a.jpg", "Ripe/b.JPG", "Ripe/c.jpeg"]
    assert not set(index["path"]) & config.EXCLUDED_FILES


def test_missing_data_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path)


# --- gruplama ---

def test_near_duplicates_share_group() -> None:
    a, b = _noise(1), _noise(2)
    brighter = np.clip(a.astype(int) + 3, 0, 255).astype(np.uint8)
    groups = near_duplicate_groups([a, b, brighter])
    assert groups[0] == groups[2] != groups[1]


# --- gerçek veri seti ---

@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not any((config.RAW_DIR / "Green").glob("*.jpg")):
        pytest.skip("Veri seti data/raw altında değil")
    return load_dataset_index()


def test_dataset_class_counts(dataset: pd.DataFrame) -> None:
    assert dataset["label"].value_counts().to_dict() == {
        "unripe": 212, "semi_ripe": 203, "ripe": 200, "overripe": 203}


def test_known_near_duplicates_grouped(dataset: pd.DataFrame) -> None:
    group = dataset.set_index("path")["group_id"]
    assert group["Overripe/Overripe_184.jpg"] == group["Overripe/Overripe_185.jpg"]


def test_groups_do_not_mix_classes(dataset: pd.DataFrame) -> None:
    assert (dataset.groupby("group_id")["label"].nunique() == 1).all()
