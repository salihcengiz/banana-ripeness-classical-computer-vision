"""io_utils.py testleri: okuma, listeleme, yakın kopya gruplama ve train/test ayrımı."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import (list_images, load_dataset_index, load_split, make_split,
                          near_duplicate_groups, read_image, write_image)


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


# --- train/test ayrımı ---

def _fake_index(seed: int = 0) -> pd.DataFrame:
    """4 sınıf × 50 görüntü; bazıları 2-3'lü yakın kopya gruplarında."""
    rng = np.random.default_rng(seed)
    rows, group = [], 0
    for label in config.CLASSES:
        n = 0
        while n < 50:
            size = int(rng.choice([1, 1, 1, 2, 3]))
            rows += [(f"{label}/{n + i}.jpg", label, group) for i in range(size)]
            n, group = n + size, group + 1
    return pd.DataFrame(rows, columns=["path", "label", "group_id"])


def test_split_keeps_groups_together_and_classes_balanced() -> None:
    index = _fake_index()
    index["split"] = make_split(index)
    assert (index.groupby("group_id")["split"].nunique() == 1).all()
    test_ratio = index.groupby("label")["split"].apply(lambda s: (s == "test").mean())
    assert test_ratio.between(config.TEST_SIZE - 0.06, config.TEST_SIZE + 0.06).all()


def test_split_is_deterministic() -> None:
    assert make_split(_fake_index()).equals(make_split(_fake_index()))


def test_missing_split_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "yok.csv")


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


def test_saved_split_matches_dataset(dataset: pd.DataFrame) -> None:
    """splits/split.csv güncel veri setiyle aynı görüntüleri, etiketleri ve grupları içermeli."""
    split = load_split()
    cols = ["path", "label", "group_id"]
    pd.testing.assert_frame_equal(split[cols], dataset[cols], check_dtype=False)
    assert set(split["split"]) == {"train", "test"}
    assert (split.groupby("group_id")["split"].nunique() == 1).all()
    assert abs((split["split"] == "test").mean() - config.TEST_SIZE) < 0.02
