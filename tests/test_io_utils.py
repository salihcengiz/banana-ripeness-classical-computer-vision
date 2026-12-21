"""io_utils.py tests: reading, listing, near-duplicate grouping and the train/test split."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import (file_number, list_images, load_dataset_index, load_sessions, load_split,
                          make_split, merge_linked_groups, session_groups,
                          near_duplicate_groups, read_image, write_image)


def _noise(seed: int) -> np.ndarray:
    """A block-patterned image that stays distinct even after downscaling."""
    blocks = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return blocks.repeat(8, axis=0).repeat(8, axis=1)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    for folder in config.CLASS_MAP:
        write_image(tmp_path / folder / "a.jpg", _noise(0))
    return tmp_path


# --- read / write ---

def test_read_returns_bgr_and_handles_non_ascii_path(tmp_path: Path) -> None:
    # The folder name contains Turkish letters on purpose: cv2.imread fails on non-ASCII paths.
    blue = np.zeros((20, 30, 3), dtype=np.uint8)
    blue[..., 0] = 255
    write_image(tmp_path / "görüntü_şğı" / "blue.png", blue)
    assert np.array_equal(read_image(tmp_path / "görüntü_şğı" / "blue.png"), blue)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_corrupt_file_raises(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "x.jpg").write_bytes(content)
    with pytest.raises(ValueError):
        read_image(tmp_path / "x.jpg")


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "missing.jpg")


# --- listing ---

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


# --- grouping ---

def test_near_duplicates_share_group() -> None:
    a, b = _noise(1), _noise(2)
    brighter = np.clip(a.astype(int) + 3, 0, 255).astype(np.uint8)
    groups = near_duplicate_groups([a, b, brighter])
    assert groups[0] == groups[2] != groups[1]


# --- shooting groups ---

def test_file_number() -> None:
    assert file_number("Ripe/Ripe_157.JPG") == 157
    assert file_number("Semi-ripe/Semi_ripe_3.jpeg") == 3
    with pytest.raises(ValueError):
        file_number("Ripe/photo.jpg")


def _sessions(tmp_path: Path, rows: list[tuple]) -> pd.DataFrame:
    path = tmp_path / "sessions.csv"
    pd.DataFrame(rows, columns=["label", "start", "end", "kind"]).to_csv(path, index=False)
    return load_sessions(path)


def test_load_sessions_rejects_overlap_and_bad_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="overlapping"):
        _sessions(tmp_path, [("ripe", 1, 5, "set"), ("ripe", 5, 9, "run")])
    with pytest.raises(ValueError, match="kind"):
        _sessions(tmp_path, [("ripe", 1, 5, "day")])


def test_session_groups_sets_runs_and_s2_merge(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, [("ripe", 1, 2, "set"), ("ripe", 3, 4, "set"),
                                    ("ripe", 5, 6, "set"), ("ripe", 7, 8, "set"),
                                    ("ripe", 9, 12, "run")])
    index = pd.DataFrame({"path": [f"Ripe/Ripe_{n}.jpg" for n in range(1, 13)], "label": "ripe"})
    s1 = session_groups(index, sessions)
    s2 = session_groups(index, sessions, merge_sets=3)
    assert s1.nunique() == 5 and s1[8] == s1[11] == "ripe_run9"       # a run is one group
    assert s2.nunique() == 3                                          # 3 sets + 1 set + run
    assert s2[0] == s2[5] != s2[6]                                    # sets 1-3 merged, 4 separate
    missing = pd.DataFrame({"path": ["Ripe/Ripe_99.jpg"], "label": ["ripe"]})
    with pytest.raises(ValueError, match="not in any shooting range"):
        session_groups(missing, sessions)


def test_linked_groups_are_merged() -> None:
    groups = pd.Series(["a", "a", "b", "c", "d"])
    dup = pd.Series([0, 1, 1, 2, 2])                                  # a~b, c~d (duplicate link)
    merged = merge_linked_groups(groups, dup)
    assert merged[0] == merged[2] == "a+b" and merged[3] == merged[4] == "c+d"


# --- train/test split ---

def _fake_index(seed: int = 0) -> pd.DataFrame:
    """4 classes; 20 shooting groups of 2-4 images per class, S2 merges groups in pairs."""
    rng = np.random.default_rng(seed)
    rows, group = [], 0
    for label in config.CLASSES:
        for k in range(20):
            size = int(rng.integers(2, 5))
            rows += [(f"{label}/{group}_{i}.jpg", label, group, group // 2) for i in range(size)]
            group += 1
    return pd.DataFrame(rows, columns=["path", "label", "group_id", "group_s2"])


def test_split_keeps_groups_together_and_classes_balanced() -> None:
    index = _fake_index()
    index["split"] = make_split(index)
    assert (index.groupby("group_id")["split"].nunique() == 1).all()
    assert (index.groupby("group_s2")["split"].nunique() == 1).all()
    for label, rows in index.groupby("label"):
        n_test = (rows["split"] == "test").sum()
        assert abs(n_test - config.TEST_SIZE * len(rows)) <= config.TEST_TOLERANCE, label
        assert rows.loc[rows["split"] == "test", "group_s2"].nunique() >= config.TEST_MIN_GROUPS


def test_split_impossible_rule_raises() -> None:
    # One giant group in a class: 20% cannot be built from TEST_MIN_GROUPS groups, a clear error is expected.
    index = _fake_index()
    index.loc[index["label"] == "ripe", ["group_id", "group_s2"]] = 999
    with pytest.raises(RuntimeError, match="ripe"):
        make_split(index)


def test_split_is_deterministic() -> None:
    assert make_split(_fake_index()).equals(make_split(_fake_index()))


def test_missing_split_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "missing.csv")


# --- real dataset ---

@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not any((config.RAW_DIR / "Green").glob("*.jpg")):
        pytest.skip("Dataset is not under data/raw")
    return load_dataset_index()


def test_dataset_class_counts(dataset: pd.DataFrame) -> None:
    assert dataset["label"].value_counts().to_dict() == {
        "unripe": 212, "semi_ripe": 203, "ripe": 200, "overripe": 203}


def test_known_near_duplicates_grouped(dataset: pd.DataFrame) -> None:
    dup = dataset.set_index("path")["dup_group"]
    assert dup["Overripe/Overripe_184.jpg"] == dup["Overripe/Overripe_185.jpg"]


def test_groups_do_not_mix_classes(dataset: pd.DataFrame) -> None:
    for column in ("dup_group", "group_id", "group_s2"):
        assert (dataset.groupby(column)["label"].nunique() == 1).all(), column


def test_near_duplicates_never_split_across_sessions(dataset: pd.DataFrame) -> None:
    assert (dataset.groupby("dup_group")["group_id"].nunique() == 1).all()
    assert (dataset.groupby("group_id")["group_s2"].nunique() == 1).all()   # S2 does not split S1


def test_known_session_structure(dataset: pd.DataFrame) -> None:
    group = dataset.set_index("path")["group_id"]
    same_day = [f"Green/Green_{n}.jpg" for n in range(17, 23)]             # day set 17-22
    assert group[same_day].nunique() == 1 and group["Green/Green_23.jpg"] != group[same_day[0]]
    # Ripe_140 / Ripe_196: retouched duplicate; their sessions (100-152 and 182-198) must be merged
    assert group["Ripe/Ripe_140.jpg"] == group["Ripe/Ripe_196.jpg"] == group["Ripe/Ripe_120.jpg"]


def test_saved_split_matches_dataset(dataset: pd.DataFrame) -> None:
    """splits/split.csv must match the current dataset and shooting groups, no group split."""
    split = load_split()
    cols = ["path", "label", "group_id", "group_s2"]
    assert list(split.columns) == list(config.META_COLUMNS)
    pd.testing.assert_frame_equal(split[cols], dataset[cols], check_dtype=False)
    assert set(split["split"]) == {"train", "test"}
    for column in ("group_id", "group_s2"):
        assert (split.groupby(column)["split"].nunique() == 1).all(), column
    assert abs((split["split"] == "test").mean() - config.TEST_SIZE) < 0.02
