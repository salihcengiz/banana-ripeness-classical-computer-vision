"""extract_features.py tests: an end-to-end run on a small synthetic dataset."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.extract_features import (brightness_csv, change_brightness, check_index, extract_table,
                                  main, mask_examples, process_image)
from src.features import extract_all
from src.io_utils import write_image

COLORS = {"unripe": (60, 170, 90), "semi_ripe": (40, 190, 200),     # BGR
          "ripe": (40, 200, 225), "overripe": (25, 25, 30)}


def _scene(color: tuple[int, int, int], shift: int) -> np.ndarray:
    """A flat-coloured ellipse (banana) on a light background."""
    image = np.full((96, 96, 3), (215, 215, 210), dtype=np.uint8)
    cv2.ellipse(image, (48 + shift, 48), (32, 14), 15, 0, 360, color, -1)
    return image


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path, pd.DataFrame]:
    """3 images per class (2 train, 1 test) and the split file."""
    raw = tmp_path / "raw"
    folder = {label: name for name, label in config.CLASS_MAP.items()}
    rows = []
    for gid, label in enumerate(config.CLASSES):
        for i in range(3):
            path = f"{folder[label]}/img_{i}.jpg"
            write_image(raw / path, _scene(COLORS[label], shift=4 * i))
            rows.append((path, label, gid * 3 + i, gid, "test" if i == 2 else "train"))
    index = pd.DataFrame(rows, columns=list(config.META_COLUMNS))
    split_csv = tmp_path / "split.csv"
    index.to_csv(split_csv, index=False)
    return raw, split_csv, index


def test_process_image_matches_feature_template() -> None:
    mask, features = process_image(_scene(COLORS["ripe"], 0))
    assert mask.shape == (96, 96) and mask.any()
    assert list(features) == list(extract_all(_scene(COLORS["ripe"], 0), mask))


def test_table_columns_rows_and_values(dataset) -> None:
    raw, _, index = dataset
    table, masks = extract_table(index, raw, progress=False)
    n_meta = len(config.META_COLUMNS)
    assert list(table.columns[:n_meta]) == list(config.META_COLUMNS)
    assert table["path"].tolist() == index["path"].tolist()            # order is kept
    assert table.shape[1] - n_meta == len(process_image(_scene(COLORS["ripe"], 0))[1])
    assert np.isfinite(table.iloc[:, n_meta:].to_numpy(dtype=float)).all()
    assert set(masks) == set(index["path"]) and all(m.any() for m in masks.values())


def test_check_index_rejects_mismatch(dataset) -> None:
    raw, _, index = dataset
    check_index(index, raw)                                             # matches: no error
    with pytest.raises(ValueError, match="do not match"):
        check_index(index.iloc[1:], raw)                                # file missing from the split
    wrong = index.copy()
    wrong.loc[0, "label"] = "ripe"
    with pytest.raises(ValueError, match="label"):
        check_index(wrong, raw)


def test_mask_examples_only_train_and_balanced(dataset) -> None:
    _, _, index = dataset
    picks = mask_examples(index, 8)
    chosen = index.set_index("path").loc[picks]
    assert (chosen["split"] == "train").all()
    assert chosen["label"].value_counts().to_dict() == dict.fromkeys(config.CLASSES, 2)
    assert mask_examples(index, 8) == picks                            # fixed seed


def test_main_writes_csv_and_masks(dataset, tmp_path: Path) -> None:
    raw, split_csv, index = dataset
    out, masks_dir = tmp_path / "out" / "features.csv", tmp_path / "masks"
    main(["--data", str(raw), "--split", str(split_csv), "--out", str(out),
          "--save-masks", "4", "--masks-dir", str(masks_dir), "--quiet"])
    table = pd.read_csv(out)
    assert len(table) == len(index) and table["split"].tolist() == index["split"].tolist()
    assert len(list(masks_dir.glob("*_mask.png"))) == 4


def test_brightness_csv_names() -> None:
    assert brightness_csv(0.6).name == "features_brightness_0.6.csv"
    assert brightness_csv(1.4, True).name == "features_brightness_1.4_origmask.csv"
    assert brightness_csv(0.8, exposure_norm=True).name == "features_expnorm_brightness_0.8.csv"


def test_exposure_norm_makes_features_brightness_invariant() -> None:
    # With background-based normalization the colour features of a darkened image stay close
    # to the original; without it the V mean drops with k.
    scene = _scene(COLORS["ripe"], 0)
    dark = change_brightness(scene, 0.6)
    _, plain = process_image(scene)
    _, plain_dark = process_image(dark)
    _, norm = process_image(scene, exposure_norm=True)
    _, norm_dark = process_image(dark, exposure_norm=True)
    assert plain_dark["hsv_v_mean"] < 0.7 * plain["hsv_v_mean"]
    assert abs(norm_dark["hsv_v_mean"] - norm["hsv_v_mean"]) <= 2
    assert list(norm) == list(plain)                                     # same template


def test_main_exposure_norm_default_output(dataset, tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    raw, split_csv, _ = dataset
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path)
    monkeypatch.setattr(config, "FEATURES_CSV", tmp_path / "features.csv")
    monkeypatch.setattr(config, "FEATURES_EXPNORM_CSV", tmp_path / "features_expnorm.csv")
    main(["--data", str(raw), "--split", str(split_csv), "--exposure-norm", "--quiet"])
    assert (tmp_path / "features_expnorm.csv").is_file()
    main(["--data", str(raw), "--split", str(split_csv), "--exposure-norm", "--brightness", "0.6",
          "--quiet"])
    assert (tmp_path / "features_expnorm_brightness_0.6.csv").is_file()
    assert not (tmp_path / "features.csv").exists()
