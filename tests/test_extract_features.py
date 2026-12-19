"""extract_features.py testleri: küçük sentetik veri setiyle uçtan uca çalıştırma."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.extract_features import check_index, extract_table, main, mask_examples, process_image
from src.features import extract_all
from src.io_utils import write_image

COLORS = {"unripe": (60, 170, 90), "semi_ripe": (40, 190, 200),     # BGR
          "ripe": (40, 200, 225), "overripe": (25, 25, 30)}


def _scene(color: tuple[int, int, int], shift: int) -> np.ndarray:
    """Açık zeminde düz renkli bir elips (muz)."""
    image = np.full((96, 96, 3), (215, 215, 210), dtype=np.uint8)
    cv2.ellipse(image, (48 + shift, 48), (32, 14), 15, 0, 360, color, -1)
    return image


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path, pd.DataFrame]:
    """Her sınıftan 3 görüntü (2 train, 1 test) ve ayrım dosyası."""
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
    assert table["path"].tolist() == index["path"].tolist()            # sıra korunur
    assert table.shape[1] - n_meta == len(process_image(_scene(COLORS["ripe"], 0))[1])
    assert np.isfinite(table.iloc[:, n_meta:].to_numpy(dtype=float)).all()
    assert set(masks) == set(index["path"]) and all(m.any() for m in masks.values())


def test_check_index_rejects_mismatch(dataset) -> None:
    raw, _, index = dataset
    check_index(index, raw)                                             # eşleşiyor: hata yok
    with pytest.raises(ValueError, match="eşleşmiyor"):
        check_index(index.iloc[1:], raw)                                # ayrımda eksik dosya
    wrong = index.copy()
    wrong.loc[0, "label"] = "ripe"
    with pytest.raises(ValueError, match="etiket"):
        check_index(wrong, raw)


def test_mask_examples_only_train_and_balanced(dataset) -> None:
    _, _, index = dataset
    picks = mask_examples(index, 8)
    chosen = index.set_index("path").loc[picks]
    assert (chosen["split"] == "train").all()
    assert chosen["label"].value_counts().to_dict() == dict.fromkeys(config.CLASSES, 2)
    assert mask_examples(index, 8) == picks                            # sabit seed


def test_main_writes_csv_and_masks(dataset, tmp_path: Path) -> None:
    raw, split_csv, index = dataset
    out, masks_dir = tmp_path / "out" / "features.csv", tmp_path / "masks"
    main(["--data", str(raw), "--split", str(split_csv), "--out", str(out),
          "--save-masks", "4", "--masks-dir", str(masks_dir), "--quiet"])
    table = pd.read_csv(out)
    assert len(table) == len(index) and table["split"].tolist() == index["split"].tolist()
    assert len(list(masks_dir.glob("*_mask.png"))) == 4
