"""predict.py tests: end-to-end prediction with a small model trained on synthetic scenes."""

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.extract_features import process_image
from src.io_utils import write_image
from src.predict import load_model, main, predict_image
from src.train import make_models

PAPER = (215, 215, 210)
COLORS = {"unripe": (60, 170, 90), "semi_ripe": (40, 190, 200),     # BGR
          "ripe": (40, 200, 225), "overripe": (25, 25, 30)}


def _scene(color: tuple[int, int, int], shift: int = 0, size: int = 96,
           center: tuple[int, int] | None = None) -> np.ndarray:
    image = np.full((size, size, 3), PAPER, dtype=np.uint8)
    cx, cy = center or (size // 2 + shift, size // 2)
    cv2.ellipse(image, (cx, cy), (size // 3, size // 7), 15, 0, 360, color, -1)
    return image


@pytest.fixture(scope="module")
def bundle() -> dict:
    """Extracts features from 6 synthetic scenes per class and trains a small Random Forest."""
    rows, labels = [], []
    for label, color in COLORS.items():
        for i in range(6):
            jitter = np.clip(np.array(color) + (i - 3) * 2, 0, 255).astype(int)
            rows.append(process_image(_scene(tuple(int(c) for c in jitter), shift=3 * i))[1])
            labels.append(label)
    table = pd.DataFrame(rows)
    model = make_models()["rf"].set_params(clf__n_estimators=30).fit(table, labels)
    return {"model": model, "columns": list(table.columns), "name": "rf", "feature_set": "all"}


def test_predicts_label_and_probabilities(bundle: dict) -> None:
    result = predict_image(_scene(COLORS["overripe"], shift=5), bundle)
    assert result["label"] == "overripe"
    assert set(result["probabilities"]) == set(config.CLASSES)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == max(result["probabilities"].values())
    assert result["warnings"] == []
    assert result["mask"].shape == (96, 96) and result["spots"].any()


def test_no_banana_gives_no_prediction(bundle: dict) -> None:
    result = predict_image(np.full((96, 96, 3), PAPER, dtype=np.uint8), bundle)
    assert result["label"] is None and result["confidence"] is None
    assert any("no banana found" in w for w in result["warnings"])


def test_warnings_for_border_and_missing_white_background(bundle: dict) -> None:
    edge = _scene(COLORS["ripe"], center=(10, 48))                       # extends beyond the frame
    assert any("frame" in w for w in predict_image(edge, bundle)["warnings"])
    blue = _scene(COLORS["ripe"])
    blue[(blue == PAPER).all(axis=2)] = (230, 160, 120)                  # saturated blue background
    assert any("no white background" in w for w in predict_image(blue, bundle)["warnings"])


def test_cluster_mode_warns_about_components(bundle: dict) -> None:
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (35, 40), (25, 12), 0, 0, 360, COLORS["ripe"], -1)
    cv2.ellipse(image, (90, 90), (30, 14), 0, 0, 360, COLORS["ripe"], -1)
    single = predict_image(image, bundle)
    both = predict_image(image, bundle, all_components=True)
    assert (both["mask"] > 0).sum() > (single["mask"] > 0).sum()
    assert any("2 components" in w for w in both["warnings"])


def test_load_model_checks_file_and_contents(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    joblib.dump({"model": None}, tmp_path / "bad.joblib")
    with pytest.raises(ValueError, match="columns"):
        load_model(tmp_path / "bad.joblib")


def test_main_writes_figure_and_json(bundle: dict, tmp_path: Path,
                                     capsys: pytest.CaptureFixture) -> None:
    joblib.dump(bundle, tmp_path / "model.joblib")
    image_path = tmp_path / "banana.png"
    write_image(image_path, _scene(COLORS["overripe"]))
    figure = tmp_path / "out" / "banana.png"
    main(["--image", str(image_path), "--model", str(tmp_path / "model.joblib"),
          "--out", str(figure), "--json"])
    printed = capsys.readouterr().out
    info = json.loads(printed[:printed.rindex("}") + 1])
    assert info["label"] == "overripe" and 0 < info["confidence"] <= 1
    assert {"spot_ratio", "ratio_green", "hsv_h_mean"} <= set(info)
    assert figure.stat().st_size > 0
