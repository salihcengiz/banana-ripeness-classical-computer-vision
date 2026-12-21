"""demo.py tests: intermediate steps, rule-based decision path, figure and command line (synthetic data)."""

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.baseline import RuleBasedClassifier
from src.demo import baseline_path, demo_steps, fit_baseline, main, plot_demo, step_images
from src.extract_features import process_image
from src.io_utils import write_image
from src.predict import predict_image
from src.train import make_models

PAPER = (215, 215, 210)
COLORS = {"unripe": (60, 170, 90), "semi_ripe": (40, 190, 200),     # BGR
          "ripe": (40, 200, 225), "overripe": (25, 25, 30)}


def _scene(color: tuple[int, int, int], shift: int = 0) -> np.ndarray:
    image = np.full((96, 96, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (48 + shift, 48), (32, 14), 15, 0, 360, color, -1)
    cv2.circle(image, (48 + shift, 48), 4, (30, 60, 110), -1)            # brown spot
    return image


@pytest.fixture(scope="module")
def bundle() -> dict:
    rows, labels = [], []
    for label, color in COLORS.items():
        for i in range(6):
            jitter = tuple(int(c) for c in np.clip(np.array(color) + (i - 3) * 2, 0, 255))
            rows.append(process_image(_scene(jitter, shift=3 * i))[1])
            labels.append(label)
    table = pd.DataFrame(rows)
    model = make_models()["rf"].set_params(clf__n_estimators=30).fit(table, labels)
    return {"model": model, "columns": list(table.columns), "name": "rf", "feature_set": "all"}


def _baseline(spot: float = 0.4, green: float = 0.1, hue: float = 24.0) -> RuleBasedClassifier:
    """Rule-based model with hand-set thresholds (needs no fit)."""
    model = RuleBasedClassifier()
    model.thresholds_ = {"spot_ratio": spot, "ratio_green": green, "hsv_h_mean": hue}
    model.classes_ = np.array(sorted(config.CLASSES))
    return model


def test_steps_match_prediction_and_are_consistent(bundle: dict) -> None:
    image = _scene(COLORS["ripe"])
    result = demo_steps(image, bundle, _baseline())
    prediction = predict_image(image, bundle)
    assert result["prediction"]["label"] == prediction["label"]
    assert np.array_equal(result["segment"]["mask"], prediction["mask"])        # same chain
    spots = result["prediction"]["spots"]
    assert np.array_equal(result["brown_spots"] | result["dark_spots"], spots)
    assert not (result["brown_spots"] & result["dark_spots"]).any()
    assert not (result["green"] & result["yellow"]).any()
    assert not ((result["green"] | result["yellow"]) & ~result["mask"]).any()   # inside the mask only
    assert {"spread_before", "spread_after", "s_threshold", "reference_v", "exposure_gain",
            "mask_ratio"} <= set(result["stats"])
    assert result["stats"]["s_threshold"] >= config.SEG_S_MIN


def test_baseline_path_stops_at_first_rule() -> None:
    model = _baseline(spot=0.4, green=0.1, hue=24.0)
    path = baseline_path({"spot_ratio": 0.9, "ratio_green": 0.5, "hsv_h_mean": 30}, model)
    assert [s["label"] for s in path] == ["overripe"] and path[0]["hit"]
    path = baseline_path({"spot_ratio": 0.1, "ratio_green": 0.0, "hsv_h_mean": 26}, model)
    assert [s["hit"] for s in path] == [False, False, True] and path[-1]["label"] == "semi_ripe"
    path = baseline_path({"spot_ratio": 0.1, "ratio_green": 0.0, "hsv_h_mean": 20}, model)
    assert path[-1]["label"] == config.BASELINE_DEFAULT and path[-1]["value"] is None
    features = {"spot_ratio": 0.1, "ratio_green": 0.0, "hsv_h_mean": 20}
    expected = model.predict(pd.DataFrame([features]))[0]                       # same decision as the model
    assert path[-1]["label"] == expected


def test_fit_baseline_uses_only_train(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for k, label in enumerate(config.CLASSES):
        for i in range(20):
            split = "test" if i >= 15 else "train"
            value = k + rng.normal(0, 0.1) + (50 if split == "test" else 0)      # extreme test values
            rows.append({"path": f"{label}/{i}.jpg", "label": label, "split": split,
                         "spot_ratio": value, "ratio_green": -value, "hsv_h_mean": -value})
    table = pd.DataFrame(rows)
    table.to_csv(tmp_path / "features.csv", index=False)
    fitted = fit_baseline(tmp_path / "features.csv")
    train = table[table["split"] == "train"]
    reference = RuleBasedClassifier().fit(train, train["label"].to_numpy())
    assert fitted.thresholds_ == reference.thresholds_
    assert fit_baseline(tmp_path / "missing.csv") is None


def test_step_images_and_figure(bundle: dict, tmp_path: Path) -> None:
    result = demo_steps(_scene(COLORS["overripe"]), bundle, _baseline())
    steps = step_images(result)
    names = [name for name, _, _ in steps]
    assert len(names) == len(set(names)) == 19 and names == sorted(names)
    assert all(img.shape[:2] == (96, 96) for _, img, _ in steps)
    plot_demo(result, tmp_path / "demo.png", title="synthetic")
    assert (tmp_path / "demo.png").stat().st_size > 0


def test_no_banana_still_draws(bundle: dict, tmp_path: Path) -> None:
    result = demo_steps(np.full((96, 96, 3), PAPER, dtype=np.uint8), bundle, _baseline())
    assert result["prediction"]["label"] is None and result["baseline"] == []
    plot_demo(result, tmp_path / "empty.png")
    assert (tmp_path / "empty.png").stat().st_size > 0


def test_main_writes_figure_steps_and_json(bundle: dict, tmp_path: Path) -> None:
    joblib.dump(bundle, tmp_path / "model.joblib")
    image_path = tmp_path / "banana.png"
    write_image(image_path, _scene(COLORS["ripe"]))
    out = tmp_path / "demo"
    main(["--image", str(image_path), "--out", str(out), "--model", str(tmp_path / "model.joblib"),
          "--features", str(tmp_path / "missing.csv"), "--steps", "--json"])
    assert (out / "banana_demo.png").stat().st_size > 0
    assert len(list((out / "banana_steps").glob("*.png"))) == 19
    info = json.loads((out / "banana_demo.json").read_text(encoding="utf-8"))
    assert info["label"] in config.CLASSES
    assert info["baseline_label"] is None and info["baseline_path"] == []        # no features.csv
    assert "s_threshold" in info["steps"]
