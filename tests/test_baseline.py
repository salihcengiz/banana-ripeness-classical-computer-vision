"""baseline.py tests: threshold selection, rule order, grouped CV and command line outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.baseline import RuleBasedClassifier, best_threshold, cross_validate, main

# Typical values per class (close to the train medians): spot, green ratio, mean hue
TYPICAL = {"unripe": (0.03, 0.82, 39.0), "semi_ripe": (0.09, 0.05, 26.0),
           "ripe": (0.12, 0.00, 22.0), "overripe": (0.86, 0.00, 19.0)}


def _table(per_class: int = 30, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label, (spot, green, hue) in TYPICAL.items():
        for i in range(per_class):
            jitter = rng.normal(0, noise, 3) * (0.05, 0.05, 1.0)
            rows.append({"path": f"{label}/{i}.jpg", "label": label,
                         "group_id": len(rows), "split": "train",
                         "spot_ratio": spot + jitter[0], "ratio_green": green + jitter[1],
                         "hsv_h_mean": hue + jitter[2]})
    return pd.DataFrame(rows)


def test_best_threshold_separates_two_groups() -> None:
    values = np.array([1, 2, 3, 10, 11, 12], dtype=float)
    positive = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    t = best_threshold(values, positive)
    assert 3 < t <= 10 and ((values >= t) == positive).all()


def test_best_threshold_degenerate_cases() -> None:
    assert best_threshold(np.array([1.0, 2.0]), np.array([True, True])) == -np.inf
    assert best_threshold(np.array([1.0, 2.0]), np.array([False, False])) == np.inf


def test_perfect_on_separable_classes() -> None:
    table = _table()
    model = RuleBasedClassifier().fit(table, table["label"])
    assert (model.predict(table) == table["label"]).all()
    assert set(model.classes_) == set(config.CLASSES)


def test_rules_are_applied_in_order() -> None:
    # A sample that is both spotted and green: the first rule (spot → overripe) wins.
    table = _table()
    model = RuleBasedClassifier().fit(table, table["label"])
    both = pd.DataFrame([{"spot_ratio": 0.9, "ratio_green": 0.9, "hsv_h_mean": 40.0}])
    nothing = pd.DataFrame([{"spot_ratio": 0.0, "ratio_green": 0.0, "hsv_h_mean": 0.0}])
    assert model.predict(both)[0] == "overripe"
    assert model.predict(nothing)[0] == config.BASELINE_DEFAULT


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        RuleBasedClassifier().predict(_table())


def test_cross_validate_keeps_groups_and_covers_all_rows() -> None:
    table = _table(noise=1.0)
    table["group_id"] = np.arange(len(table)) // 2                # near-duplicate groups of two
    scores, oof, pooled = cross_validate(table)
    assert 0 <= pooled["cv_f1_macro"] <= 1 and pooled["cv_f1_macro_fold_std"] >= 0
    assert len(scores) == config.CV_FOLDS and scores["n_val"].sum() == len(table)
    assert all(p in config.CLASSES for p in oof)                  # every row was predicted
    assert scores["accuracy"].between(0, 1).all()


def test_main_uses_only_train_and_writes_outputs(tmp_path: Path) -> None:
    table = _table(noise=1.0)
    test_rows = _table(per_class=5, seed=1).assign(split="test", spot_ratio=0.9)  # all "spotted"
    features = tmp_path / "features.csv"
    pd.concat([table, test_rows]).to_csv(features, index=False)
    main(["--features", str(features), "--out", str(tmp_path)])
    rules = json.loads((tmp_path / "metrics" / "baseline_rules.json").read_text())
    assert rules["fit_on"] == f"train ({len(table)} images)"       # test rows were not used
    matrix = pd.read_csv(tmp_path / "metrics" / "baseline_confusion_cv.csv", index_col=0)
    assert matrix.to_numpy().sum() == len(table)
    assert (tmp_path / "figures" / "baseline_confusion_cv.png").is_file()
