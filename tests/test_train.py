"""train.py testleri: öznitelik seti seçimi, ortak CV katları, yalnız train kullanımı ve çıktılar."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import group_kfold
from src.train import feature_columns, main

COLUMNS = list(config.META_COLUMNS) + ["rgb_r_mean", "hsv_h_mean", "lab_a_mean",
                                        "spot_ratio", "ratio_green", "glcm_contrast_d1",
                                        "shape_extent"]
FEATURES = COLUMNS[len(config.META_COLUMNS):]


def _table(per_class: int = 20, seed: int = 0) -> pd.DataFrame:
    """Sınıfları ayrık, gürültülü küçük bir öznitelik tablosu (her satır ayrı grup)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, label in enumerate(config.CLASSES):
        for i in range(per_class):
            rows.append({"path": f"{label}/{i}.jpg", "label": label, "group_id": len(rows),
                         "group_s2": len(rows) // 2, "split": "train",
                         **{c: k + rng.normal(0, 0.3) for c in FEATURES}})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("feature_set, expected", [
    ("all", FEATURES),
    ("hsv", ["hsv_h_mean"]),
    ("hsv+lab", ["hsv_h_mean", "lab_a_mean"]),
    ("rgb+fixed", ["rgb_r_mean", "spot_ratio", "ratio_green", "glcm_contrast_d1", "shape_extent"]),
])
def test_feature_columns(feature_set: str, expected: list[str]) -> None:
    assert feature_columns(COLUMNS, feature_set) == expected


@pytest.mark.parametrize("bad", ["xyz", "hsv+xyz", "hsv+lab+"])
def test_unknown_feature_set_raises(bad: str) -> None:
    with pytest.raises(ValueError):
        feature_columns(COLUMNS, bad)


def test_group_kfold_is_deterministic_and_keeps_groups() -> None:
    table = _table()
    table["group_id"] = np.arange(len(table)) // 4                    # dörtlü gruplar
    a = [v.tolist() for _, v in group_kfold().split(table, table["label"], table["group_id"])]
    b = [v.tolist() for _, v in group_kfold().split(table, table["label"], table["group_id"])]
    assert a == b and len(a) == config.CV_FOLDS
    for val in a:
        val_groups = set(table["group_id"].iloc[val])
        rest = set(table["group_id"]) - val_groups
        assert not val_groups & rest


def test_main_uses_only_train_and_writes_outputs(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MODEL_PARAM_GRIDS", {
        "logreg": {"clf__alpha": [1.0]}, "knn": {"clf__n_neighbors": [3]}})
    monkeypatch.setattr(config, "RF_N_ESTIMATORS", 10)
    train = _table()
    test = _table(per_class=5, seed=1).assign(split="test", spot_ratio=99.0)  # kullanılmamalı
    features = tmp_path / "features.csv"
    pd.concat([train, test]).to_csv(features, index=False)
    main(["--features", str(features), "--feature-set", "all", "--out", str(tmp_path / "models"),
          "--metrics", str(tmp_path / "metrics"), "--models", "logreg,knn"])

    table = pd.read_csv(tmp_path / "metrics" / "model_comparison_all.csv")
    assert list(table["model"]) == ["baseline", "logreg", "knn"]
    # ML modelleri ayrık sınıfları bulmalı (baseline'ın kuralları bu sentetik yapıya uymaz)
    assert (table.loc[table["model"] != "baseline", "cv_f1_macro"] > 0.9).all()
    assert {"cv_accuracy", "cv_f1_macro", "cv_f1_macro_fold_std"} <= set(table.columns)
    best = joblib.load(tmp_path / "models" / "all" / "best_model.joblib")
    assert best["columns"] == FEATURES and best["name"] in {"logreg", "knn"}
    assert best["model"].named_steps["scale"].n_samples_seen_ == len(train)   # yalnız train


def test_baseline_skipped_without_its_features(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MODEL_PARAM_GRIDS", {"logreg": {"clf__alpha": [1.0]}})
    features = tmp_path / "features.csv"
    _table().drop(columns=["ratio_green"]).to_csv(features, index=False)
    main(["--features", str(features), "--out", str(tmp_path / "models"),
          "--metrics", str(tmp_path / "metrics"), "--models", "logreg"])
    table = pd.read_csv(tmp_path / "metrics" / "model_comparison_all.csv")
    assert list(table["model"]) == ["logreg"]
