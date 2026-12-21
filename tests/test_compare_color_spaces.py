"""compare_color_spaces.py tests: channel selection, experiment table, robustness, figures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.compare_color_spaces import (MASK_NONE, MASK_SHIFTED, channel_columns,
                                      compare_feature_sets, plot_comparison, plot_robustness,
                                      robustness)
from src.train import make_models

SPACES = {"rgb": "rgb_r", "hsv": "hsv_h", "lab": "lab_a"}


def _train(per_class: int = 24, seed: int = 0) -> pd.DataFrame:
    """Small table with separable classes: one channel per space + the baseline's three features."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, label in enumerate(config.CLASSES):
        for i in range(per_class):
            row = {"path": f"{label}/{i}.jpg", "label": label, "group_id": len(rows) // 3,
                   "group_s2": len(rows) // 3, "split": "train"}
            for prefix in SPACES.values():
                row[f"{prefix}_mean"] = k + rng.normal(0, 0.2)
                row[f"{prefix}_std"] = rng.normal(0, 1)
            row |= {"spot_ratio": [0.03, 0.09, 0.12, 0.86][k], "ratio_green": [0.8, 0.05, 0, 0][k],
                    "hsv_h_mean": [39.0, 26.0, 22.0, 19.0][k] + rng.normal(0, 0.3)}
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def small_grids(monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(config, "MODEL_PARAM_GRIDS", {"logreg": {"clf__alpha": [1.0]},
                                                      "knn": {"clf__n_neighbors": [3]}})
    return {k: v for k, v in make_models().items() if k in ("logreg", "knn")}


def test_channel_columns() -> None:
    columns = ["lab_a_mean", "lab_a_hist00", "lab_b_mean", "lab_l_mean"]
    assert channel_columns(columns, "lab", "a") == ["lab_a_mean", "lab_a_hist00"]
    with pytest.raises(ValueError):
        channel_columns(columns, "hsv", "h")


def test_compare_feature_sets_table(small_grids: dict) -> None:
    train = _train()
    sets = {"E1": ["rgb_r_mean", "rgb_r_std"], "E3": ["lab_a_mean", "lab_a_std"]}
    table, fitted = compare_feature_sets(train, sets, small_grids, log=False)
    assert table.iloc[0]["model"] == "baseline"
    assert set(fitted) == {("E1", "logreg"), ("E1", "knn"), ("E3", "logreg"), ("E3", "knn")}
    assert (table.loc[table["model"] != "baseline", "cv_f1_macro"] > 0.9).all()


def test_robustness_unchanged_table_reproduces_cv(small_grids: dict) -> None:
    train = _train()
    sets = {"E1": ["rgb_r_mean", "rgb_r_std"]}
    _, fitted = compare_feature_sets(train, sets, small_grids, log=False)
    dark = train.assign(rgb_r_mean=train["rgb_r_mean"] - 2)              # "darkened" channel
    result = robustness(train, sets, fitted, {(1.0, False): train, (0.6, False): dark})
    e1 = result[(result["experiment"] == "E1") & (result["model"] == "logreg")]
    original = e1[e1["mask"] == MASK_NONE]["cv_f1_macro"].iloc[0]
    same = e1[(e1["factor"] == 1.0) & (e1["mask"] == MASK_SHIFTED)]["cv_f1_macro"].iloc[0]
    shifted = e1[e1["factor"] == 0.6]["cv_f1_macro"].iloc[0]
    assert same == pytest.approx(original)                              # unchanged → same score
    assert shifted < original
    assert "baseline" in set(result["model"])


def test_figures_are_written(small_grids: dict, tmp_path: Path) -> None:
    train = _train()
    sets = {"E1": ["rgb_r_mean"], "E2": ["hsv_h_mean"], "E3": ["lab_a_mean"],
            "E4": ["hsv_h_mean", "lab_a_mean"]}
    table, fitted = compare_feature_sets(train, sets, small_grids, log=False)
    plot_comparison(table, tmp_path / "bar.png")
    plot_robustness(robustness(train, sets, fitted, {(0.6, False): train}), tmp_path / "rob.png")
    assert (tmp_path / "bar.png").stat().st_size > 0 and (tmp_path / "rob.png").stat().st_size > 0
