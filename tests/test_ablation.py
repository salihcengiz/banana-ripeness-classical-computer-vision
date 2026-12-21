"""ablation.py tests: experiment list, group mapping, feature importance, ΔF1 and an end-to-end run."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.ablation import (DESIGN_ADD, DESIGN_DROP, VARIANT_CURRENT, VARIANT_NORMALIZED,
                          ablation_design, column_group, exposure_table, group_importance,
                          leave_one_out_delta, luminance_table, main, plot_exposure,
                          plot_luminance, plot_robustness)
from src.compare_color_spaces import compare_feature_sets, robustness
from src.train import feature_columns, make_models

# One or two columns from each group; the baseline's three features (spot_ratio, ratio_green, hsv_h_mean) included
INFORMATIVE = ("rgb_r_mean", "hsv_h_mean", "lab_a_mean", "spot_ratio")
NOISE = ("rgb_r_std", "hsv_s_std", "hsv_v_std", "lab_l_std", "spot_count", "ratio_green", "ratio_yellow",
         "glcm_contrast_d1", "lbp_00", "shape_solidity")


def _table(per_class: int = 24, seed: int = 0) -> pd.DataFrame:
    """Small feature table with separable classes; groups of three, all train."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, label in enumerate(config.CLASSES):
        for i in range(per_class):
            row = {"path": f"{label}/{i}.jpg", "label": label, "group_id": len(rows) // 3,
                   "group_s2": len(rows) // 3, "split": "train"}
            row |= {c: k + rng.normal(0, 0.2) for c in INFORMATIVE}
            row |= {c: rng.normal(0, 1) for c in NOISE}
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def small_grids(monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(config, "MODEL_PARAM_GRIDS", {"logreg": {"clf__alpha": [1.0]},
                                                      "rf": {"clf__max_depth": [3]}})
    monkeypatch.setattr(config, "RF_N_ESTIMATORS", 20)
    return {k: v for k, v in make_models().items() if k in ("logreg", "rf")}


def test_design_shape_and_sets() -> None:
    design = ablation_design()
    n_groups = len(config.ABLATION_GROUPS)
    for space in config.ABLATION_SPACES:
        rows = design[design["space"] == space]
        add, drop = rows[rows["design"] == DESIGN_ADD], rows[rows["design"] == DESIGN_DROP]
        assert len(add) == n_groups + 1 and len(drop) == n_groups
        assert add.iloc[0]["feature_set"] == space
        assert add.iloc[-1]["feature_set"] == "+".join((space, *config.ABLATION_GROUPS))
        for row in drop.itertuples():                      # the dropped group is not in the set
            assert row.group not in row.feature_set.split("+")
            assert len(row.feature_set.split("+")) == n_groups


def test_design_sets_select_expected_columns() -> None:
    columns = list(_table().columns)
    assert feature_columns(columns, "lab") == ["lab_a_mean", "lab_l_std"]
    full = feature_columns(columns, "lab+spot+ratio+texture+shape")
    assert set(full) == set(feature_columns(columns, "lab+fixed"))
    no_texture = feature_columns(columns, "lab+spot+ratio+shape")
    assert set(full) - set(no_texture) == {"glcm_contrast_d1", "lbp_00"}


def test_column_group() -> None:
    assert column_group("lab_a_mean") == "color"
    assert column_group("hsv_h_hist03") == "color"
    assert column_group("spot_ratio") == "spot"
    assert column_group("ratio_green") == "ratio"
    assert column_group("glcm_energy_d3") == "texture"
    assert column_group("lbp_07") == "texture"
    assert column_group("shape_extent") == "shape"


def test_group_importance(small_grids: dict) -> None:
    train = _table()
    columns = feature_columns(list(train.columns), "lab+spot+ratio+texture+shape")
    model = small_grids["rf"].fit(train[columns], train["label"])
    table = group_importance(model, columns)
    assert list(table["group"]) == ["color", "spot", "ratio", "texture", "shape"]
    assert table["importance"].sum() == pytest.approx(1.0)
    assert list(table["n_features"]) == [2, 2, 2, 2, 1]
    # groups with informative features (colour, spot) matter more than the noise groups
    by_group = table.set_index("group")["importance_per_feature"]
    assert min(by_group["color"], by_group["spot"]) > max(by_group[["ratio", "texture", "shape"]])


def test_leave_one_out_delta() -> None:
    n = len(config.ABLATION_GROUPS)
    table = pd.DataFrame([
        {"space": "lab", "design": DESIGN_ADD, "step": n, "group": "shape", "model": "rf",
         "cv_f1_macro": 0.9},
        {"space": "lab", "design": DESIGN_DROP, "step": 0, "group": "spot", "model": "rf",
         "cv_f1_macro": 0.7},
        {"space": "lab", "design": DESIGN_DROP, "step": 1, "group": "ratio", "model": "rf",
         "cv_f1_macro": 0.95},
    ])
    delta = leave_one_out_delta(table).set_index("group")["delta_f1"]
    assert delta["spot"] == pytest.approx(0.2)
    assert delta["ratio"] == pytest.approx(-0.05)


def test_main_writes_outputs(small_grids: dict, monkeypatch: pytest.MonkeyPatch,
                             tmp_path: Path) -> None:
    monkeypatch.setattr(config, "ABLATION_SPACES", ("hsv", "lab"))
    features = tmp_path / "features.csv"
    _table().to_csv(features, index=False)
    main(["--features", str(features), "--out", str(tmp_path), "--skip-robustness"])
    table = pd.read_csv(tmp_path / "metrics" / "ablation.csv")
    n_sets = (len(config.ABLATION_GROUPS) + 1) + len(config.ABLATION_GROUPS)
    assert len(table) == 2 * n_sets * 2 + 1                 # space × set × model + baseline
    assert set(table["space"].dropna()) == {"hsv", "lab"}
    importance = pd.read_csv(tmp_path / "metrics" / "feature_importance.csv")
    assert set(importance["space"]) == {"hsv", "lab"}
    assert (tmp_path / "metrics" / "ablation_luminance.csv").is_file()
    for name in ("ablation_cumulative", "ablation_leave_one_out", "feature_importance"):
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 0


def test_robustness_figure(small_grids: dict, monkeypatch: pytest.MonkeyPatch,
                           tmp_path: Path) -> None:
    monkeypatch.setattr(config, "ABLATION_SPACES", ("lab",))
    train = _table()
    design = ablation_design()
    sets = {fs: feature_columns(list(train.columns), fs) for fs in design["feature_set"].unique()}
    scores, fitted = compare_feature_sets(train, sets, small_grids, log=False)
    table = design.merge(scores.rename(columns={"experiment": "feature_set"}), on="feature_set")
    dark = train.assign(lab_a_mean=train["lab_a_mean"] - 2)
    shifted = {(0.6, False): dark, (1.4, False): train}
    plot_robustness(robustness(train, sets, fitted, shifted), table, tmp_path / "rob.png")
    assert (tmp_path / "rob.png").stat().st_size > 0


def test_luminance_sets_drop_only_brightness_channel() -> None:
    columns = list(_table().columns)
    assert "hsv_v_std" in feature_columns(columns, "hsv")
    assert set(feature_columns(columns, "hsv")) - set(feature_columns(columns, "hsv_hs")) == {"hsv_v_std"}
    assert set(feature_columns(columns, "lab")) - set(feature_columns(columns, "lab_ab")) == {"lab_l_std"}
    assert set(config.LUMINANCE_EXPERIMENTS.values()) >= {"hsv_hs", "lab_ab", "hsv_hs+fixed", "lab_ab+fixed"}


def test_luminance_table_and_figure(small_grids: dict, tmp_path: Path) -> None:
    train = _table()
    dark = train.assign(hsv_v_std=train["hsv_v_std"] - 2, lab_l_std=train["lab_l_std"] - 2)
    table = luminance_table(train, small_grids, {(0.6, False): dark})
    assert "baseline" not in set(table["model"])
    flags = table.drop_duplicates("experiment").set_index("experiment")
    assert flags.loc["hsv-V", ["space", "luminance", "fixed"]].tolist() == ["hsv", False, False]
    # "lab + sabit" is a CSV identifier (config.LUMINANCE_EXPERIMENTS); figures show "lab + fixed"
    assert flags.loc["lab + sabit", ["space", "luminance", "fixed"]].tolist() == ["lab", True, True]
    assert set(table["factor"]) == {0.6, 1.0}
    base = pd.DataFrame({"factor": [0.6, 1.0], "cv_f1_macro": [0.8, 0.9]})
    plot_luminance(table, base, tmp_path / "lum.png")
    assert (tmp_path / "lum.png").stat().st_size > 0


def test_exposure_table_and_figure(small_grids: dict, monkeypatch: pytest.MonkeyPatch,
                                   tmp_path: Path) -> None:
    monkeypatch.setattr(config, "EXPOSURE_EXPERIMENTS", ("hsv", "lab+fixed"))
    train = _table()
    norm = train.assign(hsv_v_std=train["hsv_v_std"] * 0.5)
    dark = train.assign(lab_a_mean=train["lab_a_mean"] - 2)
    table = exposure_table(train, norm, small_grids, {(0.6, False): dark}, {(0.6, False): norm})
    assert set(table["variant"]) == {VARIANT_CURRENT, VARIANT_NORMALIZED}
    assert set(table["factor"]) == {0.6, 1.0}
    assert set(table.loc[table["model"] != "baseline", "experiment"]) == {"hsv", "lab+fixed"}
    flags = table[table["model"] != "baseline"].drop_duplicates("experiment").set_index("experiment")
    assert flags.loc["lab+fixed", ["space", "fixed"]].tolist() == ["lab", True]
    # Robustness measured on an unchanged table must give exactly the original CV score
    same = table[(table["variant"] == VARIANT_NORMALIZED)].pivot_table(
        index=["experiment", "model"], columns="factor", values="cv_f1_macro")
    assert np.allclose(same[0.6], same[1.0])
    plot_exposure(table, tmp_path / "exp.png")
    assert (tmp_path / "exp.png").stat().st_size > 0


def test_exposure_table_rejects_misaligned_tables(small_grids: dict) -> None:
    train = _table()
    with pytest.raises(ValueError, match="same order"):
        exposure_table(train, train.iloc[::-1].reset_index(drop=True), small_grids, None, None)


def test_main_exposure_only(small_grids: dict, tmp_path: Path,
                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "EXPOSURE_EXPERIMENTS", ("hsv",))
    features, expnorm = tmp_path / "features.csv", tmp_path / "features_expnorm.csv"
    _table().to_csv(features, index=False)
    _table(seed=1).to_csv(expnorm, index=False)
    main(["--features", str(features), "--features-expnorm", str(expnorm), "--out", str(tmp_path),
          "--skip-robustness", "--exposure-only"])
    table = pd.read_csv(tmp_path / "metrics" / "ablation_exposure.csv")
    assert len(table) == 2 * (2 + 1)                    # table × (model + baseline)
    assert not (tmp_path / "metrics" / "ablation.csv").exists()
