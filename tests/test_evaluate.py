"""evaluate.py tests — synthetic data only (the real test set is never used here).

Measures (McNemar, Holm, score without blue background), freeze check, train-only selection,
overwrite protection and end-to-end outputs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.ablation import VARIANT_CURRENT, VARIANT_NORMALIZED
from src.compare_color_spaces import compare_feature_sets
from src.evaluate import RESULT_FILE, check_frozen, evaluate, holm, main, mcnemar_exact, scores
from src.extract_features import brightness_csv
from src.train import feature_columns, make_models

INFORMATIVE = ("rgb_r_mean", "hsv_h_mean", "lab_a_mean", "spot_ratio", "ratio_green")
NOISE = ("rgb_g_std", "hsv_s_std", "lab_l_std", "glcm_contrast_d1", "lbp_00", "shape_solidity")
EXPERIMENTS = {"E1": "rgb", "E2": "hsv", "E3": "lab", "E5-lab": "lab+fixed", "all": "all"}
BLUE = sorted(config.BLUE_BACKGROUND_FILES)


def _table(seed: int = 0, noise: float = 0.3) -> pd.DataFrame:
    """24 train + 8 test rows per class; two unripe test rows carry blue-background file names."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, label in enumerate(config.CLASSES):
        for i in range(32):
            split = "test" if i >= 24 else "train"
            path = BLUE[i - 24] if (label == "unripe" and i in (24, 25)) else f"{label}/{i}.jpg"
            row = {"path": path, "label": label, "group_id": len(rows) // 4,
                   "group_s2": len(rows) // 4, "split": split}
            row |= {c: k + rng.normal(0, noise) for c in INFORMATIVE}
            row |= {c: rng.normal(0, 1) for c in NOISE}
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Small grid, five experiments; the frozen list is set to this synthetic data's train CV choice."""
    monkeypatch.setattr(config, "MODEL_PARAM_GRIDS", {"logreg": {"clf__alpha": [1.0]},
                                                      "rf": {"clf__max_depth": [3]}})
    monkeypatch.setattr(config, "RF_N_ESTIMATORS", 20)
    monkeypatch.setattr(config, "COLOR_SPACE_EXPERIMENTS", EXPERIMENTS)
    models = {k: v for k, v in make_models().items() if k in ("logreg", "rf")}
    train = _table()
    train = train[train["split"] == "train"].reset_index(drop=True)
    sets = {n: feature_columns(list(train.columns), fs) for n, fs in EXPERIMENTS.items()}
    cv, _ = compare_feature_sets(train, sets, models, log=False)
    ml = cv[cv["model"] != "baseline"]
    best = ml.loc[ml.groupby("experiment")["cv_f1_macro"].idxmax()]
    monkeypatch.setattr(config, "TEST_BEST_MODELS", dict(zip(best["experiment"], best["model"])))
    top = ml.loc[ml["cv_f1_macro"].idxmax()]
    monkeypatch.setattr(config, "TEST_MAIN_MODEL", (top["experiment"], top["model"]))
    monkeypatch.setattr(config, "TEST_EXPOSURE_EXPERIMENTS", ("E5-lab",))
    return models


# --- measures ---

def test_mcnemar_exact_known_values() -> None:
    y = np.array(["a"] * 10)
    a = y.copy()
    b = np.array(["a"] * 4 + ["x"] * 6)                     # B wrong on 6 samples, A right on all
    result = mcnemar_exact(y, a, b)
    assert (result["b_only_a_right"], result["c_only_b_right"]) == (6, 0)
    assert result["p_value"] == pytest.approx(2 * 0.5 ** 6)
    assert mcnemar_exact(y, b, a)["p_value"] == pytest.approx(result["p_value"])   # symmetric
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0                                # no disagreement


def test_holm_adjustment() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([0.001]) == pytest.approx([0.001])


def test_scores_exclude_blue_background() -> None:
    y = np.array(["unripe", "unripe", "ripe", "ripe"])
    prediction = np.array(["ripe", "unripe", "ripe", "ripe"])   # the only error is on the blue-background frame
    blue = np.array([True, False, False, False])
    result = scores(y, prediction, blue)
    assert result["test_accuracy"] == pytest.approx(0.75)
    assert result["test_accuracy_noblue"] == pytest.approx(1.0)


# --- freeze check ---

def test_check_frozen_accepts_matching_and_rejects_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "TEST_BEST_MODELS", {"E1": "rf", "E3": "knn"})
    monkeypatch.setattr(config, "TEST_MAIN_MODEL", ("E3", "knn"))
    table = pd.DataFrame({"experiment": ["baseline", "E1", "E1", "E3", "E3"],
                          "model": ["baseline", "rf", "knn", "rf", "knn"],
                          "cv_f1_macro": [0.99, 0.8, 0.7, 0.85, 0.9]})
    check_frozen(table)                                   # baseline does not count even if highest
    changed = table.assign(cv_f1_macro=[0.99, 0.7, 0.8, 0.85, 0.9])
    with pytest.raises(RuntimeError, match="frozen"):
        check_frozen(changed)                             # the best of E1 became knn
    monkeypatch.setattr(config, "TEST_MAIN_MODEL", ("E1", "rf"))
    with pytest.raises(RuntimeError, match="Highest"):
        check_frozen(table)
    with pytest.raises(RuntimeError, match="frozen"):
        check_frozen(table[table["experiment"] != "E3"])  # experiment missing


def test_real_frozen_plan_is_consistent() -> None:
    # Real config: the frozen list matches the experiment names and the McNemar / lighting lists
    assert set(config.TEST_BEST_MODELS) == set(config.COLOR_SPACE_EXPERIMENTS)
    assert set(config.TEST_BEST_MODELS.values()) <= set(config.MODEL_PARAM_GRIDS)
    assert config.TEST_BEST_MODELS[config.TEST_MAIN_MODEL[0]] == config.TEST_MAIN_MODEL[1]
    names = set(config.COLOR_SPACE_EXPERIMENTS) | {"main", "baseline"}
    assert all(a in names and b in names for a, b in config.TEST_MCNEMAR_PAIRS)
    assert set(config.TEST_ROBUSTNESS_EXPERIMENTS) <= set(config.COLOR_SPACE_EXPERIMENTS)
    assert set(config.TEST_EXPOSURE_EXPERIMENTS) <= set(config.COLOR_SPACE_EXPERIMENTS)


# --- evaluation ---

def _shifted(table: pd.DataFrame, delta: float) -> dict[float, pd.DataFrame]:
    return {k: table.assign(lab_a_mean=table["lab_a_mean"] + delta * (1 - k))
            for k in config.BRIGHTNESS_FACTORS}


def test_selection_uses_only_train(small: dict) -> None:
    table = _table()
    shuffled = table.copy()
    test_rows = shuffled["split"] == "test"
    shuffled.loc[test_rows, "label"] = shuffled.loc[test_rows, "label"].sample(
        frac=1, random_state=1).to_numpy()                # test labels shuffled
    a = evaluate(table, small, {}, None, {})
    b = evaluate(shuffled, small, {}, None, {})
    assert a["cv"]["cv_f1_macro"].tolist() == b["cv"]["cv_f1_macro"].tolist()
    assert a["cv"]["params"].tolist() == b["cv"]["params"].tolist()
    assert (a["detail"]["main"] == b["detail"]["main"]).all()      # predictions do not depend on labels


def test_evaluate_tables(small: dict) -> None:
    table = _table()
    result = evaluate(table, small, _shifted(table, 3.0), table.copy(), _shifted(table, 0.0))
    score = result["scores"]
    assert len(score) == len(EXPERIMENTS) * 2 + 1                  # experiment × model + baseline
    assert score["main"].sum() == 1 and score.loc[score["main"], "selected"].all()
    assert (score.groupby("experiment")["selected"].sum() == 1).all()
    assert len(result["detail"]) == (table["split"] == "test").sum()
    assert result["detail"]["blue"].sum() == 2
    mc = result["mcnemar"]
    assert len(mc) == len(config.TEST_MCNEMAR_PAIRS)
    assert (mc["p_holm"] >= mc["p_value"] - 1e-12).all()
    robust = result["robustness"]
    assert set(robust["variant"]) == {VARIANT_CURRENT, VARIANT_NORMALIZED}
    assert set(robust["factor"]) == {1.0, *config.BRIGHTNESS_FACTORS}
    original = robust[(robust["variant"] == VARIANT_CURRENT) & (robust["factor"] == 1.0)]
    for row in original.itertuples():                              # rows with k = 1 = test score
        expected = score[(score["experiment"] == row.experiment) & (score["model"] == row.model)]
        assert row.test_f1_macro == pytest.approx(expected["test_f1_macro"].iloc[0])
    # With unchanged normalized tables every k must give the same score
    norm = robust[robust["variant"] == VARIANT_NORMALIZED].groupby(["experiment", "model"])["test_f1_macro"]
    assert (norm.nunique() == 1).all()


def test_misaligned_shifted_table_is_rejected(small: dict) -> None:
    table = _table()
    bad = {0.6: table.assign(label=table["label"].sample(frac=1, random_state=0).to_numpy())}
    with pytest.raises(ValueError, match="do not match"):
        evaluate(table, small, bad, None, {})


# --- end to end ---

def _write_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path)
    table = _table()
    features, expnorm = tmp_path / "features.csv", tmp_path / "features_expnorm.csv"
    table.to_csv(features, index=False)
    table.to_csv(expnorm, index=False)
    for norm in (False, True):
        for k, t in _shifted(table, 2.0).items():
            t.to_csv(brightness_csv(k, False, norm), index=False)
    return features, expnorm


def test_main_writes_outputs_and_refuses_second_run(small: dict, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    features, expnorm = _write_inputs(tmp_path, monkeypatch)
    out = tmp_path / "test"
    argv = ["--features", str(features), "--features-expnorm", str(expnorm), "--out", str(out),
            "--raw", str(tmp_path / "raw"), "--main-model", str(tmp_path / "missing.joblib")]
    monkeypatch.setattr("src.evaluate.make_models", lambda: small)
    main(argv)
    for name in (RESULT_FILE, "mcnemar.csv", "test_robustness.csv", "test_predictions.csv",
                 "confusion_main.csv", "confusion_baseline_noblue.csv", "classification_report.txt",
                 "run_info.json"):
        assert (out / name).is_file(), name
    for name in ("confusion_main", "confusion_baseline", "misclassified_main",
                 "misclassified_baseline", "test_robustness"):
        assert (out / f"{name}.png").stat().st_size > 0, name
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert info["n_test"] == 32 and info["n_test_blue"] == 2
    assert "scikit-learn" in info["packages"] and "evaluate.py" in info["code_md5"]
    assert len(info["features_md5"]) == 32
    # Second run: refused without --force, the result file does not change
    before = (out / RESULT_FILE).read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        main(argv)
    assert (out / RESULT_FILE).read_bytes() == before
