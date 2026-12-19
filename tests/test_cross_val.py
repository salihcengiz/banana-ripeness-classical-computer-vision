"""cross_val.py testleri: birleşik skor, out-of-fold tahmin, farklı doğrulama girdisi, arama."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.cross_val import folds, oof_predict, pooled_scores, search


def _data(per_class: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.repeat(list(config.CLASSES), per_class)
    X = pd.DataFrame({"a": np.repeat(np.arange(4.0), per_class) + rng.normal(0, 0.2, len(y)),
                      "b": rng.normal(0, 1, len(y))})
    groups = np.arange(len(y)) // 3                                     # üçlü gruplar
    return X, y, groups


def test_pooled_is_computed_over_all_predictions() -> None:
    y = np.array(["unripe", "unripe", "ripe", "ripe"])
    pred = np.array(["unripe", "ripe", "ripe", "ripe"])
    fold_list = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]
    scores = pooled_scores(y, pred, fold_list)
    assert scores["cv_accuracy"] == pytest.approx(0.75)
    # Kat F1'i yalnız o katta bulunan sınıflarla hesaplanır: 1. kat yalnız unripe (F1 2/3),
    # 2. kat yalnız ripe (F1 1,0).
    assert scores["cv_f1_macro_fold_std"] == pytest.approx(np.std([2 / 3, 1.0]))


def test_oof_predict_never_trains_on_the_predicted_row() -> None:
    X, y, groups = _data()
    fold_list = folds(y, groups)
    prediction = oof_predict(DummyClassifier(strategy="most_frequent"), X, y, fold_list)
    assert len(prediction) == len(y) and all(p in config.CLASSES for p in prediction)
    for fit_rows, val_rows in fold_list:
        assert not set(groups[fit_rows]) & set(groups[val_rows])         # gruplar bölünmez


def test_oof_predict_uses_x_eval_for_validation_rows() -> None:
    X, y, groups = _data()
    fold_list = folds(y, groups)
    model = Pipeline([("s", StandardScaler()), ("c", LogisticRegression())])
    clean = pooled_scores(y, oof_predict(model, X, y, fold_list), fold_list)["cv_f1_macro"]
    shifted = X.assign(a=X["a"] + 3)                                     # doğrulamada kaydırılmış girdi
    worse = pooled_scores(y, oof_predict(model, X, y, fold_list, shifted), fold_list)["cv_f1_macro"]
    assert clean > 0.9 and worse < clean


def test_search_picks_best_params_and_refits_on_all_rows() -> None:
    X, y, groups = _data()
    model = Pipeline([("s", StandardScaler()), ("clf", LogisticRegression())])
    result = search(model, {"clf__alpha": [1e6, 1.0]}, X, y, groups)
    assert result.params == {"clf__alpha": 1.0}                         # çok güçlü düzenlileştirme kötü
    assert len(result.tried) == 2 and result.scores["cv_f1_macro"] > 0.9
    assert result.estimator.named_steps["s"].n_samples_seen_ == len(y)
