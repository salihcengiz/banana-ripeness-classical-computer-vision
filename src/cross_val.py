"""Grouped cross-validation inside the training set: out-of-fold prediction, pooled score and
hyperparameter search.

All methods (baseline, ML models, colour space experiment) use the same folds
(``io_utils.group_kfold``) and the same metric:

- **Pooled out-of-fold score:** every training image is predicted by a model that has not seen
  it (trained outside its own fold); accuracy and macro-F1 are computed once over the
  predictions of all folds.
- **Fold std:** standard deviation of the per-fold macro-F1 (shows how unstable the result is).
  A fold's F1 uses only the classes present in that fold.

Why not the mean over folds: folds built from shooting groups are very unbalanced (e.g. 13
``ripe`` images in one fold); the fold mean gives too much weight to a few errors in small
folds and breaks if a class is missing from a fold (history.txt [42]).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid

from src import config
from src.io_utils import group_kfold


def folds(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped, stratified ``CV_FOLDS`` folds: list of (training rows, validation rows)."""
    return list(group_kfold().split(np.zeros(len(y)), y, groups))


def oof_predict(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray,
                fold_list: list[tuple[np.ndarray, np.ndarray]],
                X_eval: pd.DataFrame | None = None) -> np.ndarray:
    """Out-of-fold prediction for every row.

    If ``X_eval`` is given, the model is trained on the training rows of ``X`` but the
    validation rows are predicted from ``X_eval``. Used by the illumination test: the model is
    trained on the original images and images with changed brightness are predicted.
    """
    X_eval = X if X_eval is None else X_eval
    prediction = np.empty(len(y), dtype=object)
    for fit_rows, val_rows in fold_list:
        fitted = clone(model).fit(X.iloc[fit_rows], y[fit_rows])
        prediction[val_rows] = fitted.predict(X_eval.iloc[val_rows])
    return prediction


def pooled_scores(y: np.ndarray, prediction: np.ndarray,
                  fold_list: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Pooled accuracy and macro-F1, plus the standard deviation of macro-F1 across folds."""
    labels = list(config.CLASSES)
    per_fold = [f1_score(y[v], prediction[v], average="macro", labels=sorted(set(y[v])))
                for _, v in fold_list]
    return {"cv_accuracy": accuracy_score(y, prediction),
            "cv_f1_macro": f1_score(y, prediction, average="macro", labels=labels),
            "cv_f1_macro_fold_std": float(np.std(per_fold))}


@dataclass
class SearchResult:
    """Result of a hyperparameter search: best setting, its scores and the model trained on the
    whole training set."""

    params: dict
    scores: dict[str, float]
    oof: np.ndarray
    estimator: BaseEstimator
    tried: list[dict] = field(default_factory=list)


def search(model: BaseEstimator, grid: dict[str, list], X: pd.DataFrame, y: np.ndarray,
           groups: np.ndarray) -> SearchResult:
    """Score every setting in the grid with pooled out-of-fold macro-F1; train the best one on
    the whole training set.

    On a tie the setting that comes first in the grid wins (deterministic). The scores of all
    settings are returned in ``tried``.
    """
    fold_list = folds(y, groups)
    best: SearchResult | None = None
    tried = []
    for params in ParameterGrid(grid):
        candidate = clone(model).set_params(**params)
        prediction = oof_predict(candidate, X, y, fold_list)
        scores = pooled_scores(y, prediction, fold_list)
        tried.append({**params, **scores})
        if best is None or scores[f"cv_{config.CV_REFIT}"] > best.scores[f"cv_{config.CV_REFIT}"]:
            best = SearchResult(params, scores, prediction, candidate)
    best.estimator = clone(best.estimator).fit(X, y)
    best.tried = tried
    return best
