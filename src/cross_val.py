"""Train içi gruplu çapraz doğrulama: out-of-fold tahmin, birleşik skor ve hiperparametre araması.

Bütün yöntemler (baseline, ML modelleri, renk uzayı deneyi) aynı katları (``io_utils.group_kfold``)
ve aynı ölçütü kullanır:

- **Birleşik out-of-fold skor:** her train görüntüsü, kendisini görmemiş bir modelle (kendi
  katının dışında eğitilmiş) tahmin edilir; accuracy ve F1-macro bütün katların tahminleri
  üzerinden tek seferde hesaplanır.
- **Katlar arası std:** F1-macro'nun kat bazında standart sapması (sonucun ne kadar oynak
  olduğunu gösterir). Kat F1'i yalnız o katta bulunan sınıflar üzerinden hesaplanır.

Neden kat ortalaması değil: çekim gruplarına göre katlar çok dengesizdir (ör. bir katta 13
``ripe`` görüntü); kat ortalaması küçük katlardaki birkaç hataya fazla ağırlık verir ve bir
katta bir sınıf hiç yoksa bozulur (history.txt [42]).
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
    """Gruplu, stratified ``CV_FOLDS`` kat: (eğitim satırları, doğrulama satırları) listesi."""
    return list(group_kfold().split(np.zeros(len(y)), y, groups))


def oof_predict(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray,
                fold_list: list[tuple[np.ndarray, np.ndarray]],
                X_eval: pd.DataFrame | None = None) -> np.ndarray:
    """Her satırın out-of-fold tahmini.

    ``X_eval`` verilirse model ``X``'in eğitim satırlarıyla eğitilir ama doğrulama satırları
    ``X_eval``'den tahmin edilir. Aydınlatma testinde kullanılır: model orijinal görüntülerle
    eğitilir, parlaklığı değiştirilmiş görüntüler tahmin edilir.
    """
    X_eval = X if X_eval is None else X_eval
    prediction = np.empty(len(y), dtype=object)
    for fit_rows, val_rows in fold_list:
        fitted = clone(model).fit(X.iloc[fit_rows], y[fit_rows])
        prediction[val_rows] = fitted.predict(X_eval.iloc[val_rows])
    return prediction


def pooled_scores(y: np.ndarray, prediction: np.ndarray,
                  fold_list: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Birleşik accuracy ve F1-macro, ayrıca F1-macro'nun katlar arası standart sapması."""
    labels = list(config.CLASSES)
    per_fold = [f1_score(y[v], prediction[v], average="macro", labels=sorted(set(y[v])))
                for _, v in fold_list]
    return {"cv_accuracy": accuracy_score(y, prediction),
            "cv_f1_macro": f1_score(y, prediction, average="macro", labels=labels),
            "cv_f1_macro_fold_std": float(np.std(per_fold))}


@dataclass
class SearchResult:
    """Hiperparametre aramasının sonucu: en iyi ayar, skorları ve bütün train ile eğitilmiş model."""

    params: dict
    scores: dict[str, float]
    oof: np.ndarray
    estimator: BaseEstimator
    tried: list[dict] = field(default_factory=list)


def search(model: BaseEstimator, grid: dict[str, list], X: pd.DataFrame, y: np.ndarray,
           groups: np.ndarray) -> SearchResult:
    """Izgaradaki her ayarı birleşik out-of-fold F1-macro ile ölçer; en iyisini bütün train ile eğitir.

    Eşitlikte ızgarada önce gelen ayar seçilir (deterministik). Bütün ayarların skorları
    ``tried`` içinde döner.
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
