"""AŞAMA 4 — Sınıflandırma: ML modellerini eğitir ve kural tabanlı baseline ile karşılaştırır.

``features.csv``'nin yalnız **train** satırları kullanılır. ``--feature-set`` ile öznitelik grubu
seçilir: ``rgb``, ``hsv``, ``lab``, ``fixed`` (leke, renk oranı, doku, şekil) veya bunların
``+`` ile birleşimi (ör. ``hsv+lab``, ``rgb+fixed``); ``all`` bütün öznitelikler.

Her model ``StandardScaler`` + sınıflandırıcıdan oluşan bir ``Pipeline``'dır (ölçekleyici her
CV katında yalnız o katın eğitim kısmında öğrenilir). Hiperparametreler train içinde çekim
gruplarına göre 3-kat CV'de (``io_utils.group_kfold``, baseline ile aynı katlar) seçilir; seçim
ölçütü birleşik out-of-fold F1-macro (``cross_val``). En iyi ayar bütün train ile yeniden
eğitilir ve kaydedilir.

Test seti burada kullanılmaz; bütün yöntemler en sonda ``evaluate.py`` ile bir kez test edilir.

Kullanım::

    python -m src.train --features data/features/features.csv --feature-set all --out models/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.baseline import cross_validate as baseline_cv
from src.cross_val import SearchResult, search


def feature_columns(columns: list[str], feature_set: str) -> list[str]:
    """``feature_set``'e giren öznitelik sütunları (tablodaki sırayla).

    ``all`` meta olmayan bütün sütunlardır. Aksi hâlde ``+`` ile ayrılmış parçaların her biri
    ``config.FEATURE_PREFIXES`` anahtarı olmalıdır (``rgb``, ``hsv``, ``lab``, ``fixed``).
    """
    features = [c for c in columns if c not in config.META_COLUMNS]
    if feature_set == "all":
        return features
    prefixes: list[str] = []
    for part in feature_set.split("+"):
        if part not in config.FEATURE_PREFIXES or "+" in part:
            raise ValueError(f"Bilinmeyen öznitelik seti: {part!r} "
                             f"(seçenekler: all, {', '.join(k for k in config.FEATURE_PREFIXES if '+' not in k)})")
        prefixes.extend(config.FEATURE_PREFIXES[part])
    selected = [c for c in features if c.startswith(tuple(prefixes))]
    if not selected:
        raise ValueError(f"{feature_set!r} için tabloda sütun yok")
    return selected


def make_models() -> dict[str, Pipeline]:
    """Karşılaştırılan modeller: her biri ölçekleme + sınıflandırıcı.

    - SVM (RBF): sınıflar arası sınırı esnek, yüksek boyutta iyi çalışır.
    - kNN: mesafeye dayalı, ölçeklemeye en duyarlı model; basit bir referans.
    - Random Forest: ölçekten bağımsız, doğrusal olmayan etkileşimleri yakalar, öznitelik
      önemi verir (ablation adımında kullanılacak).
    - Logistic Regression: doğrusal, yorumlanabilir referans.
    """
    def pipe(clf) -> Pipeline:
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])

    return {
        "svm": pipe(SVC(kernel="rbf", random_state=config.SEED)),
        "knn": pipe(KNeighborsClassifier()),
        "rf": pipe(RandomForestClassifier(n_estimators=config.RF_N_ESTIMATORS,
                                          random_state=config.SEED, n_jobs=-1)),
        "logreg": pipe(LogisticRegression(max_iter=config.LOGREG_MAX_ITER)),
    }


def load_train(features_csv: Path) -> pd.DataFrame:
    """``features.csv``'nin yalnız train satırları (sıra korunur → CV katları sabit)."""
    table = pd.read_csv(features_csv)
    return table[table["split"] == "train"].reset_index(drop=True)


SCORE_COLUMNS: tuple[str, ...] = ("cv_accuracy", "cv_f1_macro", "cv_f1_macro_fold_std")


def summary_row(name: str, result: SearchResult) -> dict:
    """En iyi ayarın birleşik CV skorları ve parametreleri."""
    return {"model": name, **result.scores,
            "params": str({k.removeprefix("clf__"): v for k, v in result.params.items()})}


def main(argv: list[str] | None = None) -> None:
    """Modelleri arar, baseline ile karşılaştırır; tabloyu ve en iyi modeli kaydeder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--feature-set", default="all")
    parser.add_argument("--out", type=Path, default=config.MODELS_DIR, help="model klasörü")
    parser.add_argument("--metrics", type=Path, default=config.METRICS_DIR)
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"],
                        help="CV grupları: group_id (S1, ana) veya group_s2 (S2, duyarlılık)")
    parser.add_argument("--models", default=",".join(config.MODEL_PARAM_GRIDS),
                        help="virgülle ayrılmış model adları")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    columns = feature_columns(list(train.columns), args.feature_set)
    X, y, groups = train[columns], train["label"].to_numpy(), train[args.groups].to_numpy()
    tag = args.feature_set + ("" if args.groups == "group_id" else "_s2")
    models = make_models()
    names = args.models.split(",")
    print(f"Train {len(train)} görüntü, öznitelik seti {args.feature_set!r}: {len(columns)} sütun, "
          f"{config.CV_FOLDS} katlı gruplu CV ({args.groups})")

    rows, fitted = [], {}
    baseline_features = {feature for _, feature in config.BASELINE_RULES}
    # Baseline kendi 3 özniteliğini kullanır; karşılaştırma tablosuna yalnız "all" setinde girer.
    if args.feature_set == "all" and baseline_features <= set(train.columns):
        _, _, baseline_scores = baseline_cv(train, group_column=args.groups)
        rows.append({"model": "baseline", **baseline_scores, "params": "kural listesi, 3 eşik"})
    for name in names:
        start = time.perf_counter()
        fitted[name] = search(models[name], config.MODEL_PARAM_GRIDS[name], X, y, groups)
        rows.append(summary_row(name, fitted[name]))
        print(f"  {name:7s} F1-macro {rows[-1]['cv_f1_macro']:.3f} (kat std "
              f"{rows[-1]['cv_f1_macro_fold_std']:.3f})  ({time.perf_counter() - start:.0f} sn) "
              f"{rows[-1]['params']}")

    table = pd.DataFrame(rows).assign(feature_set=args.feature_set, groups=args.groups, n_features=len(columns))
    args.metrics.mkdir(parents=True, exist_ok=True)
    out_csv = args.metrics / f"model_comparison_{tag}.csv"
    table.to_csv(out_csv, index=False)

    model_dir = args.out / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, result in fitted.items():
        joblib.dump({"model": result.estimator, "name": name, "columns": columns,
                     "feature_set": args.feature_set, "params": result.params,
                     "cv": summary_row(name, result)}, model_dir / f"{name}.joblib")
    ml = table[table["model"].isin(fitted)]
    best = ml.loc[ml[f"cv_{config.CV_REFIT}"].idxmax(), "model"]
    joblib.dump(joblib.load(model_dir / f"{best}.joblib"), model_dir / "best_model.joblib")

    print(table[["model", *SCORE_COLUMNS]].round(3).to_string(index=False))
    print(f"En iyi model (CV {config.CV_REFIT}): {best} → {model_dir / 'best_model.joblib'}")
    print(f"Yazıldı: {out_csv}")


if __name__ == "__main__":
    main()
