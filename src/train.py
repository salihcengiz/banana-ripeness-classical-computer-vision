"""STAGE 4 — Classification: trains the ML models and compares them with the rule-based baseline.

Only the **training** rows of ``features.csv`` are used. ``--feature-set`` selects the feature
group: ``rgb``, ``hsv``, ``lab``, ``fixed`` (spots, colour ratios, texture, shape) or a ``+``
combination of these (e.g. ``hsv+lab``, ``rgb+fixed``); ``all`` means every feature.

Each model is a ``Pipeline`` of ``StandardScaler`` + classifier (the scaler is learned in each CV
fold from that fold's training part only). Hyperparameters are chosen inside the training set
with 3-fold CV by shooting groups (``io_utils.group_kfold``, the same folds as the baseline);
the selection metric is the pooled out-of-fold macro-F1 (``cross_val``). The best setting is
trained again on the whole training set and saved.

The test set is not used here; all methods are tested once at the end with ``evaluate.py``.

Usage::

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
    """Feature columns that belong to ``feature_set`` (in table order).

    ``all`` is every non-meta column. Otherwise each ``+``-separated part must be a key of
    ``config.FEATURE_PREFIXES`` (``rgb``, ``hsv``, ``lab``, ``fixed``).
    """
    features = [c for c in columns if c not in config.META_COLUMNS]
    if feature_set == "all":
        return features
    prefixes: list[str] = []
    for part in feature_set.split("+"):
        if part not in config.FEATURE_PREFIXES or "+" in part:
            raise ValueError(f"Unknown feature set: {part!r} "
                             f"(options: all, {', '.join(k for k in config.FEATURE_PREFIXES if '+' not in k)})")
        prefixes.extend(config.FEATURE_PREFIXES[part])
    selected = [c for c in features if c.startswith(tuple(prefixes))]
    if not selected:
        raise ValueError(f"No columns in the table for {feature_set!r}")
    return selected


def make_models() -> dict[str, Pipeline]:
    """The compared models: each is scaling + classifier.

    - SVM (RBF): flexible boundary between classes, works well in high dimensions.
    - kNN: distance-based, the model most sensitive to scaling; a simple reference.
    - Random Forest: scale-independent, captures non-linear interactions, gives feature
      importance (used in the ablation step).
    - Logistic Regression: linear, interpretable reference.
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
    """Only the training rows of ``features.csv`` (order kept → CV folds fixed)."""
    table = pd.read_csv(features_csv)
    return table[table["split"] == "train"].reset_index(drop=True)


SCORE_COLUMNS: tuple[str, ...] = ("cv_accuracy", "cv_f1_macro", "cv_f1_macro_fold_std")


def summary_row(name: str, result: SearchResult) -> dict:
    """Pooled CV scores and parameters of the best setting."""
    return {"model": name, **result.scores,
            "params": str({k.removeprefix("clf__"): v for k, v in result.params.items()})}


def main(argv: list[str] | None = None) -> None:
    """Search the models, compare them with the baseline; save the table and the best model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--feature-set", default="all")
    parser.add_argument("--out", type=Path, default=config.MODELS_DIR, help="model folder")
    parser.add_argument("--metrics", type=Path, default=config.METRICS_DIR)
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"],
                        help="CV groups: group_id (S1, main) or group_s2 (S2, sensitivity)")
    parser.add_argument("--models", default=",".join(config.MODEL_PARAM_GRIDS),
                        help="comma-separated model names")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    columns = feature_columns(list(train.columns), args.feature_set)
    X, y, groups = train[columns], train["label"].to_numpy(), train[args.groups].to_numpy()
    tag = args.feature_set + ("" if args.groups == "group_id" else "_s2")
    models = make_models()
    names = args.models.split(",")
    print(f"Training {len(train)} images, feature set {args.feature_set!r}: {len(columns)} columns, "
          f"{config.CV_FOLDS}-fold grouped CV ({args.groups})")

    rows, fitted = [], {}
    baseline_features = {feature for _, feature in config.BASELINE_RULES}
    # The baseline uses its own 3 features; it enters the comparison table only for the "all" set.
    if args.feature_set == "all" and baseline_features <= set(train.columns):
        _, _, baseline_scores = baseline_cv(train, group_column=args.groups)
        rows.append({"model": "baseline", **baseline_scores, "params": "rule list, 3 thresholds"})
    for name in names:
        start = time.perf_counter()
        fitted[name] = search(models[name], config.MODEL_PARAM_GRIDS[name], X, y, groups)
        rows.append(summary_row(name, fitted[name]))
        print(f"  {name:7s} F1-macro {rows[-1]['cv_f1_macro']:.3f} (fold std "
              f"{rows[-1]['cv_f1_macro_fold_std']:.3f})  ({time.perf_counter() - start:.0f} s) "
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
    print(f"Best model (CV {config.CV_REFIT}): {best} → {model_dir / 'best_model.joblib'}")
    print(f"Written: {out_csv}")


if __name__ == "__main__":
    main()
