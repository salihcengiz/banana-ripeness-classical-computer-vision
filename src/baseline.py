"""Rule-based baseline: ripeness classification with three thresholds, without machine learning.

The rules are tried in the order of ``config.BASELINE_RULES`` (decision list)::

    spot_ratio  >= t1  → overripe
    ratio_green >= t2  → unripe
    hsv_h_mean  >= t3  → semi_ripe
    otherwise          → ripe

The order of the rules, the features used and their directions are fixed by physical
reasoning; only the three thresholds are chosen from the data. The aim is to show how far the
assignment's required features (mean hue, green ratio, brown spot ratio) get without ML, and to
measure how much the ML models add on top.

Thresholds are chosen from the training images only. Performance is measured with 3-fold
cross-validation by shooting groups inside the training set (``StratifiedGroupKFold``,
``group_id``): the thresholds are chosen again in each fold from that fold's training part only;
the score is the pooled out-of-fold score (``cross_val``). The test set is not used in this
script; all methods are tested together once at the end.

Usage::

    python -m src.baseline --features data/features/features.csv --out results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import config
from src.cross_val import folds, pooled_scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def best_threshold(values: np.ndarray, positive: np.ndarray) -> float:
    """Threshold that maximizes the balanced accuracy of the rule ``value >= threshold``.

    The candidates are the midpoints between the sorted distinct values (and the two ends).
    Balanced accuracy (mean of sensitivity and specificity) is used: the remaining examples are
    unbalanced, so plain accuracy would shift the threshold in favour of the large class. On a
    tie the smallest threshold is chosen.
    """
    values = np.asarray(values, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    if positive.all() or not positive.any():
        return -np.inf if positive.all() else np.inf
    unique = np.unique(values)
    candidates = np.concatenate([[unique[0]], (unique[:-1] + unique[1:]) / 2, [np.inf]])
    predicted = values[None, :] >= candidates[:, None]
    sensitivity = (predicted & positive).sum(axis=1) / positive.sum()
    specificity = (~predicted & ~positive).sum(axis=1) / (~positive).sum()
    return float(candidates[np.argmax((sensitivity + specificity) / 2)])


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):
    """Ordered threshold rules (decision list); scikit-learn compatible.

    ``fit`` chooses the threshold of each rule in turn: a rule's threshold is chosen for the
    "this class / the rest" split on the examples the previous rules did not catch. The
    thresholds are thus set on the examples the rules will actually meet at prediction time.
    ``X`` must be a DataFrame with the ``features.csv`` column names.
    """

    def __init__(self, rules: tuple[tuple[str, str], ...] = config.BASELINE_RULES,
                 default: str = config.BASELINE_DEFAULT) -> None:
        self.rules = rules
        self.default = default

    def fit(self, X: pd.DataFrame, y) -> "RuleBasedClassifier":
        y = np.asarray(y)
        remaining = np.ones(len(X), dtype=bool)
        self.thresholds_: dict[str, float] = {}
        for label, feature in self.rules:
            values = X[feature].to_numpy(dtype=float)
            threshold = best_threshold(values[remaining], y[remaining] == label)
            self.thresholds_[feature] = threshold
            remaining &= ~(values >= threshold)
        self.classes_ = np.array(sorted({label for label, _ in self.rules} | {self.default}))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("fit must be called first")
        prediction = np.full(len(X), self.default, dtype=object)
        undecided = np.ones(len(X), dtype=bool)
        for label, feature in self.rules:
            hit = undecided & (X[feature].to_numpy(dtype=float) >= self.thresholds_[feature])
            prediction[hit] = label
            undecided &= ~hit
        return prediction


def load_train(features_csv: Path) -> pd.DataFrame:
    """Only the training rows of ``features.csv``."""
    table = pd.read_csv(features_csv)
    return table[table["split"] == "train"].reset_index(drop=True)


def cross_validate(train: pd.DataFrame, model: RuleBasedClassifier | None = None,
                   group_column: str = "group_id"
                   ) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    """Stratified ``CV_FOLDS``-fold CV by shooting groups inside the training set.

    Returns: per-fold scores and thresholds (for the stability of the thresholds across folds),
    the pooled out-of-fold predictions (every training example is predicted by a model whose
    thresholds were chosen without it) and the pooled scores (``cross_val.pooled_scores``).
    """
    model = model or RuleBasedClassifier()
    y, groups = train["label"].to_numpy(), train[group_column].to_numpy()
    fold_list = folds(y, groups)
    oof = np.empty(len(train), dtype=object)
    rows = []
    for k, (fit_rows, val_rows) in enumerate(fold_list):
        fitted = RuleBasedClassifier(model.rules, model.default).fit(train.iloc[fit_rows], y[fit_rows])
        predicted = fitted.predict(train.iloc[val_rows])
        oof[val_rows] = predicted
        rows.append({"fold": k, "n_val": len(val_rows),
                     "accuracy": accuracy_score(y[val_rows], predicted),
                     "f1_macro": f1_score(y[val_rows], predicted, average="macro",
                                          labels=list(config.CLASSES)),
                     **{f"t_{f}": t for f, t in fitted.thresholds_.items()}})
    return pd.DataFrame(rows), oof, pooled_scores(y, oof, fold_list)


def plot_confusion(matrix: np.ndarray, title: str, path: Path) -> None:
    """Row-normalized (percentage of each true class) confusion matrix, with counts."""
    norm = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(config.CLASSES))
    ax.set_xticks(ticks, config.CLASSES, rotation=30, ha="right")
    ax.set_yticks(ticks, config.CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in ticks:
        for j in ticks:
            ax.text(j, i, f"{matrix[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Write the CV scores, the out-of-fold confusion matrix and the thresholds chosen on the
    whole training set."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"],
                        help="CV groups: group_id (S1, main) or group_s2 (S2, sensitivity)")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR,
                        help="results root folder (writes under metrics/ and figures/)")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    scores, oof, pooled = cross_validate(train, group_column=args.groups)
    tag = "" if args.groups == "group_id" else "_s2"
    final = RuleBasedClassifier().fit(train, train["label"])
    matrix = confusion_matrix(train["label"], oof, labels=list(config.CLASSES))

    metrics, figures = args.out / "metrics", args.out / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    scores.to_csv(metrics / f"baseline_cv{tag}.csv", index=False)
    pd.DataFrame(matrix, index=config.CLASSES, columns=config.CLASSES).to_csv(
        metrics / f"baseline_confusion_cv{tag}.csv")
    (metrics / f"baseline_rules{tag}.json").write_text(json.dumps(
        {"rules": [{"class": c, "feature": f, "threshold": final.thresholds_[f]}
                   for c, f in final.rules],
         "default": final.default, "fit_on": f"train ({len(train)} images)",
         "cv": {"groups": args.groups, "folds": config.CV_FOLDS, **pooled}},
        indent=2, ensure_ascii=False))
    plot_confusion(matrix, f"Rule-based baseline — training {config.CV_FOLDS}-fold CV "
                           f"(out-of-fold, n={len(train)})", figures / f"baseline_confusion_cv{tag}.png")

    print(f"Training {len(train)} images, {config.CV_FOLDS}-fold grouped CV ({args.groups}), "
          f"pooled out-of-fold:")
    print(f"  accuracy {pooled['cv_accuracy']:.3f}")
    print(f"  F1-macro {pooled['cv_f1_macro']:.3f} (fold std {pooled['cv_f1_macro_fold_std']:.3f})")
    print("Rules chosen on the whole training set:")
    for c, f in final.rules:
        print(f"  {f} >= {final.thresholds_[f]:.4g} → {c}")
    print(f"  otherwise → {final.default}")
    print("Out-of-fold confusion matrix (rows: true, columns: predicted):")
    print(pd.DataFrame(matrix, index=config.CLASSES, columns=config.CLASSES).to_string())
    print(f"Written: {metrics}/baseline_*.csv|json, {figures}/baseline_confusion_cv.png")


if __name__ == "__main__":
    main()
