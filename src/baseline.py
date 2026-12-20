"""Kural tabanlı baseline: makine öğrenmesi olmadan, üç eşikle olgunluk sınıflandırması.

Kurallar ``config.BASELINE_RULES`` sırasıyla denenir (karar listesi)::

    spot_ratio  >= t1  → overripe
    ratio_green >= t2  → unripe
    hsv_h_mean  >= t3  → semi_ripe
    aksi hâlde         → ripe

Kuralların sırası, kullanılan öznitelikler ve yönleri fiziksel gerekçeyle sabittir; veriden
yalnızca üç eşik seçilir. Amaç, ödevin zorunlu öznitelikleriyle (ortalama ton, yeşil oranı,
kahverengi leke oranı) ML olmadan ne kadar başarı elde edildiğini göstermek ve ML
modellerinin bunun ne kadar üstüne çıktığını ölçmektir.

Eşikler yalnız train görüntülerinden seçilir. Performans train içinde çekim gruplarına göre
3 katlı (``StratifiedGroupKFold``, ``group_id``) çapraz doğrulamayla ölçülür: eşikler her katta
yalnız o katın eğitim kısmından yeniden seçilir; skor birleşik out-of-fold skordur
(``cross_val``). Test seti bu betikte kullanılmaz; bütün yöntemler en sonda birlikte, bir kez
test edilir.

Kullanım::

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
    """``değer >= eşik`` kuralının dengeli doğruluğunu en büyük yapan eşik.

    Adaylar, sıralı farklı değerlerin ara noktalarıdır (ve iki uç). Dengeli doğruluk
    (duyarlılık ile özgüllüğün ortalaması) kullanılır: kalan örneklerde sınıflar dengesiz
    olduğundan düz doğruluk eşiği büyük sınıf lehine kaydırırdı. Eşitlikte en küçük eşik seçilir.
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
    """Sıralı eşik kuralları (karar listesi); scikit-learn uyumlu.

    ``fit`` her kuralın eşiğini sırayla seçer: bir kuralın eşiği, önceki kuralların
    yakalamadığı örnekler üzerinde "bu sınıf / geri kalanlar" ayrımı için seçilir. Böylece
    eşikler, tahmin sırasında kuralların gerçekten karşılaşacağı örneklere göre belirlenir.
    ``X``, ``features.csv`` sütun adlarını taşıyan bir DataFrame olmalıdır.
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
            raise RuntimeError("Önce fit çağrılmalı")
        prediction = np.full(len(X), self.default, dtype=object)
        undecided = np.ones(len(X), dtype=bool)
        for label, feature in self.rules:
            hit = undecided & (X[feature].to_numpy(dtype=float) >= self.thresholds_[feature])
            prediction[hit] = label
            undecided &= ~hit
        return prediction


def load_train(features_csv: Path) -> pd.DataFrame:
    """``features.csv``'nin yalnız train satırları."""
    table = pd.read_csv(features_csv)
    return table[table["split"] == "train"].reset_index(drop=True)


def cross_validate(train: pd.DataFrame, model: RuleBasedClassifier | None = None,
                   group_column: str = "group_id"
                   ) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    """Train içinde çekim gruplarına göre ``CV_FOLDS`` katlı, stratified CV.

    Döndürür: kat başına skorlar ve eşikler (eşiklerin katlar arası kararlılığı için), katların
    birleşik out-of-fold tahminleri (her train örneği, eşikleri kendisini görmeden seçilmiş bir
    modelle tahmin edilir) ve birleşik skorlar (``cross_val.pooled_scores``).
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
    """Satır normalize (her gerçek sınıfın yüzdesi) karışıklık matrisi, sayılarla birlikte."""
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
    """CV skorları, out-of-fold karışıklık matrisi ve tüm train'de seçilen eşikleri yazar."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"],
                        help="CV grupları: group_id (S1, ana) veya group_s2 (S2, duyarlılık)")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR,
                        help="sonuç kök klasörü (metrics/ ve figures/ altına yazar)")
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
         "default": final.default, "fit_on": f"train ({len(train)} görüntü)",
         "cv": {"groups": args.groups, "folds": config.CV_FOLDS, **pooled}},
        indent=2, ensure_ascii=False))
    plot_confusion(matrix, f"Kural tabanlı baseline — train {config.CV_FOLDS}-kat CV "
                           f"(out-of-fold, n={len(train)})", figures / f"baseline_confusion_cv{tag}.png")

    print(f"Train {len(train)} görüntü, {config.CV_FOLDS} katlı gruplu CV ({args.groups}), "
          f"birleşik out-of-fold:")
    print(f"  accuracy {pooled['cv_accuracy']:.3f}")
    print(f"  F1-macro {pooled['cv_f1_macro']:.3f} (kat std {pooled['cv_f1_macro_fold_std']:.3f})")
    print("Tüm train'de seçilen kurallar:")
    for c, f in final.rules:
        print(f"  {f} >= {final.thresholds_[f]:.4g} → {c}")
    print(f"  aksi hâlde → {final.default}")
    print("Out-of-fold karışıklık matrisi (satır: gerçek, sütun: tahmin):")
    print(pd.DataFrame(matrix, index=config.CLASSES, columns=config.CLASSES).to_string())
    print(f"Yazıldı: {metrics}/baseline_*.csv|json, {figures}/baseline_confusion_cv.png")


if __name__ == "__main__":
    main()
