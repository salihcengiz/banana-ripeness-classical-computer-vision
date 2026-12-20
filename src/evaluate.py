"""Son test: dondurulmuş protokolle test setinin tek değerlendirmesi (history [53]).

Test seti yalnız burada ve bir kez kullanılır. Hiçbir seçim test üzerinde yapılmaz:

1. Her deney (``config.COLOR_SPACE_EXPERIMENTS``) × model için hiperparametreler train içinde,
   renk uzayı deneyindeki aramanın aynısıyla seçilir ve model bütün train ile eğitilir
   (``compare_color_spaces.compare_feature_sets``). Kural tabanlı model de yalnız train ile.
2. **Donma kontrolü:** her deneyin train CV'deki en iyi modeli ``config.TEST_BEST_MODELS`` ile,
   en yüksek skorlu model ``config.TEST_MAIN_MODEL`` ile aynı olmalı. Değilse bir şey (kod,
   veri, sürüm) değişmiştir; betik test setine dokunmadan durur.
3. Test skorları: accuracy ve F1-macro; tüm test ve mavi zemin hariç
   (``config.BLUE_BACKGROUND_FILES``, history [42]).
4. Ana model ve temel model için karışıklık matrisi, sınıf raporu, yanlış sınıflananlar.
5. McNemar (iki yönlü, kesin binom) ve Holm düzeltmesi: ``config.TEST_MCNEMAR_PAIRS``.
6. Aydınlatma: parlaklığı değişmiş test görüntüleri (``config.TEST_ROBUSTNESS_EXPERIMENTS``) ve
   zemine göre parlaklık normalizasyonlu tablolar (``config.TEST_EXPOSURE_EXPERIMENTS``).

Çıktılar ``results/test/`` altına yazılır. Klasörde sonuç varsa betik ``--force`` olmadan
çalışmaz: test bir kez değerlendirilir. ``run_info.json`` git commit numarasını, çalışma
alanının temiz olup olmadığını ve paket sürümlerini kaydeder.

Kullanım::

    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import config
from src.baseline import RuleBasedClassifier, plot_confusion
from src.compare_color_spaces import (REFERENCE_COLOR, SPACE_COLORS, TEXT_COLOR, _style,
                                      compare_feature_sets)
from src.extract_features import brightness_csv
from src.io_utils import read_image
from src.train import feature_columns, make_models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "scikit-image", "opencv-python",
            "matplotlib", "seaborn", "joblib")
RESULT_FILE = "test_scores.csv"            # varlığı "test zaten değerlendirildi" demektir


# ---------------------------------------------------------------------------
# Ölçüler
# ---------------------------------------------------------------------------

def scores(y: np.ndarray, prediction: np.ndarray, blue: np.ndarray) -> dict[str, float]:
    """Tüm test ve mavi zemin hariç accuracy / F1-macro (F1 dört sınıfın hepsi üzerinden)."""
    labels = list(config.CLASSES)
    keep = ~blue
    return {
        "test_accuracy": accuracy_score(y, prediction),
        "test_f1_macro": f1_score(y, prediction, average="macro", labels=labels, zero_division=0),
        "test_accuracy_noblue": accuracy_score(y[keep], prediction[keep]),
        "test_f1_macro_noblue": f1_score(y[keep], prediction[keep], average="macro",
                                         labels=labels, zero_division=0),
    }


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """İki yönlü kesin McNemar testi: yalnız iki modelin ayrıştığı örnekler sayılır.

    ``b`` = A doğru, B yanlış; ``c`` = A yanlış, B doğru. H0 altında b ~ Binom(b + c, 1/2).
    Kesin binom testi kullanılır, çünkü 167 görüntülük testte ayrışan örnek sayısı küçüktür ve
    ki-kare yaklaşımı güvenilmez olur.
    """
    right_a, right_b = pred_a == y, pred_b == y
    b = int((right_a & ~right_b).sum())
    c = int((~right_a & right_b).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"b_only_a_right": b, "c_only_b_right": c, "p_value": float(p)}


def holm(p_values: list[float]) -> list[float]:
    """Holm–Bonferroni düzeltmesi (sırayla küçülen çarpanlar, sonra monoton yapma)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Donma kontrolü ve çalıştırma bilgisi
# ---------------------------------------------------------------------------

def check_frozen(cv_table: pd.DataFrame) -> None:
    """Train CV'deki seçimler dondurulmuş protokolle aynı mı? Değilse test kullanılmadan durur."""
    models = cv_table[cv_table["model"] != "baseline"]
    best = models.loc[models.groupby("experiment")["cv_f1_macro"].idxmax()]
    chosen = dict(zip(best["experiment"], best["model"]))
    expected = {e: m for e, m in config.TEST_BEST_MODELS.items() if e in chosen}
    if chosen != expected or set(chosen) != set(config.TEST_BEST_MODELS):
        raise RuntimeError(f"Train CV seçimi dondurulmuş listeden farklı (history [53]): "
                           f"seçilen {chosen}, beklenen {config.TEST_BEST_MODELS}. Test "
                           f"kullanılmadı.")
    top = models.loc[models["cv_f1_macro"].idxmax()]
    if (top["experiment"], top["model"]) != tuple(config.TEST_MAIN_MODEL):
        raise RuntimeError(f"En yüksek CV skorlu model {top['experiment']}/{top['model']}, "
                           f"beklenen {config.TEST_MAIN_MODEL}. Test kullanılmadı.")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=config.ROOT_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def run_info(features_csv: Path, n_train: int, n_test: int, n_blue: int) -> dict:
    """Tekrar üretilebilirlik için: commit, çalışma alanı durumu, sürümler, girdi özeti."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "yok"
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": (None if (status := _git("status", "--porcelain")) == "bilinmiyor"
                      else status != ""),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "packages": versions,
        # Çalışma alanı kirliyse commit numarası kodu tam göstermez: kaynak dosyaların özeti,
        # commit'ten sonra kodun testteki kodla aynı olduğunu doğrulamak için.
        "code_md5": {p.name: hashlib.md5(p.read_bytes()).hexdigest()
                     for p in sorted((config.ROOT_DIR / "src").glob("*.py"))},
        "features_csv": str(features_csv),
        "features_md5": hashlib.md5(Path(features_csv).read_bytes()).hexdigest(),
        "n_train": n_train, "n_test": n_test, "n_test_blue": n_blue,
        "protocol": "history [53] DONDURMA",
    }


# ---------------------------------------------------------------------------
# Figürler
# ---------------------------------------------------------------------------

def plot_misclassified(rows: pd.DataFrame, prediction_column: str, raw_dir: Path, title: str,
                       path: Path, max_images: int = 48) -> None:
    """Yanlış sınıflanan test görüntüleri: başlıkta gerçek → tahmin; mavi zeminli olanlar işaretli."""
    wrong = rows[rows["label"] != rows[prediction_column]].head(max_images)
    n = max(len(wrong), 1)
    cols = min(8, n)
    lines = -(-n // cols)
    fig, axes = plt.subplots(lines, cols, figsize=(1.7 * cols, 1.9 * lines + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), wrong.itertuples()):
        image = read_image(raw_dir / row.path) if (raw_dir / row.path).is_file() else None
        if image is not None:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        name = Path(row.path).stem + (" (mavi)" if row.blue else "")
        ax.set_title(f"{name}\n{row.label} → {getattr(row, prediction_column)}", fontsize=6)
    fig.suptitle(f"{title} — {len(rows[rows['label'] != rows[prediction_column]])} hata",
                 fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# Test aydınlatma figürü: renk deneye göre (aynı model birden çok deneyde olabildiği için
# modele göre renk çizgileri ayırt edilemez kılıyordu); normalizasyonlu tablo kesikli.
EXPERIMENT_STYLE: dict[str, tuple[str, str]] = {
    "E1": ("RGB", SPACE_COLORS["rgb"]), "E2": ("HSV", SPACE_COLORS["hsv"]),
    "E3": ("Lab", SPACE_COLORS["lab"]), "E5-lab": ("Lab + fixed", "#8e5cd9"),
    "all": ("all features", "#c2185b"), "baseline": ("rule-based baseline", REFERENCE_COLOR),
}


def confusion_title(column: str, n_images: int) -> str:
    """Test karışıklık matrisi başlığı (figür metni İngilizce)."""
    name = (f"Main model ({'/'.join(config.TEST_MAIN_MODEL)})" if column == "main"
            else "Rule-based baseline")
    return f"{name} — test ({n_images} images)"


def plot_robustness(table: pd.DataFrame, path: Path) -> None:
    """Test setinde parlaklık katsayısı × F1-macro; çizgi başına bir (deney, model, tablo)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for (experiment, model, variant), rows in table.groupby(["experiment", "model", "variant"],
                                                            sort=False):
        rows = rows.sort_values("factor")
        name, color = EXPERIMENT_STYLE.get(experiment, (experiment, "#333333"))
        style = "--" if variant == "normalize" else "-"
        label = name + ("" if model == "baseline" else f" ({model})")
        label += ", exposure-normalized" if variant == "normalize" else ""
        ax.plot(rows["factor"], rows["test_f1_macro"], linestyle=style, marker="o", markersize=4,
                linewidth=1.6, color=color, label=label)
    ax.set_xlabel("brightness factor k", fontsize=8, color=TEXT_COLOR)
    ax.set_ylabel("F1-macro (full test set)", fontsize=8, color=TEXT_COLOR)
    _style(ax)
    ax.legend(frameon=False, fontsize=6, loc="lower center", ncol=2)
    ax.set_title("Illumination robustness — test set", fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------

def _split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = table[table["split"] == "train"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    return train, test


def _aligned(shifted: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Değiştirilmiş tablonun test satırları, ``test`` sırasıyla (etiket ve ayrım aynı olmalı)."""
    rows = shifted.set_index("path").loc[test["path"]].reset_index()
    if not ((rows["label"] == test["label"]).all() and (rows["split"] == "test").all()):
        raise ValueError("Değiştirilmiş tablonun etiketleri veya ayrımı test ile uyuşmuyor")
    return rows


def evaluate(table: pd.DataFrame, models: dict, shifted: dict[float, pd.DataFrame],
             table_norm: pd.DataFrame | None, shifted_norm: dict[float, pd.DataFrame]) -> dict:
    """Dondurulmuş protokolün bütün ölçümleri; dosya yazmaz (bkz. ``main``).

    ``shifted`` / ``shifted_norm``: katsayı → parlaklığı değişmiş tablo (bütün görüntüler).
    Döndürür: tablolar (``scores``, ``mcnemar``, ``robustness``), tahminler ve modeller.
    """
    train, test = _split(table)
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
    blue = test["path"].isin(config.BLUE_BACKGROUND_FILES).to_numpy()
    sets = {name: feature_columns(list(table.columns), fs)
            for name, fs in config.COLOR_SPACE_EXPERIMENTS.items()}

    # 1-2: yalnız train ile arama ve eğitim; seçimler dondurulmuş listeyle aynı mı?
    cv_table, fitted = compare_feature_sets(train, sets, models)
    check_frozen(cv_table)
    baseline = RuleBasedClassifier().fit(train, y_train)

    # 3: test tahminleri ve skorları (ilk kez burada test satırlarına bakılır)
    predictions: dict[tuple[str, str], np.ndarray] = {}
    rows = []
    for row in cv_table.itertuples():
        if row.model == "baseline":
            prediction = baseline.predict(test)
        else:
            prediction = fitted[(row.experiment, row.model)].estimator.predict(test[sets[row.experiment]])
        predictions[(row.experiment, row.model)] = np.asarray(prediction, dtype=object)
        rows.append({"experiment": row.experiment, "model": row.model,
                     "n_features": row.n_features, "params": row.params,
                     "cv_f1_macro": row.cv_f1_macro,
                     "selected": row.model == config.TEST_BEST_MODELS.get(row.experiment, "baseline"),
                     "main": (row.experiment, row.model) == tuple(config.TEST_MAIN_MODEL),
                     **scores(y_test, predictions[(row.experiment, row.model)], blue)})
    score_table = pd.DataFrame(rows)

    def named(name: str) -> tuple[str, str]:
        if name == "main":
            return tuple(config.TEST_MAIN_MODEL)
        if name == "baseline":
            return ("baseline", "baseline")
        return (name, config.TEST_BEST_MODELS[name])

    # 5: McNemar + Holm (tüm test)
    tests = []
    for a, b in config.TEST_MCNEMAR_PAIRS:
        key_a, key_b = named(a), named(b)
        tests.append({"a": a, "model_a": "/".join(key_a), "b": b, "model_b": "/".join(key_b),
                      "f1_a": f1_score(y_test, predictions[key_a], average="macro",
                                       labels=list(config.CLASSES), zero_division=0),
                      "f1_b": f1_score(y_test, predictions[key_b], average="macro",
                                       labels=list(config.CLASSES), zero_division=0),
                      **mcnemar_exact(y_test, predictions[key_a], predictions[key_b])})
    mcnemar = pd.DataFrame(tests)
    mcnemar["p_holm"] = holm(mcnemar["p_value"].tolist())

    # 6: aydınlatma — orijinal train ile eğitilmiş modeller, parlaklığı değişmiş test görüntüleri
    robust = []
    targets = [named(e) for e in config.TEST_ROBUSTNESS_EXPERIMENTS] + [("baseline", "baseline")]
    for factor, moved in {1.0: table, **shifted}.items():
        moved_test = _aligned(moved, test)
        for experiment, model in targets:
            if model == "baseline":
                prediction = baseline.predict(moved_test)
            else:
                prediction = fitted[(experiment, model)].estimator.predict(moved_test[sets[experiment]])
            robust.append({"experiment": experiment, "model": model, "variant": "mevcut",
                           "factor": factor, **scores(y_test, np.asarray(prediction), blue)})

    # 6b: zemine göre parlaklık normalizasyonu — normalize train ile yeniden ara ve eğit
    if table_norm is not None:
        train_n, test_n = _split(table_norm)
        if not ((train_n["path"] == train["path"]).all() and (test_n["path"] == test["path"]).all()):
            raise ValueError("Normalize tablo ile ana tablo aynı görüntüleri aynı sırada içermiyor")
        norm_sets = {e: sets[e] for e in config.TEST_EXPOSURE_EXPERIMENTS}
        norm_models = {config.TEST_BEST_MODELS[e]: models[config.TEST_BEST_MODELS[e]]
                       for e in config.TEST_EXPOSURE_EXPERIMENTS}
        _, fitted_n = compare_feature_sets(train_n, norm_sets, norm_models, log=False)
        baseline_n = RuleBasedClassifier().fit(train_n, train_n["label"].to_numpy())
        for factor, moved in {1.0: table_norm, **shifted_norm}.items():
            moved_test = _aligned(moved, test_n)
            for experiment in config.TEST_EXPOSURE_EXPERIMENTS:
                model = config.TEST_BEST_MODELS[experiment]
                prediction = fitted_n[(experiment, model)].estimator.predict(moved_test[sets[experiment]])
                robust.append({"experiment": experiment, "model": model, "variant": "normalize",
                               "factor": factor, **scores(y_test, np.asarray(prediction), blue)})
            robust.append({"experiment": "baseline", "model": "baseline", "variant": "normalize",
                           "factor": factor,
                           **scores(y_test, np.asarray(baseline_n.predict(moved_test)), blue)})
    robustness = pd.DataFrame(robust).sort_values(["variant", "experiment", "model", "factor"],
                                                  kind="stable").reset_index(drop=True)

    main_key = tuple(config.TEST_MAIN_MODEL)
    detail = test[["path", "label"]].assign(
        blue=blue, main=predictions[main_key], baseline=predictions[("baseline", "baseline")])
    return {"scores": score_table, "mcnemar": mcnemar, "robustness": robustness, "cv": cv_table,
            "detail": detail, "main_estimator": fitted[main_key].estimator,
            "main_params": fitted[main_key].params, "baseline": baseline}


def _load_shifted(exposure_norm: bool) -> dict[float, pd.DataFrame]:
    tables = {}
    for factor in config.BRIGHTNESS_FACTORS:
        path = brightness_csv(factor, False, exposure_norm)
        if not path.is_file():
            flag = " --exposure-norm" if exposure_norm else ""
            raise FileNotFoundError(f"{path} yok. Önce: python -m src.extract_features "
                                    f"--brightness {factor:g}{flag}")
        tables[factor] = pd.read_csv(path)
    return tables


def write_outputs(result: dict, out: Path, raw_dir: Path) -> None:
    """Tablolar, karışıklık matrisleri, sınıf raporu ve figürler."""
    out.mkdir(parents=True, exist_ok=True)
    result["scores"].to_csv(out / "test_scores.csv", index=False)
    result["mcnemar"].to_csv(out / "mcnemar.csv", index=False)
    result["robustness"].to_csv(out / "test_robustness.csv", index=False)
    result["detail"].to_csv(out / "test_predictions.csv", index=False)
    detail = result["detail"]
    labels = list(config.CLASSES)
    report = []
    for column, title in (("main", f"Ana model ({'/'.join(config.TEST_MAIN_MODEL)})"),
                          ("baseline", "Kural tabanlı temel model")):
        for subset, keep in (("tüm test", np.ones(len(detail), bool)),
                             ("mavi zemin hariç", ~detail["blue"].to_numpy())):
            rows = detail[keep]
            matrix = confusion_matrix(rows["label"], rows[column], labels=labels)
            suffix = "" if subset == "tüm test" else "_noblue"
            pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
                out / f"confusion_{column}{suffix}.csv")
            if subset == "tüm test":
                plot_confusion(matrix, confusion_title(column, len(rows)),
                               out / f"confusion_{column}.png")
            report.append(f"{title} — {subset} ({len(rows)} görüntü)\n"
                          + classification_report(rows["label"], rows[column], labels=labels,
                                                  digits=3, zero_division=0))
        plot_misclassified(detail, column, raw_dir, f"{title}, yanlış sınıflanan test görüntüleri",
                           out / f"misclassified_{column}.png")
    (out / "classification_report.txt").write_text("\n".join(report), encoding="utf-8")
    plot_robustness(result["robustness"], out / "test_robustness.png")


def main(argv: list[str] | None = None) -> None:
    """Dondurulmuş protokolle test setini bir kez değerlendirir; sonuçları ``--out``'a yazar."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--features-expnorm", type=Path, default=config.FEATURES_EXPNORM_CSV)
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR, help="yanlış örnek figürleri için")
    parser.add_argument("--out", type=Path, default=config.TEST_DIR)
    parser.add_argument("--main-model", type=Path, default=config.MODELS_DIR / "all" / "best_model.joblib",
                        help="train.py'nin kaydettiği ana model; ayarları karşılaştırılır")
    parser.add_argument("--force", action="store_true",
                        help="önceki test sonuçlarının üzerine yaz (test yeniden değerlendirilir!)")
    args = parser.parse_args(argv)

    if (args.out / RESULT_FILE).exists() and not args.force:
        raise SystemExit(f"{args.out / RESULT_FILE} zaten var: test bir kez değerlendirilir. "
                         f"Yeniden çalıştırmak için --force (history'ye nedeniyle yazılmalı).")
    start = time.perf_counter()
    table = pd.read_csv(args.features)
    table_norm = pd.read_csv(args.features_expnorm) if config.TEST_EXPOSURE_EXPERIMENTS else None
    shifted = _load_shifted(False)
    shifted_norm = _load_shifted(True) if table_norm is not None else {}
    train, test = _split(table)
    blue = test["path"].isin(config.BLUE_BACKGROUND_FILES)
    print(f"Train {len(train)}, test {len(test)} (mavi zemin {int(blue.sum())}); "
          f"arama yalnız train'de")

    result = evaluate(table, make_models(), shifted, table_norm, shifted_norm)

    if args.main_model.is_file():                     # predict.py'nin modeliyle aynı ayar mı?
        saved = joblib.load(args.main_model)
        same = saved.get("params") == result["main_params"] and saved.get("feature_set") == \
            config.COLOR_SPACE_EXPERIMENTS[config.TEST_MAIN_MODEL[0]]
        print(f"Kayıtlı ana model ({args.main_model}) ile ayarlar aynı: {same}")
        if not same:
            print("  UYARI: models/ eski olabilir; python -m src.train ile yeniden üretin")

    info = run_info(args.features, len(train), len(test), int(blue.sum()))
    write_outputs(result, args.out, args.raw)
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

    view = result["scores"]
    print("\nTest skorları (seçilen modeller + temel model):")
    print(view[view["selected"] | (view["model"] == "baseline")][
        ["experiment", "model", "cv_f1_macro", "test_f1_macro", "test_f1_macro_noblue",
         "test_accuracy"]].round(3).to_string(index=False))
    print("\nMcNemar:")
    print(result["mcnemar"].round(4).to_string(index=False))
    dirty = {True: " (çalışma alanında commit edilmemiş değişiklik var)", None: " (git durumu "
             "okunamadı)"}.get(info["git_dirty"], "")
    print(f"\nYazıldı: {args.out}/ ({time.perf_counter() - start:.0f} sn); commit "
          f"{info['git_commit'][:7]}{dirty}")


if __name__ == "__main__":
    main()
