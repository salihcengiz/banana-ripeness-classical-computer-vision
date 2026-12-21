"""Final test: the single evaluation of the test set with the frozen protocol (history [53]).

The test set is used only here and only once. No choice is made on the test set:

1. For every experiment (``config.COLOR_SPACE_EXPERIMENTS``) × model the hyperparameters are
   chosen inside the training set with the same search as in the colour space experiment, and
   the model is trained on the whole training set (``compare_color_spaces.compare_feature_sets``).
   The rule-based model also uses the training set only.
2. **Freeze check:** the best model of each experiment in the training CV must equal
   ``config.TEST_BEST_MODELS``, and the highest-scoring model must equal
   ``config.TEST_MAIN_MODEL``. Otherwise something (code, data, version) has changed; the script
   stops without touching the test set.
3. Test scores: accuracy and macro-F1; the whole test set and without the blue background
   (``config.BLUE_BACKGROUND_FILES``, history [42]).
4. Confusion matrix, classification report and misclassified images for the main model and the
   baseline.
5. McNemar (two-sided, exact binomial) and Holm correction: ``config.TEST_MCNEMAR_PAIRS``.
6. Illumination: test images with changed brightness (``config.TEST_ROBUSTNESS_EXPERIMENTS``) and
   tables with background-referenced exposure normalization (``config.TEST_EXPOSURE_EXPERIMENTS``).

Outputs are written under ``results/test/``. If the folder already contains results the script
does not run without ``--force``: the test is evaluated once. ``run_info.json`` records the git
commit, whether the working tree was clean and the package versions.

Usage::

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
from src.ablation import VARIANT_CURRENT, VARIANT_NORMALIZED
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
RESULT_FILE = "test_scores.csv"            # its existence means "the test was already evaluated"
MAIN_TITLE = f"Main model ({'/'.join(config.TEST_MAIN_MODEL)})"
BASELINE_TITLE = "Rule-based baseline"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def scores(y: np.ndarray, prediction: np.ndarray, blue: np.ndarray) -> dict[str, float]:
    """Accuracy / macro-F1 on the whole test set and without the blue background (F1 over all
    four classes)."""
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
    """Two-sided exact McNemar test: only the examples on which the two models disagree count.

    ``b`` = A right, B wrong; ``c`` = A wrong, B right. Under H0, b ~ Binom(b + c, 1/2). The
    exact binomial test is used because on a 167-image test set the number of disagreements is
    small and the chi-square approximation is unreliable.
    """
    right_a, right_b = pred_a == y, pred_b == y
    b = int((right_a & ~right_b).sum())
    c = int((~right_a & right_b).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"b_only_a_right": b, "c_only_b_right": c, "p_value": float(p)}


def holm(p_values: list[float]) -> list[float]:
    """Holm–Bonferroni correction (decreasing multipliers in order, then made monotone)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Freeze check and run information
# ---------------------------------------------------------------------------

def check_frozen(cv_table: pd.DataFrame) -> None:
    """Are the choices in the training CV the same as the frozen protocol? Otherwise stop
    without using the test set."""
    models = cv_table[cv_table["model"] != "baseline"]
    best = models.loc[models.groupby("experiment")["cv_f1_macro"].idxmax()]
    chosen = dict(zip(best["experiment"], best["model"]))
    expected = {e: m for e, m in config.TEST_BEST_MODELS.items() if e in chosen}
    if chosen != expected or set(chosen) != set(config.TEST_BEST_MODELS):
        raise RuntimeError(f"Training CV selection differs from the frozen list (history [53]): "
                           f"selected {chosen}, expected {config.TEST_BEST_MODELS}. The test set "
                           f"was not used.")
    top = models.loc[models["cv_f1_macro"].idxmax()]
    if (top["experiment"], top["model"]) != tuple(config.TEST_MAIN_MODEL):
        raise RuntimeError(f"Highest CV score model is {top['experiment']}/{top['model']}, "
                           f"expected {config.TEST_MAIN_MODEL}. The test set was not used.")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=config.ROOT_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_info(features_csv: Path, n_train: int, n_test: int, n_blue: int) -> dict:
    """For reproducibility: commit, working tree state, versions, input summary."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": (None if (status := _git("status", "--porcelain")) == "unknown"
                      else status != ""),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "packages": versions,
        # If the working tree is dirty, the commit number does not fully identify the code: a
        # digest of the source files, to check after the commit that the code is the code used
        # in the test.
        "code_md5": {p.name: hashlib.md5(p.read_bytes()).hexdigest()
                     for p in sorted((config.ROOT_DIR / "src").glob("*.py"))},
        "features_csv": str(features_csv),
        "features_md5": hashlib.md5(Path(features_csv).read_bytes()).hexdigest(),
        "n_train": n_train, "n_test": n_test, "n_test_blue": n_blue,
        "protocol": "history [53] FREEZE",
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_misclassified(rows: pd.DataFrame, prediction_column: str, raw_dir: Path, title: str,
                       path: Path, max_images: int = 48) -> None:
    """Misclassified test images: true → predicted in the title; blue-background ones marked."""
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
        name = Path(row.path).stem + (" (blue)" if row.blue else "")
        ax.set_title(f"{name}\n{row.label} → {getattr(row, prediction_column)}", fontsize=6)
    fig.suptitle(f"{title} — {len(rows[rows['label'] != rows[prediction_column]])} errors",
                 fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def misclassified_title(column: str) -> str:
    """Title of the misclassified figure of the main model or the baseline."""
    return f"{MAIN_TITLE if column == 'main' else BASELINE_TITLE}, misclassified test images"


# Test illumination figure: colour by experiment (the same model can appear in several
# experiments, so colouring by model made the lines indistinguishable); normalized table dashed.
EXPERIMENT_STYLE: dict[str, tuple[str, str]] = {
    "E1": ("RGB", SPACE_COLORS["rgb"]), "E2": ("HSV", SPACE_COLORS["hsv"]),
    "E3": ("Lab", SPACE_COLORS["lab"]), "E5-lab": ("Lab + fixed", "#8e5cd9"),
    "all": ("all features", "#c2185b"), "baseline": ("rule-based baseline", REFERENCE_COLOR),
}


def confusion_title(column: str, n_images: int) -> str:
    """Title of a test confusion matrix."""
    name = MAIN_TITLE if column == "main" else BASELINE_TITLE
    return f"{name} — test ({n_images} images)"


def plot_robustness(table: pd.DataFrame, path: Path) -> None:
    """Brightness factor × macro-F1 on the test set; one line per (experiment, model, table)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for (experiment, model, variant), rows in table.groupby(["experiment", "model", "variant"],
                                                            sort=False):
        rows = rows.sort_values("factor")
        name, color = EXPERIMENT_STYLE.get(experiment, (experiment, "#333333"))
        style = "--" if variant == VARIANT_NORMALIZED else "-"
        label = name + ("" if model == "baseline" else f" ({model})")
        label += ", exposure-normalized" if variant == VARIANT_NORMALIZED else ""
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
# Evaluation
# ---------------------------------------------------------------------------

def _split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = table[table["split"] == "train"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    return train, test


def _aligned(shifted: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Test rows of a changed table in the order of ``test`` (label and split must match)."""
    rows = shifted.set_index("path").loc[test["path"]].reset_index()
    if not ((rows["label"] == test["label"]).all() and (rows["split"] == "test").all()):
        raise ValueError("The labels or split of the changed table do not match the test set")
    return rows


def evaluate(table: pd.DataFrame, models: dict, shifted: dict[float, pd.DataFrame],
             table_norm: pd.DataFrame | None, shifted_norm: dict[float, pd.DataFrame]) -> dict:
    """All measurements of the frozen protocol; writes no files (see ``main``).

    ``shifted`` / ``shifted_norm``: factor → table with changed brightness (all images).
    Returns: tables (``scores``, ``mcnemar``, ``robustness``), predictions and models.
    """
    train, test = _split(table)
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
    blue = test["path"].isin(config.BLUE_BACKGROUND_FILES).to_numpy()
    sets = {name: feature_columns(list(table.columns), fs)
            for name, fs in config.COLOR_SPACE_EXPERIMENTS.items()}

    # 1-2: search and training on the training set only; are the choices the frozen list?
    cv_table, fitted = compare_feature_sets(train, sets, models)
    check_frozen(cv_table)
    baseline = RuleBasedClassifier().fit(train, y_train)

    # 3: test predictions and scores (the test rows are looked at here for the first time)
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

    # 5: McNemar + Holm (whole test set)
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

    # 6: illumination — models trained on the original training set, test images with changed
    # brightness
    robust = []
    targets = [named(e) for e in config.TEST_ROBUSTNESS_EXPERIMENTS] + [("baseline", "baseline")]
    for factor, moved in {1.0: table, **shifted}.items():
        moved_test = _aligned(moved, test)
        for experiment, model in targets:
            if model == "baseline":
                prediction = baseline.predict(moved_test)
            else:
                prediction = fitted[(experiment, model)].estimator.predict(moved_test[sets[experiment]])
            robust.append({"experiment": experiment, "model": model, "variant": VARIANT_CURRENT,
                           "factor": factor, **scores(y_test, np.asarray(prediction), blue)})

    # 6b: background-referenced exposure normalization — search and train again on the
    # normalized training set
    if table_norm is not None:
        train_n, test_n = _split(table_norm)
        if not ((train_n["path"] == train["path"]).all() and (test_n["path"] == test["path"]).all()):
            raise ValueError("The normalized table and the main table do not contain the same "
                             "images in the same order")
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
                robust.append({"experiment": experiment, "model": model,
                               "variant": VARIANT_NORMALIZED, "factor": factor,
                               **scores(y_test, np.asarray(prediction), blue)})
            robust.append({"experiment": "baseline", "model": "baseline",
                           "variant": VARIANT_NORMALIZED, "factor": factor,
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
            raise FileNotFoundError(f"{path} missing. First run: python -m src.extract_features "
                                    f"--brightness {factor:g}{flag}")
        tables[factor] = pd.read_csv(path)
    return tables


def write_outputs(result: dict, out: Path, raw_dir: Path) -> None:
    """Tables, confusion matrices, classification report and figures."""
    out.mkdir(parents=True, exist_ok=True)
    result["scores"].to_csv(out / "test_scores.csv", index=False)
    result["mcnemar"].to_csv(out / "mcnemar.csv", index=False)
    result["robustness"].to_csv(out / "test_robustness.csv", index=False)
    result["detail"].to_csv(out / "test_predictions.csv", index=False)
    detail = result["detail"]
    labels = list(config.CLASSES)
    report = []
    for column, title in (("main", MAIN_TITLE), ("baseline", BASELINE_TITLE)):
        for subset, keep in (("whole test set", np.ones(len(detail), bool)),
                             ("without blue background", ~detail["blue"].to_numpy())):
            rows = detail[keep]
            matrix = confusion_matrix(rows["label"], rows[column], labels=labels)
            whole = subset == "whole test set"
            pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
                out / f"confusion_{column}{'' if whole else '_noblue'}.csv")
            if whole:
                plot_confusion(matrix, confusion_title(column, len(rows)),
                               out / f"confusion_{column}.png")
            report.append(f"{title} — {subset} ({len(rows)} images)\n"
                          + classification_report(rows["label"], rows[column], labels=labels,
                                                  digits=3, zero_division=0))
        plot_misclassified(detail, column, raw_dir, misclassified_title(column),
                           out / f"misclassified_{column}.png")
    (out / "classification_report.txt").write_text("\n".join(report), encoding="utf-8")
    plot_robustness(result["robustness"], out / "test_robustness.png")


def main(argv: list[str] | None = None) -> None:
    """Evaluate the test set once with the frozen protocol; write the results to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--features-expnorm", type=Path, default=config.FEATURES_EXPNORM_CSV)
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR,
                        help="for the misclassified image figures")
    parser.add_argument("--out", type=Path, default=config.TEST_DIR)
    parser.add_argument("--main-model", type=Path, default=config.MODELS_DIR / "all" / "best_model.joblib",
                        help="main model saved by train.py; its settings are compared")
    parser.add_argument("--force", action="store_true",
                        help="overwrite earlier test results (the test is evaluated again!)")
    args = parser.parse_args(argv)

    if (args.out / RESULT_FILE).exists() and not args.force:
        raise SystemExit(f"{args.out / RESULT_FILE} already exists: the test is evaluated once. "
                         f"Use --force to run again (and record the reason in history).")
    start = time.perf_counter()
    table = pd.read_csv(args.features)
    table_norm = pd.read_csv(args.features_expnorm) if config.TEST_EXPOSURE_EXPERIMENTS else None
    shifted = _load_shifted(False)
    shifted_norm = _load_shifted(True) if table_norm is not None else {}
    train, test = _split(table)
    blue = test["path"].isin(config.BLUE_BACKGROUND_FILES)
    print(f"Training {len(train)}, test {len(test)} (blue background {int(blue.sum())}); "
          f"search on the training set only")

    result = evaluate(table, make_models(), shifted, table_norm, shifted_norm)

    if args.main_model.is_file():                     # same settings as predict.py's model?
        saved = joblib.load(args.main_model)
        same = saved.get("params") == result["main_params"] and saved.get("feature_set") == \
            config.COLOR_SPACE_EXPERIMENTS[config.TEST_MAIN_MODEL[0]]
        print(f"Settings equal to the saved main model ({args.main_model}): {same}")
        if not same:
            print("  WARNING: models/ may be stale; regenerate with python -m src.train")

    info = run_info(args.features, len(train), len(test), int(blue.sum()))
    write_outputs(result, args.out, args.raw)
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

    view = result["scores"]
    print("\nTest scores (selected models + baseline):")
    print(view[view["selected"] | (view["model"] == "baseline")][
        ["experiment", "model", "cv_f1_macro", "test_f1_macro", "test_f1_macro_noblue",
         "test_accuracy"]].round(3).to_string(index=False))
    print("\nMcNemar:")
    print(result["mcnemar"].round(4).to_string(index=False))
    dirty = {True: " (uncommitted changes in the working tree)",
             None: " (git status could not be read)"}.get(info["git_dirty"], "")
    print(f"\nWritten: {args.out}/ ({time.perf_counter() - start:.0f} s); commit "
          f"{info['git_commit'][:7]}{dirty}")


if __name__ == "__main__":
    main()
