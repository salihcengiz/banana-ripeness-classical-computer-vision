"""STAGE 5 — Colour space comparison experiment (the project's main experiment).

Question: with the same mask, the same feature template and the same classifiers, how does
extracting the features from RGB, HSV or Lab affect the performance?

Three measurements, all on the training images only, with 3-fold CV by shooting groups and the
pooled out-of-fold score (``cross_val``; the test set is not used in this script):

1. **E1–E5** (``config.COLOR_SPACE_EXPERIMENTS``): four models (SVM, kNN, RF, LogReg) for each
   feature set, each searched with the same grid. The baseline is added as a reference.
2. **Single channel analysis** (``config.SINGLE_CHANNELS``): the 19 features of each channel
   alone.
3. **Illumination robustness:** the best settings of each experiment are fixed; in each fold the
   model is trained on the original images and the validation fold is predicted from images
   whose brightness was changed with ``BRIGHTNESS_FACTORS``. Two variants: mask from the changed
   image (full chain) and mask from the original (effect on the features only). The brightness
   tables must be produced beforehand::

       python -m src.extract_features --brightness 0.6 [--mask-from-original]

Outputs: ``results/metrics/color_space_comparison.csv``, ``color_space_channels.csv``,
``color_space_robustness.csv`` and ``results/figures/color_space_bar.png``,
``color_space_channels.png``, ``color_space_robustness.png``.

Usage::

    python -m src.compare_color_spaces --features data/features/features.csv --out results/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src import config
from src.baseline import RuleBasedClassifier
from src.baseline import cross_validate as baseline_cv
from src.cross_val import folds, oof_predict, pooled_scores, search
from src.extract_features import brightness_csv
from src.train import feature_columns, load_train, make_models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colours: fixed categorical order (dataviz reference palette, light background); baseline is
# the grey reference.
MODEL_COLORS = {"svm": "#257de0", "knn": "#f47230", "rf": "#00b894", "logreg": "#f2a600"}
SPACE_COLORS = {"rgb": "#257de0", "hsv": "#f47230", "lab": "#00b894", "hsv+lab": "#f2a600"}
REFERENCE_COLOR = "#666666"
TEXT_COLOR, GRID_COLOR = "#191919", "#e6e6e6"

# Values of the "mask" column of the robustness tables. They are identifiers written to the
# CSV files and read by other code and notebook 04, so they are kept unchanged:
# "değişmiş" = mask from the changed image, "orijinal" = mask from the original image,
# "—" = original brightness (k = 1).
MASK_SHIFTED, MASK_ORIGINAL, MASK_NONE = "değişmiş", "orijinal", "—"


def channel_columns(columns: list[str], space: str, channel: str) -> list[str]:
    """Feature columns of a channel (e.g. ``lab_a_mean``, ``lab_a_hist00`` …)."""
    selected = [c for c in columns if c.startswith(f"{space}_{channel}_")]
    if not selected:
        raise ValueError(f"No columns for {space}_{channel}_")
    return selected


def compare_feature_sets(train: pd.DataFrame, sets: dict[str, list[str]], models: dict,
                         group_column: str = "group_id", log: bool = True
                         ) -> tuple[pd.DataFrame, dict]:
    """Search for every feature set × model; returns the table and (set, model) → searched model.

    The baseline is added once, with its own three features, as a reference row.
    """
    y, groups = train["label"].to_numpy(), train[group_column].to_numpy()
    _, _, base = baseline_cv(train, group_column=group_column)
    rows = [{"experiment": "baseline", "n_features": len(config.BASELINE_RULES),
             "model": "baseline", **base, "params": "3 thresholds"}]
    fitted = {}
    for name, columns in sets.items():
        for model_name, model in models.items():
            start = time.perf_counter()
            result = search(model, config.MODEL_PARAM_GRIDS[model_name], train[columns], y, groups)
            fitted[(name, model_name)] = result
            rows.append({"experiment": name, "n_features": len(columns), "model": model_name,
                         **result.scores,
                         "params": str({k.removeprefix("clf__"): v for k, v in result.params.items()})})
            if log:
                print(f"  {name:8s} {model_name:7s} F1 {result.scores['cv_f1_macro']:.3f} "
                      f"({time.perf_counter() - start:.0f} s)", flush=True)
    return pd.DataFrame(rows), fitted


def robustness(train: pd.DataFrame, sets: dict[str, list[str]], fitted: dict,
               shifted: dict[tuple[float, bool], pd.DataFrame],
               group_column: str = "group_id") -> pd.DataFrame:
    """Illumination robustness: train on the originals, predict the validation fold with changed
    brightness.

    ``shifted``: (factor, mask from original?) → table with changed brightness whose training
    rows are in the same order as ``train``. Rows with factor 1.0 are the original CV score.
    """
    y, groups = train["label"].to_numpy(), train[group_column].to_numpy()
    fold_list = folds(y, groups)
    rows = []
    for (name, model_name), result in fitted.items():
        columns = sets[name]
        rows.append({"experiment": name, "model": model_name, "factor": 1.0, "mask": MASK_NONE,
                     **result.scores})
        for (factor, original_mask), table in shifted.items():
            prediction = oof_predict(clone(result.estimator), train[columns], y, fold_list,
                                     X_eval=table[columns])
            rows.append({"experiment": name, "model": model_name, "factor": factor,
                         "mask": MASK_ORIGINAL if original_mask else MASK_SHIFTED,
                         **pooled_scores(y, prediction, fold_list)})
    base = RuleBasedClassifier()
    rows.append({"experiment": "baseline", "model": "baseline", "factor": 1.0, "mask": MASK_NONE,
                 **pooled_scores(y, oof_predict(base, train, y, fold_list), fold_list)})
    for (factor, original_mask), table in shifted.items():
        prediction = oof_predict(base, train, y, fold_list, X_eval=table)
        rows.append({"experiment": "baseline", "model": "baseline", "factor": factor,
                     "mask": MASK_ORIGINAL if original_mask else MASK_SHIFTED,
                     **pooled_scores(y, prediction, fold_list)})
    return pd.DataFrame(rows)


def load_shifted(train: pd.DataFrame, factors: tuple[float, ...],
                 mask_options: tuple[bool, ...] = (False, True), exposure_norm: bool = False
                 ) -> dict[tuple[float, bool], pd.DataFrame]:
    """Load the training rows of the brightness tables in the order of ``train``.

    ``mask_options``: which mask variants to load (``False`` = mask from the changed image).
    ``exposure_norm``: tables extracted with background-referenced exposure normalization.
    """
    shifted = {}
    for factor in factors:
        for original_mask in mask_options:
            path = brightness_csv(factor, original_mask, exposure_norm)
            if not path.is_file():
                flag = (" --mask-from-original" if original_mask else "") + (
                    " --exposure-norm" if exposure_norm else "")
                raise FileNotFoundError(f"{path} missing. First run: python -m src.extract_features "
                                        f"--brightness {factor:g}{flag}")
            table = pd.read_csv(path).set_index("path").loc[train["path"]].reset_index().copy()
            shifted[(factor, original_mask)] = table
    return shifted


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(table: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart experiment × model; error bar = fold std; baseline as a horizontal line."""
    experiments = [e for e in table["experiment"].unique() if e != "baseline"]
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(experiments))
    for i, model in enumerate(models):
        rows = table[table["model"] == model].set_index("experiment").loc[experiments]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, rows["cv_f1_macro"], width * 0.9,
               yerr=rows["cv_f1_macro_fold_std"], color=MODEL_COLORS[model], label=model,
               error_kw={"elinewidth": 1, "ecolor": "#555555", "capsize": 2})
    base = table.loc[table["model"] == "baseline", "cv_f1_macro"].iloc[0]
    ax.axhline(base, color=REFERENCE_COLOR, linestyle="--", linewidth=1.5)
    ax.text(len(experiments) - 0.5, base + 0.005, f"baseline {base:.3f}", ha="right",
            va="bottom", fontsize=8, color=TEXT_COLOR)
    ax.set_xticks(x, experiments)
    ax.set_ylim(max(0, table["cv_f1_macro"].min() - 0.1), 1.0)
    ax.set_ylabel("F1-macro (pooled out-of-fold)", fontsize=9, color=TEXT_COLOR)
    ax.set_title("Colour space comparison — training set, 3-fold grouped CV (error bars: fold std)",
                 fontsize=10, color=TEXT_COLOR)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_channels(table: pd.DataFrame, path: Path) -> None:
    """Single channel analysis: grouped bar chart channel × model."""
    channels = list(dict.fromkeys(table["experiment"]))
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(channels))
    for i, model in enumerate(models):
        rows = table[table["model"] == model].set_index("experiment").loc[channels]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, rows["cv_f1_macro"], width * 0.9,
               color=MODEL_COLORS[model], label=model)
    ax.set_xticks(x, channels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1-macro (pooled out-of-fold)", fontsize=9, color=TEXT_COLOR)
    ax.set_title("Single channel analysis — the 19 features of each channel alone", fontsize=10,
                 color=TEXT_COLOR)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(table: pd.DataFrame, path: Path) -> None:
    """F1 by brightness factor (mask from the changed image); one panel per model."""
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.4), sharey=True)
    base = table[table["model"] == "baseline"]
    for ax, model in zip(np.atleast_1d(axes), models):
        for experiment, color in SPACE_COLORS.items():
            name = {v: k for k, v in config.COLOR_SPACE_EXPERIMENTS.items()}[experiment]
            rows = table[(table["model"] == model) & (table["experiment"] == name)
                         & table["mask"].isin([MASK_NONE, MASK_SHIFTED])].sort_values("factor")
            ax.plot(rows["factor"], rows["cv_f1_macro"], color=color, linewidth=2,
                    marker="o", markersize=4, label=f"{name} ({experiment})")
        b = base[base["mask"].isin([MASK_NONE, MASK_SHIFTED])].sort_values("factor")
        ax.plot(b["factor"], b["cv_f1_macro"], color=REFERENCE_COLOR, linestyle="--",
                linewidth=1.5, label="baseline")
        ax.set_title(model, fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel("brightness factor k", fontsize=8, color=TEXT_COLOR)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("F1-macro", fontsize=9, color=TEXT_COLOR)
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Illumination robustness — trained on original images, validation fold "
                 "brightness changed (training CV)", fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Run the E1–E5, single channel and illumination measurements; write tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR,
                        help="results root folder (writes under metrics/ and figures/)")
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"])
    parser.add_argument("--models", default=",".join(config.MODEL_PARAM_GRIDS))
    parser.add_argument("--skip-channels", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    columns = list(train.columns)
    models = {k: v for k, v in make_models().items() if k in args.models.split(",")}
    metrics, figures = args.out / "metrics", args.out / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    print(f"Training {len(train)} images, {config.CV_FOLDS}-fold grouped CV ({args.groups})")

    sets = {name: feature_columns(columns, fs) for name, fs in config.COLOR_SPACE_EXPERIMENTS.items()}
    table, fitted = compare_feature_sets(train, sets, models, args.groups)
    table["feature_set"] = table["experiment"].map(config.COLOR_SPACE_EXPERIMENTS).fillna("baseline")
    table.to_csv(metrics / "color_space_comparison.csv", index=False)
    plot_comparison(table, figures / "color_space_bar.png")
    print(table.pivot(index="experiment", columns="model", values="cv_f1_macro")
          .reindex([*config.COLOR_SPACE_EXPERIMENTS, "baseline"]).round(3).to_string())

    if not args.skip_channels:
        channel_sets = {f"{s}_{c}": channel_columns(columns, s, c) for s, c in config.SINGLE_CHANNELS}
        channels, _ = compare_feature_sets(train, channel_sets, models, args.groups, log=False)
        channels = channels[channels["model"] != "baseline"]
        channels.to_csv(metrics / "color_space_channels.csv", index=False)
        plot_channels(channels, figures / "color_space_channels.png")
        print("\nSingle channel:")
        print(channels.pivot(index="experiment", columns="model", values="cv_f1_macro")
              .reindex(channel_sets).round(3).to_string())

    if not args.skip_robustness:
        shifted = load_shifted(train, config.BRIGHTNESS_FACTORS)
        robust = robustness(train, sets, fitted, shifted, args.groups)
        robust.to_csv(metrics / "color_space_robustness.csv", index=False)
        plot_robustness(robust, figures / "color_space_robustness.png")
        view = robust[robust["mask"].isin([MASK_NONE, MASK_SHIFTED])]
        print("\nIllumination (mask from the changed image), F1:")
        print(view.pivot_table(index=["experiment", "model"], columns="factor",
                               values="cv_f1_macro").round(3).to_string())
    print(f"Written: {metrics}/color_space_*.csv, {figures}/color_space_*.png")


if __name__ == "__main__":
    main()
