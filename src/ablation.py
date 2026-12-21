"""STAGE 4.5 — Ablation: contribution of the colour space independent (fixed) feature groups.

Question: what do the spot, colour ratio, texture and shape features add to the colour
features, which of them are really needed, and which are robust to brightness changes?

Everything uses the training images only, with 3-fold CV by shooting groups and the pooled
out-of-fold score (``cross_val``; the test set is not used in this script). In each colour space
(``config.ABLATION_SPACES``) the same four models are searched with the same grid
(``compare_color_spaces.compare_feature_sets``):

1. **Cumulative:** colour → + spots → + colour ratios → + texture → + shape
   (order of ``config.ABLATION_GROUPS``). The difference at each step is attributed to the group
   added; but a group's contribution depends on the groups added before it.
2. **Leave one out:** one group at a time is removed from colour + all groups.
   ``ΔF1 = F1(all) − F1(all − group)``: the part of the group that the others cannot replace.
   Independent of the order; if two correlated groups replace each other, both come out small.
3. **Illumination robustness:** the best setting of each set is fixed; in each fold train on the
   originals and predict the validation fold whose brightness was changed with
   ``BRIGHTNESS_FACTORS`` (``compare_color_spaces.robustness``). The mask is taken from the
   changed image (full chain); the effect of the mask was at most 0.06 in the colour space
   experiment (history [44]). The figure shows the mean of the four models, so the model does
   not change between steps.
4. **Feature importance:** impurity (Gini) importance of the Random Forest searched on colour +
   all groups, summed per group. Impurity importance is biased towards high-cardinality and
   correlated features; it is therefore given only as an indicator complementing measurement 2.
5. **Brightness channel:** V is removed from HSV and L from Lab (``config.LUMINANCE_EXPERIMENTS``;
   colour only and colour + fixed). Question: does the collapse in the illumination test come
   from the brightness channel? When light intensity is scaled, H and S do not change, V and L
   shift (notebook 01). It measures what is lost at the original brightness and what is gained
   in the dark when the channel is removed.
6. **Background-referenced exposure normalization** (only with ``--exposure-only``): the
   background is brought to a fixed brightness in preprocessing (``preprocess.normalize_exposure``);
   the mask, spots and all features become relative. The ``config.EXPOSURE_EXPERIMENTS`` sets are
   measured with the current and the normalized tables with the same CV and illumination test.
   Off in the main pipeline (history [50]).

Outputs: ``results/metrics/ablation.csv``, ``ablation_robustness.csv``,
``feature_importance.csv``, ``ablation_luminance.csv``, ``ablation_exposure.csv`` and
``results/figures/ablation_cumulative.png``, ``ablation_leave_one_out.png``,
``ablation_robustness.png``, ``feature_importance.png``, ``ablation_luminance.png``,
``ablation_exposure.png``.

Usage::

    python -m src.ablation --features data/features/features.csv --out results/
    python -m src.ablation --luminance-only      # only 5 (a few minutes)
    python -m src.ablation --exposure-only       # only 6; first the --exposure-norm tables
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.compare_color_spaces import (MASK_NONE, MODEL_COLORS, REFERENCE_COLOR, SPACE_COLORS,
                                      TEXT_COLOR, _style, compare_feature_sets, load_shifted,
                                      robustness)
from src.train import feature_columns, load_train, make_models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUP_NAMES = {"color": "colour", "spot": "spots", "ratio": "colour ratios",
               "texture": "texture", "shape": "shape"}
# Values of the "design" (ablation.csv) and "variant" (ablation_exposure.csv) columns. They are
# identifiers in the CSV files read by tests and notebook 04, so they are kept unchanged;
# terminal output and figures show the English names below.
DESIGN_ADD, DESIGN_DROP = "ekle", "çıkar"                    # cumulative / leave one out
VARIANT_CURRENT, VARIANT_NORMALIZED = "mevcut", "normalize"
VARIANT_NAMES = {VARIANT_CURRENT: "current", VARIANT_NORMALIZED: "exposure-normalized"}
# Illumination figure: darkening and brightening are the two poles (blue / red), original grey
FACTOR_COLORS = {0.6: "#257de0", 1.0: REFERENCE_COLOR, 1.4: "#ec4647"}


def english_experiment(name: str) -> str:
    """English display name of a brightness channel experiment (``"hsv + sabit"`` → ``"hsv + fixed"``)."""
    return name.replace(" + sabit", " + fixed")


def ablation_design() -> pd.DataFrame:
    """Experiment list: each row is a (space, design, group) and a feature set (``train`` syntax).

    ``design`` = ``DESIGN_ADD`` (``group`` is the group added at that step; ``color`` at the first
    step) or ``DESIGN_DROP`` (``group`` is the group removed). The last step of the cumulative
    design (colour + all groups) is the reference of the leave-one-out design.
    """
    spaces, groups = config.ABLATION_SPACES, config.ABLATION_GROUPS
    rows = []
    for space in spaces:
        for step in range(len(groups) + 1):
            rows.append({"space": space, "design": DESIGN_ADD, "step": step,
                         "group": "color" if step == 0 else groups[step - 1],
                         "feature_set": "+".join((space, *groups[:step]))})
        for step, removed in enumerate(groups):
            rows.append({"space": space, "design": DESIGN_DROP, "step": step, "group": removed,
                         "feature_set": "+".join((space, *(g for g in groups if g != removed)))})
    return pd.DataFrame(rows)


def column_group(column: str) -> str:
    """Group of a feature column: ``color`` or one of ``config.ABLATION_GROUPS``."""
    for group in config.ABLATION_GROUPS:
        if column.startswith(config.FEATURE_PREFIXES[group]):
            return group
    return "color"


def group_importance(estimator: Pipeline, columns: list[str]) -> pd.DataFrame:
    """Per-group sum and per-feature mean of the Random Forest impurity importance.

    The sum favours large groups (colour: 57 features); the per-feature mean makes small but
    strong groups (spots: 3) visible. The two should be read together.
    """
    importance = pd.Series(estimator.named_steps["clf"].feature_importances_, index=columns)
    by_group = importance.groupby(importance.index.map(column_group))
    table = pd.DataFrame({"importance": by_group.sum(), "n_features": by_group.size()})
    table["importance_per_feature"] = table["importance"] / table["n_features"]
    order = ["color", *config.ABLATION_GROUPS]
    return table.reindex([g for g in order if g in table.index]).rename_axis("group").reset_index()


def leave_one_out_delta(table: pd.DataFrame) -> pd.DataFrame:
    """``ΔF1 = F1(colour + all) − F1(colour + all − group)`` for the leave-one-out design,
    space × model."""
    full = (table[(table["design"] == DESIGN_ADD) & (table["step"] == len(config.ABLATION_GROUPS))]
            .set_index(["space", "model"])["cv_f1_macro"])
    drop = table[table["design"] == DESIGN_DROP].copy()
    drop["delta_f1"] = full.loc[list(zip(drop["space"], drop["model"]))].to_numpy() - drop["cv_f1_macro"]
    return drop


def _step_labels() -> list[str]:
    return [GROUP_NAMES["color"], *(f"+ {GROUP_NAMES[g]}" for g in config.ABLATION_GROUPS)]


def _panels(n: int, height: float = 3.4):
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, height), sharey=True)
    return fig, np.atleast_1d(axes)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative(table: pd.DataFrame, path: Path) -> None:
    """Cumulative design: one panel per space, step × F1, one line per model; baseline dashed."""
    spaces = list(dict.fromkeys(table.loc[table["design"] == DESIGN_ADD, "space"]))
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    base = table.loc[table["model"] == "baseline", "cv_f1_macro"].iloc[0]
    fig, axes = _panels(len(spaces))
    for ax, space in zip(axes, spaces):
        for model in models:
            rows = table[(table["design"] == DESIGN_ADD) & (table["space"] == space)
                         & (table["model"] == model)].sort_values("step")
            ax.plot(rows["step"], rows["cv_f1_macro"], color=MODEL_COLORS[model], linewidth=2,
                    marker="o", markersize=5, label=model)
        ax.axhline(base, color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, label="baseline")
        ax.set_xticks(range(len(config.ABLATION_GROUPS) + 1), _step_labels(), rotation=30,
                      ha="right")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("F1-macro (pooled out-of-fold)", fontsize=9, color=TEXT_COLOR)
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Ablation, cumulative — fixed feature groups added in turn (training set, "
                 "3-fold grouped CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def plot_leave_one_out(delta: pd.DataFrame, path: Path) -> None:
    """Leave-one-out design: one panel per space, group × ΔF1, one bar per model."""
    spaces = list(dict.fromkeys(delta["space"]))
    models = [m for m in MODEL_COLORS if m in set(delta["model"])]
    groups = list(config.ABLATION_GROUPS)
    width = 0.8 / len(models)
    x = np.arange(len(groups))
    fig, axes = _panels(len(spaces))
    for ax, space in zip(axes, spaces):
        for i, model in enumerate(models):
            rows = delta[(delta["space"] == space) & (delta["model"] == model)].set_index("group")
            ax.bar(x + (i - (len(models) - 1) / 2) * width, rows.loc[groups, "delta_f1"],
                   width * 0.9, color=MODEL_COLORS[model], label=model)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_xticks(x, [GROUP_NAMES[g] for g in groups])
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("ΔF1 = F1(all) − F1(all − group)", fontsize=9, color=TEXT_COLOR)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Ablation, leave one out — positive: performance drops when the group is removed",
                 fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def cumulative_robustness(robust: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Illumination scores of the cumulative design: (space, step, group, model, factor) → F1."""
    steps = table.loc[table["design"] == DESIGN_ADD, ["space", "step", "group", "feature_set"]]
    return steps.merge(robust.rename(columns={"experiment": "feature_set"}), on="feature_set")


def plot_robustness(robust: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """Cumulative step × F1, one line per brightness factor (k = 0.6 / 1.0 / 1.4).

    The value is the mean of the four models. Taking the best model per step would mix the
    model change into the group's effect (e.g. in Lab the best model at step 0 is kNN and at step
    1 RF; RF with colour alone is already more robust to darkening than kNN).
    """
    view = cumulative_robustness(robust, table)
    spaces = [s for s in config.ABLATION_SPACES if s in set(view["space"])]
    fig, axes = _panels(len(spaces), height=3.7)
    for ax, space in zip(axes, spaces):
        for factor, color in FACTOR_COLORS.items():
            rows = (view[(view["space"] == space) & np.isclose(view["factor"], factor)]
                    .groupby("step")["cv_f1_macro"].mean())
            ax.plot(rows.index, rows.to_numpy(), color=color, linewidth=2, marker="o",
                    markersize=5, label=f"k = {factor:g}" + (" (original)" if factor == 1.0 else ""))
        ax.set_xticks(range(len(config.ABLATION_GROUPS) + 1), _step_labels(), rotation=30,
                      ha="right")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("F1-macro (mean of 4 models)", fontsize=9, color=TEXT_COLOR)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Ablation × illumination — trained on original images, validation fold "
                 "brightness multiplied by k", fontsize=10, color=TEXT_COLOR)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(labels), loc="lower center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path) -> None:
    """Per-group RF importance: total on the left, per-feature mean on the right; one bar per space."""
    spaces = list(dict.fromkeys(importance["space"]))
    groups = list(dict.fromkeys(importance["group"]))
    width = 0.8 / len(spaces)
    x = np.arange(len(groups))
    counts = importance.drop_duplicates("group").set_index("group")["n_features"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, column, title in zip(axes, ["importance", "importance_per_feature"],
                                 ["total importance", "importance per feature"]):
        for i, space in enumerate(spaces):
            rows = importance[importance["space"] == space].set_index("group")
            ax.bar(x + (i - (len(spaces) - 1) / 2) * width, rows.loc[groups, column], width * 0.9,
                   color=SPACE_COLORS[space], label=space.upper())
        ax.set_xticks(x, [f"{GROUP_NAMES[g]}\n({counts[g]})" for g in groups])
        ax.set_title(title, fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("RF impurity importance", fontsize=9, color=TEXT_COLOR)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Feature importance — Random Forest tuned on colour + all fixed groups "
                 "(in brackets: number of features)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def luminance_table(train: pd.DataFrame, models: dict, shifted: dict | None,
                    group_column: str = "group_id") -> pd.DataFrame:
    """Brightness channel experiment: ``config.LUMINANCE_EXPERIMENTS`` × model, F1 at every
    brightness factor.

    Without ``shifted`` only the original brightness (k = 1) rows are returned. ``space`` =
    hsv/lab, ``luminance`` = whether the channel is present, ``fixed`` = whether the fixed
    features are added.
    """
    sets = {name: feature_columns(list(train.columns), fs)
            for name, fs in config.LUMINANCE_EXPERIMENTS.items()}
    scores, fitted = compare_feature_sets(train, sets, models, group_column, log=False)
    if shifted:
        table = robustness(train, sets, fitted, shifted, group_column)
    else:
        table = scores.assign(factor=1.0, mask=MASK_NONE)[["experiment", "model", "factor", "mask",
                                                           "cv_accuracy", "cv_f1_macro",
                                                           "cv_f1_macro_fold_std"]]
    table = table[table["model"] != "baseline"].copy()
    fs = table["experiment"].map(config.LUMINANCE_EXPERIMENTS)
    table["space"] = fs.str.split("_|\\+", regex=True).str[0]
    table["luminance"] = ~fs.str.contains("_hs|_ab", regex=True)
    table["fixed"] = fs.str.contains("fixed")
    return table


def plot_luminance(table: pd.DataFrame, base: pd.DataFrame, path: Path) -> None:
    """Brightness factor × F1 (mean of 4 models); one panel per space.

    Colour: brightness channel present (blue) / absent (orange); solid line colour only, dashed
    colour + fixed. Grey dotted: baseline.
    """
    spaces = [s for s in ("hsv", "lab") if s in set(table["space"])]
    channel = {"hsv": "V", "lab": "L"}
    colors = {True: "#257de0", False: "#f47230"}
    fig, axes = _panels(len(spaces), height=3.7)
    for ax, space in zip(axes, spaces):
        for (luminance, fixed), rows in table[table["space"] == space].groupby(["luminance", "fixed"]):
            mean = rows.groupby("factor")["cv_f1_macro"].mean()
            label = (f"{space.upper()}" + ("" if luminance else f" − {channel[space]}")
                     + (" + fixed" if fixed else ""))
            ax.plot(mean.index, mean.to_numpy(), color=colors[luminance], linewidth=2,
                    linestyle="--" if fixed else "-", marker="o", markersize=5, label=label)
        b = base.sort_values("factor")
        ax.plot(b["factor"], b["cv_f1_macro"], color=REFERENCE_COLOR, linestyle=":",
                linewidth=1.5, label="baseline")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel("brightness factor k", fontsize=8, color=TEXT_COLOR)
        _style(ax)
        ax.legend(frameon=False, fontsize=7, loc="lower center")
    axes[0].set_ylabel("F1-macro (mean of 4 models)", fontsize=9, color=TEXT_COLOR)
    fig.suptitle("Brightness channel — illumination robustness without V / L (training set, "
                 "3-fold grouped CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def exposure_table(train: pd.DataFrame, train_norm: pd.DataFrame, models: dict,
                   shifted: dict | None, shifted_norm: dict | None,
                   group_column: str = "group_id") -> pd.DataFrame:
    """Exposure normalization experiment: ``config.EXPOSURE_EXPERIMENTS`` × model × table, F1 at
    every k.

    ``variant`` = ``VARIANT_CURRENT`` (``train``, ``shifted``) or ``VARIANT_NORMALIZED``
    (``train_norm``, ``shifted_norm``). Both tables must contain the same images in the same
    order with the same groups: the folds stay the same and the difference comes only from the
    preprocessing. The baseline is also measured separately on both tables (spots, green ratio and
    hue also come from the normalized image). Without ``shifted`` only the original brightness
    (k = 1) rows are returned.
    """
    if not (train_norm["path"].to_numpy() == train["path"].to_numpy()).all():
        raise ValueError("The normalized table does not contain the training images in the same order")
    if not (train_norm[group_column].to_numpy() == train[group_column].to_numpy()).all():
        raise ValueError("The groups of the normalized table differ from the training set")
    parts = []
    for variant, table, moved in ((VARIANT_CURRENT, train, shifted),
                                  (VARIANT_NORMALIZED, train_norm, shifted_norm)):
        sets = {fs: feature_columns(list(table.columns), fs) for fs in config.EXPOSURE_EXPERIMENTS}
        scores, fitted = compare_feature_sets(table, sets, models, group_column, log=False)
        if moved:
            result = robustness(table, sets, fitted, moved, group_column)
        else:
            result = scores.assign(factor=1.0, mask=MASK_NONE)[["experiment", "model", "factor",
                                                                "mask", "cv_accuracy",
                                                                "cv_f1_macro",
                                                                "cv_f1_macro_fold_std"]]
        parts.append(result.assign(variant=variant))
    result = pd.concat(parts, ignore_index=True)
    result["space"] = result["experiment"].str.split("+").str[0]
    result["fixed"] = result["experiment"].str.contains("fixed")
    return result


def plot_exposure(table: pd.DataFrame, path: Path) -> None:
    """Brightness factor × F1 (mean of 4 models); one panel per space.

    Colour: current (blue) / normalized (orange); solid line colour only, dashed colour + fixed.
    Dotted: baseline, in the same colours.
    """
    spaces = [s for s in config.ABLATION_SPACES if s in set(table["space"])]
    colors = {VARIANT_CURRENT: "#257de0", VARIANT_NORMALIZED: "#f47230"}
    fig, axes = _panels(len(spaces), height=3.7)
    models = table[(table["model"] != "baseline") & table["space"].isin(spaces)]
    for ax, space in zip(axes, spaces):
        for (variant, fixed), rows in models[models["space"] == space].groupby(["variant", "fixed"]):
            mean = rows.groupby("factor")["cv_f1_macro"].mean()
            ax.plot(mean.index, mean.to_numpy(), color=colors[variant], linewidth=2,
                    linestyle="--" if fixed else "-", marker="o", markersize=5,
                    label=f"{space.upper()}{' + fixed' if fixed else ''}, {VARIANT_NAMES[variant]}")
        for variant, rows in table[table["model"] == "baseline"].groupby("variant"):
            b = rows.sort_values("factor")
            ax.plot(b["factor"], b["cv_f1_macro"], color=colors[variant], linestyle=":",
                    linewidth=1.5, label=f"baseline, {VARIANT_NAMES[variant]}")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel("brightness factor k", fontsize=8, color=TEXT_COLOR)
        _style(ax)
        ax.legend(frameon=False, fontsize=6, loc="lower center")
    axes[0].set_ylabel("F1-macro (mean of 4 models)", fontsize=9, color=TEXT_COLOR)
    fig.suptitle("Background-referenced exposure normalization — illumination robustness "
                 "(training set, 3-fold grouped CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def run_groups(train: pd.DataFrame, models: dict, shifted: dict | None, group_column: str,
               metrics: Path, figures: Path) -> None:
    """1–4: cumulative, leave one out, illumination and feature importance."""
    design = ablation_design()
    sets = {fs: feature_columns(list(train.columns), fs) for fs in design["feature_set"].unique()}
    print(f"{len(sets)} feature sets × {len(models)} models")
    scores, fitted = compare_feature_sets(train, sets, models, group_column)
    base = scores[scores["model"] == "baseline"].assign(design="baseline", feature_set="baseline")
    table = design.merge(scores.rename(columns={"experiment": "feature_set"}), on="feature_set")
    table = pd.concat([table, base.drop(columns="experiment")], ignore_index=True)
    table["step"] = table["step"].astype("Int64")            # empty in the baseline row
    table.to_csv(metrics / "ablation.csv", index=False)
    plot_cumulative(table, figures / "ablation_cumulative.png")
    delta = leave_one_out_delta(table)
    plot_leave_one_out(delta, figures / "ablation_leave_one_out.png")
    print("\nCumulative, F1:")
    print(table[table["design"] == DESIGN_ADD].pivot_table(index=["space", "step", "group"],
                                                          columns="model", values="cv_f1_macro")
          .round(3).to_string())
    print("\nLeave one out, ΔF1 = F1(all) − F1(all − group):")
    print(delta.pivot_table(index=["space", "group"], columns="model", values="delta_f1",
                            sort=False).round(3).to_string())

    if "rf" in models:
        full = {s: "+".join((s, *config.ABLATION_GROUPS)) for s in config.ABLATION_SPACES}
        importance = pd.concat([group_importance(fitted[(fs, "rf")].estimator, sets[fs])
                                .assign(space=s) for s, fs in full.items()], ignore_index=True)
        importance.to_csv(metrics / "feature_importance.csv", index=False)
        plot_importance(importance, figures / "feature_importance.png")
        print("\nRF importance (total / per feature):")
        print(importance.pivot(index="group", columns="space",
                               values=["importance", "importance_per_feature"])
              .reindex(importance["group"].unique()).round(3).to_string())

    if shifted:
        robust = robustness(train, sets, fitted, shifted, group_column)
        robust.to_csv(metrics / "ablation_robustness.csv", index=False)
        plot_robustness(robust, table, figures / "ablation_robustness.png")
        view = cumulative_robustness(robust, table)
        for factor in (min(config.BRIGHTNESS_FACTORS), max(config.BRIGHTNESS_FACTORS)):
            print(f"\nIllumination k = {factor:g} (cumulative), F1; column = step:")
            print(view[np.isclose(view["factor"], factor)]
                  .pivot_table(index=["space", "model"], columns="step", values="cv_f1_macro")
                  .round(3).to_string())


def run_luminance(train: pd.DataFrame, models: dict, shifted: dict | None, group_column: str,
                  metrics: Path, figures: Path) -> None:
    """5: brightness channel experiment."""
    table = luminance_table(train, models, shifted, group_column)
    table.to_csv(metrics / "ablation_luminance.csv", index=False)
    view = table.assign(experiment=table["experiment"].map(english_experiment))
    print("\nBrightness channel, F1 (mean of 4 models); column = k:")
    print(view.pivot_table(index="experiment", columns="factor", values="cv_f1_macro",
                           sort=False).round(3).to_string())
    print("\nBrightness channel, F1 per model, k = 1 and the lowest k:")
    lowest = min(view["factor"])
    print(view[np.isclose(view["factor"], 1.0) | np.isclose(view["factor"], lowest)]
          .pivot_table(index=["experiment", "model"], columns="factor", values="cv_f1_macro",
                       sort=False).round(3).to_string())
    if shifted:
        base = robustness(train, {}, {}, shifted, group_column)
        plot_luminance(table, base[base["model"] == "baseline"], figures / "ablation_luminance.png")


def run_exposure(train: pd.DataFrame, train_norm: pd.DataFrame, models: dict,
                 shifted: dict | None, shifted_norm: dict | None, group_column: str,
                 metrics: Path, figures: Path) -> None:
    """6: background-referenced exposure normalization."""
    table = exposure_table(train, train_norm, models, shifted, shifted_norm, group_column)
    table.to_csv(metrics / "ablation_exposure.csv", index=False)
    view = table.assign(variant=table["variant"].map(VARIANT_NAMES))
    print("\nExposure normalization, F1 (mean of 4 models); column = k:")
    print(view[view["model"] != "baseline"]
          .pivot_table(index=["experiment", "variant"], columns="factor", values="cv_f1_macro",
                       sort=False).round(3).to_string())
    print("\nPer model (baseline included):")
    print(view.pivot_table(index=["experiment", "model", "variant"], columns="factor",
                           values="cv_f1_macro", sort=False).round(3).to_string())
    if shifted:
        plot_exposure(table, figures / "ablation_exposure.png")


def main(argv: list[str] | None = None) -> None:
    """Run the ablation measurements (1–5, or 6 with ``--exposure-only``); write tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--features-expnorm", type=Path, default=config.FEATURES_EXPNORM_CSV,
                        help="table extracted with background-referenced exposure normalization (6)")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR,
                        help="results root folder (writes under metrics/ and figures/)")
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"])
    parser.add_argument("--models", default=",".join(config.MODEL_PARAM_GRIDS))
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--luminance-only", action="store_true",
                        help="only the brightness channel experiment (5)")
    parser.add_argument("--exposure-only", action="store_true",
                        help="only the background-referenced exposure normalization experiment (6)")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    models = {k: v for k, v in make_models().items() if k in args.models.split(",")}
    metrics, figures = args.out / "metrics", args.out / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    print(f"Training {len(train)} images, {config.CV_FOLDS}-fold grouped CV ({args.groups})")
    shifted = None
    if not args.skip_robustness:
        shifted = {key: t for key, t in load_shifted(train, config.BRIGHTNESS_FACTORS).items()
                   if not key[1]}                       # mask from the changed image only
    if args.exposure_only:
        train_norm = load_train(args.features_expnorm)
        train_norm = train_norm.set_index("path").loc[train["path"]].reset_index()
        shifted_norm = None
        if not args.skip_robustness:
            shifted_norm = load_shifted(train_norm, config.BRIGHTNESS_FACTORS, mask_options=(False,),
                                        exposure_norm=True)
        run_exposure(train, train_norm, models, shifted, shifted_norm, args.groups, metrics,
                     figures)
    else:
        if not args.luminance_only:
            run_groups(train, models, shifted, args.groups, metrics, figures)
        run_luminance(train, models, shifted, args.groups, metrics, figures)
    print(f"Written: {metrics}/, {figures}/")


if __name__ == "__main__":
    main()
