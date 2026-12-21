"""Intermediate pipeline figures for the report (preprocessing, segmentation, spot map).

Two uses:

- ``--image``: all intermediate stages of a single image (preprocessing, segmentation steps,
  spot map) → into the ``--out`` folder.
- ``--report``: the report's figures. Example images are not chosen by hand but by rule and
  **from the training images only** (``pick_examples``); the chosen names appear in the figure
  titles. The test figures are redrawn from the saved files in ``results/test/`` (the test is not
  run again), and the result figures (``config.REPORT_FIGURES``) are copied to
  ``report/figures/`` because ``results/`` is not in git.

The figures are for illustration only: no threshold or result is chosen here.

Usage::

    python -m src.visualize --image data/raw/Ripe/Ripe_1.jpg --out results/figures/
    python -m src.visualize --report
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from src import config
from src.features import spot_mask
from src.io_utils import load_split, read_image
from src.preprocess import clahe_lightness, preprocess, preprocess_steps
from src.segment import segment_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPOT_COLOR = (255, 0, 255)                 # BGR magenta: spot pixels
LEAK_COLOR = (0, 0, 255)                   # BGR red: pixels added by a rule


def _rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _outline(image: np.ndarray, mask: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    out = image.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def _difference(image: np.ndarray, base: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Pixels that the ``extra`` mask adds to ``base`` in red; outside the masks darkened."""
    out = image.copy()
    union = (base > 0) | (extra > 0)
    out[~union] = (out[~union] * 0.35).astype(np.uint8)
    out[(extra > 0) & (base == 0)] = LEAK_COLOR
    return out


def _spot_view(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Spot pixels in magenta, outside the mask darkened; the second value is the spot ratio."""
    spots = spot_mask(image, mask)
    out = image.copy()
    out[mask == 0] = (out[mask == 0] * 0.35).astype(np.uint8)
    out[spots] = SPOT_COLOR
    area = int((mask > 0).sum())
    return out, (int(spots.sum()) / area if area else 0.0)


def _background_spread(image: np.ndarray) -> float:
    """Largest difference between the background (S < WB_BG_S_MAX) channel means (colour cast)."""
    background = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1] < config.WB_BG_S_MAX
    if background.mean() < config.WB_BG_MIN_RATIO:
        return 0.0
    means = image[background].mean(axis=0)
    return float(means.max() - means.min())


def _grid(panels: list[list[tuple[np.ndarray, str]]], title: str, path: Path,
          size: float = 2.4) -> None:
    rows, cols = len(panels), max(len(r) for r in panels)
    # Extra height per row for two-line titles (so titles do not overlap the image above)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, (size + 0.6) * rows + 0.4),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, row in enumerate(panels):
        for c, (image, name) in enumerate(row):
            ax = axes[r, c]
            ax.imshow(image, cmap=None if image.ndim == 3 else "gray")
            ax.set_title(name, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(h_pad=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def preprocessing_figure(wb_image: np.ndarray, wb_name: str, clahe_image: np.ndarray,
                         clahe_name: str, path: Path) -> None:
    """Top row: original → median → background-referenced white balance (with the background
    colour cast). Bottom row: preprocessing without and with CLAHE; the shadow CLAHE pulls into
    the mask in red."""
    steps = preprocess_steps(wb_image, exposure_norm=False)
    top = [(_rgb(steps["original"]), f"original\nbackground colour cast {_background_spread(steps['median']):.1f}"),
           (_rgb(steps["median"]), "median 3×3"),
           (_rgb(steps["gray_world"]),
            f"white balance\nbackground colour cast {_background_spread(steps['gray_world']):.1f}")]
    plain = preprocess(clahe_image, exposure_norm=False)       # final chain (CLAHE off)
    with_clahe = clahe_lightness(plain)
    mask_plain = segment_steps(plain)["mask"]
    mask_clahe = segment_steps(with_clahe)["mask"]
    grow = (mask_clahe > 0).sum() / max((mask_plain > 0).sum(), 1) - 1
    bottom = [(_rgb(_outline(plain, mask_plain)), "without CLAHE (final) + mask"),
              (_rgb(with_clahe), "with CLAHE"),
              (_rgb(_difference(with_clahe, mask_plain, mask_clahe)),
               f"mask added by CLAHE (red)\narea +{100 * grow:.0f}%")]
    _grid([top, bottom], f"Preprocessing — top: {wb_name}, bottom: {clahe_name} (train)", path, size=2.8)


def segmentation_figure(image: np.ndarray, name: str, dark_image: np.ndarray, dark_name: str,
                        path: Path) -> None:
    """Top row: segmentation steps. Bottom row: the colour rule alone and the rule with the dark
    pixel condition; the blackened regions added by the dark pixel condition in red."""
    processed = preprocess(image, exposure_norm=False)
    s = segment_steps(processed)
    top = [(_rgb(processed), "preprocessed"), (s["s_otsu"], "S, Otsu"), (s["hue"], "hue range"),
           (s["color"], "colour = S AND hue"), (s["dark"], f"dark: V < {config.DARK_V_MAX}"),
           (s["closed"], "OR + opening + closing"), (s["mask"], "largest component\n+ hole filling")]
    processed_dark = preprocess(dark_image, exposure_norm=False)
    color_only = segment_steps(processed_dark, dark_v_max=None)["mask"]
    full = segment_steps(processed_dark)["mask"]
    grow = (full > 0).sum() / max((color_only > 0).sum(), 1) - 1
    bottom = [(_rgb(processed_dark), "preprocessed"),
              (_rgb(_outline(processed_dark, color_only)), "colour rule only"),
              (_rgb(_outline(processed_dark, full)), "colour OR dark (final rule)"),
              (_rgb(_difference(processed_dark, color_only, full)),
               f"added by dark condition (red)\narea +{100 * grow:.0f}%")]
    _grid([top, bottom], f"Segmentation — top: {name}, bottom: {dark_name} (train)", path, size=2.2)


def class_examples_figure(examples: dict[str, tuple[np.ndarray, str]], path: Path) -> None:
    """Dataset figure: one raw (unprocessed) training image per class, in ripeness order."""
    row = [(_rgb(examples[label][0]), f"{label}\n{examples[label][1]}")
           for label in config.CLASSES if label in examples]
    _grid([row], "Class examples — training image with mean hue closest to the class median",
          path, size=2.2)


def pick_misclassified(predictions: pd.DataFrame, column: str = "main") -> list[pd.Series]:
    """Representative test errors per error type (config.MISCLASSIFIED_EXAMPLE_TYPES): chosen at
    equal steps in file number order (by rule; no choice by eye). Only the saved predictions are
    read; the test is not run again."""
    rows = predictions.assign(number=predictions["path"].str.extract(r"_(\d+)\.")[0].astype(int))
    picks = []
    for true, predicted, n in config.MISCLASSIFIED_EXAMPLE_TYPES:
        wrong = rows[(rows["label"] == true) & (rows[column] == predicted)].sort_values("number")
        if wrong.empty:
            continue
        positions = np.unique(np.linspace(0, len(wrong) - 1, min(n, len(wrong))).round().astype(int))
        picks += [wrong.iloc[i] for i in positions]
    return picks


def misclassified_examples_figure(picks: list[pd.Series], raw_dir: Path, path: Path,
                                  cols: int = 4) -> None:
    """Error analysis figure: the chosen test errors, with the file name and true → predicted in
    the title."""
    panels = [(_rgb(read_image(raw_dir / row["path"])),
               f"{Path(row['path']).stem}\n{row['label']} → {row['main']}") for row in picks]
    _grid([panels[i:i + cols] for i in range(0, len(panels), cols)],
          "Misclassified test images (main model) — true → predicted", path, size=1.9)


def spot_maps_figure(examples: dict[str, tuple[np.ndarray, str]], path: Path) -> None:
    """One example per class: mask boundary and spot map (magenta) with the spot ratio."""
    top, bottom = [], []
    for label in config.CLASSES:
        if label not in examples:
            continue
        image, name = examples[label]
        processed = preprocess(image, exposure_norm=False)
        mask = segment_steps(processed)["mask"]
        view, ratio = _spot_view(processed, mask)
        top.append((_rgb(_outline(processed, mask)), f"{label}\n{name}"))
        bottom.append((_rgb(view), f"spot ratio {ratio:.2f}"))
    _grid([top, bottom], "Brown spot maps — training image with the median spot ratio of each class",
          path, size=2.6)


def image_figures(image: np.ndarray, name: str, out: Path) -> list[Path]:
    """Intermediate stages of a single image: preprocessing, segmentation, spot map."""
    stem = Path(name).stem
    paths = [out / f"{stem}_preprocess.png", out / f"{stem}_segmentation.png",
             out / f"{stem}_spots.png"]
    preprocessing_figure(image, name, image, name, paths[0])
    segmentation_figure(image, name, image, name, paths[1])
    processed = preprocess(image, exposure_norm=False)
    mask = segment_steps(processed)["mask"]
    view, ratio = _spot_view(processed, mask)
    _grid([[(_rgb(_outline(processed, mask)), "mask"), (_rgb(view), f"spot ratio {ratio:.2f}")]],
          name, paths[2], size=3.0)
    return paths


# ---------------------------------------------------------------------------
# Example selection and report figures
# ---------------------------------------------------------------------------

def pick_examples(index: pd.DataFrame, raw_dir: Path, features: pd.DataFrame | None = None
                  ) -> dict[str, str]:
    """Examples for the report figures, from the training images only and by rule.

    - ``wb``: image with the largest background colour cast before white balance (most visible
      effect).
    - ``clahe``: ``ripe`` image whose mask grows the most with CLAHE on (the shadow leak of 3.1).
    - ``dark``: ``overripe`` image whose mask the dark pixel condition enlarges the most (3.3).
    - ``segment``: ``semi_ripe`` image whose mask area is closest to the median (typical example).
    - ``spot_<class>``: image whose spot ratio is closest to the class median (if ``features`` is
      given).
    - ``class_<class>``: image whose mean hue (``hsv_h_mean``) is closest to the class median
      (dataset figure; shows the typical colour of the class; if the column is in ``features``).
    """
    train = index[index["split"] == "train"]
    wb, clahe, dark, area = {}, {}, {}, {}
    for row in train.itertuples():
        steps = preprocess_steps(read_image(raw_dir / row.path), exposure_norm=False)
        wb[row.path] = _background_spread(steps["median"])
        processed = list(steps.values())[-1]                  # = preprocess(...)
        mask = segment_steps(processed)["mask"]
        n = max(int((mask > 0).sum()), 1)
        if row.label == "ripe":
            clahe[row.path] = int((segment_steps(clahe_lightness(processed))["mask"] > 0).sum()) / n
        if row.label == "overripe":
            dark[row.path] = n / max(int((segment_steps(processed, dark_v_max=None)["mask"] > 0)
                                         .sum()), 1)
        if row.label == "semi_ripe":
            area[row.path] = n
    picks = {"wb": max(wb, key=wb.get), "clahe": max(clahe, key=clahe.get),
             "dark": max(dark, key=dark.get)}
    median_area = float(np.median(list(area.values())))
    picks["segment"] = min(area, key=lambda p: abs(area[p] - median_area))
    if features is not None:
        table = features[features["split"] == "train"]
        for label, rows in table.groupby("label"):
            target = rows["spot_ratio"].median()
            picks[f"spot_{label}"] = rows.loc[(rows["spot_ratio"] - target).abs().idxmin(), "path"]
            if "hsv_h_mean" in rows:
                hue = rows["hsv_h_mean"]
                picks[f"class_{label}"] = rows.loc[(hue - hue.median()).abs().idxmin(), "path"]
    return picks


def collect_report_figures(destination: Path = config.REPORT_FIGURES_DIR) -> list[str]:
    """Copy ``config.REPORT_FIGURES`` to ``destination``; return the list of those not found."""
    destination.mkdir(parents=True, exist_ok=True)
    missing = []
    for relative in config.REPORT_FIGURES:
        source = config.ROOT_DIR / relative
        if source.is_file():
            shutil.copy2(source, destination / source.name)
        else:
            missing.append(relative)
    return missing


def test_figures(test_dir: Path, out: Path, raw_dir: Path = config.RAW_DIR) -> list[Path]:
    """Redraw the final test figures from the saved tables (with English text); the test is not
    run again and results/test/ does not change."""
    from src.baseline import plot_confusion
    from src.evaluate import (confusion_title, misclassified_title, plot_misclassified,
                              plot_robustness)
    written = []
    for column in ("main", "baseline"):
        csv = test_dir / f"confusion_{column}.csv"
        if csv.is_file():
            matrix = pd.read_csv(csv, index_col=0).loc[list(config.CLASSES), list(config.CLASSES)]
            path = out / f"confusion_{column}.png"
            plot_confusion(matrix.to_numpy(), confusion_title(column, int(matrix.to_numpy().sum())), path)
            written.append(path)
    csv = test_dir / "test_robustness.csv"
    if csv.is_file():
        plot_robustness(pd.read_csv(csv), out / "test_robustness.png")
        written.append(out / "test_robustness.png")
    csv = test_dir / "test_predictions.csv"
    if csv.is_file():
        path = out / "misclassified_main.png"
        plot_misclassified(pd.read_csv(csv), "main", raw_dir, misclassified_title("main"), path)
        written.append(path)
    return written


def report_figures(raw_dir: Path, features_csv: Path, out: Path = config.REPORT_FIGURES_DIR
                   ) -> dict[str, str]:
    """Produce the report's pipeline figures and collect the result figures; return the chosen
    examples."""
    index = load_split()
    features = pd.read_csv(features_csv) if Path(features_csv).is_file() else None
    picks = pick_examples(index, raw_dir, features)
    name = lambda key: Path(picks[key]).stem
    load = lambda key: read_image(raw_dir / picks[key])
    preprocessing_figure(load("wb"), name("wb"), load("clahe"), name("clahe"),
                         out / "pipeline_preprocess.png")
    segmentation_figure(load("segment"), name("segment"), load("dark"), name("dark"),
                        out / "pipeline_segmentation.png")
    spots = {key.removeprefix("spot_"): (load(key), name(key)) for key in picks if key.startswith("spot_")}
    if spots:
        spot_maps_figure(spots, out / "spot_maps.png")
    classes = {key.removeprefix("class_"): (load(key), name(key)) for key in picks
               if key.startswith("class_")}
    if classes:
        class_examples_figure(classes, out / "dataset_examples.png")
    predictions_csv = config.TEST_DIR / "test_predictions.csv"
    if predictions_csv.is_file():
        misclassified_examples_figure(pick_misclassified(pd.read_csv(predictions_csv)), raw_dir,
                                      out / "misclassified_examples.png")
    test_figures(config.TEST_DIR, out, raw_dir)
    missing = collect_report_figures(out)
    if missing:
        print("Result figures not found (run the producing scripts first):", *missing, sep="\n  ")
    return picks


def main(argv: list[str] | None = None) -> None:
    """Command line: single image figures or report figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, help="intermediate stages of a single image")
    parser.add_argument("--out", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--report", action="store_true",
                        help="report figures → report/figures/ (examples from the training set only)")
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR)
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    args = parser.parse_args(argv)
    if not args.image and not args.report:
        parser.error("--image or --report is required")
    if args.image:
        for path in image_figures(read_image(args.image), args.image.name, args.out):
            print(f"Written: {path}")
    if args.report:
        picks = report_figures(args.raw, args.features)
        print("Chosen examples (training set):")
        for key, path in picks.items():
            print(f"  {key:16s} {path}")
        print(f"Written: {config.REPORT_FIGURES_DIR}/")


if __name__ == "__main__":
    main()
