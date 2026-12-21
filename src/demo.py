"""Demo: every image processing step of a single image and the result (for presentation).

Since the course focuses on image processing, the demo shows every intermediate step up to the
feature vector and gives the model's decision at the end (history [61]):

1. **Preprocessing:** original → median 3×3 → background-referenced gray-world white balance →
   background-based exposure normalization (display only; off in the main chain, history [50])
   and the background pixels that serve as the white balance reference.
2. **HSV and thresholds:** H, S, V channels; Otsu threshold on S, hue range, dark pixel condition.
3. **Mask:** colour condition (S AND hue) → OR dark → opening + closing → largest component +
   hole filling → final mask.
4. **Features:** spot map (brown / dark in separate colours), green and yellow pixels,
   LBP texture codes, hue histogram and the main feature values.
5. **Decision:** the decision path of the rule-based baseline (thresholds from train only), the
   class probabilities of the main model, the prediction and the warnings.

The chain is the chain of ``predict.py``; the prediction and probabilities come from the same
function. No threshold or model is chosen here.

Usage::

    python -m src.demo --image data/raw/Ripe/Ripe_1.jpg
    python -m src.demo --image banana.jpg --out results/demo/ --steps --json
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from skimage.feature import local_binary_pattern

from src import config
from src.baseline import RuleBasedClassifier
from src.io_utils import read_image, write_image
from src.predict import DEFAULT_MODEL, load_model, predict_image, summary
from src.preprocess import normalize_exposure, preprocess_steps
from src.segment import segment_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEMO_DIR = config.RESULTS_DIR / "demo"
BROWN_COLOR = (255, 0, 255)                  # BGR magenta: brown spot
DARK_COLOR = (224, 125, 37)                  # BGR blue (#257de0): dark / blackened spot
GREEN_COLOR = (0, 170, 0)
YELLOW_COLOR = (0, 215, 255)
TEXT = "#191919"


# ---------------------------------------------------------------------------
# Computation (writes no files)
# ---------------------------------------------------------------------------

def _background(image: np.ndarray) -> np.ndarray:
    """Reference of the white balance and exposure normalization: pixels with S < WB_BG_S_MAX."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1] < config.WB_BG_S_MAX


def _spread(image: np.ndarray) -> float:
    """Largest difference between the background's channel means (colour cast); 0 without background."""
    background = _background(image)
    if background.mean() < config.WB_BG_MIN_RATIO:
        return 0.0
    means = image[background].mean(axis=0)
    return float(means.max() - means.min())


def fit_baseline(features_csv: Path = config.FEATURES_CSV) -> RuleBasedClassifier | None:
    """Rule-based model with thresholds from the train rows only (same as ``baseline.py``)."""
    if not Path(features_csv).is_file():
        return None
    table = pd.read_csv(features_csv)
    train = table[table["split"] == "train"]
    return RuleBasedClassifier().fit(train, train["label"].to_numpy())


def baseline_path(features: dict[str, float], baseline: RuleBasedClassifier) -> list[dict]:
    """Steps of the decision list: value, threshold and whether it holds, for each rule.

    The first rule that holds decides the class; if none holds, the default class. The last
    row returned is the decision itself.
    """
    steps = []
    for label, feature in baseline.rules:
        value, threshold = float(features[feature]), float(baseline.thresholds_[feature])
        hit = value >= threshold
        steps.append({"rule": f"{feature} ≥ {threshold:.3f} → {label}", "value": value,
                      "hit": hit, "label": label})
        if hit:
            return steps
    steps.append({"rule": f"none → {baseline.default}", "value": None, "hit": True,
                  "label": baseline.default})
    return steps


def demo_steps(image: np.ndarray, bundle: dict, baseline: RuleBasedClassifier | None = None,
               all_components: bool = False) -> dict:
    """All intermediate steps, features and the decision for the image (as arrays and numbers).

    The prediction comes from ``predict.predict_image``; the intermediate steps are recomputed
    with the same functions (preprocessing, segmentation) and the final image / mask equal its own.
    """
    prediction = predict_image(image, bundle, all_components)
    pre = preprocess_steps(image, exposure_norm=False)
    processed = prediction["processed"]
    seg = segment_steps(processed, all_components=all_components)
    hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
    mask = seg["mask"] > 0

    # Otsu threshold on S (same rule as segment.segment_steps; for display only)
    otsu, _ = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    s_threshold = max(float(otsu), float(config.SEG_S_MIN))

    # Background-based exposure normalization (experiment; off in the main chain)
    background = _background(processed)
    reference_v = float(np.median(hsv[..., 2][background])) if background.any() else 0.0
    exposure = normalize_exposure(processed)

    # Spot types: the dark (V < SPOT_DARK_V_MAX) and brown parts of the final spot mask
    spots = prediction["spots"]
    dark_spots = spots & (hsv[..., 2] < config.SPOT_DARK_V_MAX)
    brown_spots = spots & ~dark_spots

    # Green / yellow pixels (same conditions as features.color_ratio_features)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    reliable = mask & (sat >= config.COLOR_RATIO_S_MIN) & (val >= config.COLOR_RATIO_V_MIN)
    green = reliable & (hue >= config.GREEN_HUE_RANGE[0]) & (hue < config.GREEN_HUE_RANGE[1])
    yellow = reliable & (hue >= config.YELLOW_HUE_RANGE[0]) & (hue < config.YELLOW_HUE_RANGE[1])

    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, config.LBP_P, config.LBP_R, config.LBP_METHOD)

    features = prediction["features"]
    return {
        "prediction": prediction,
        "images": {"original": pre["original"], "median": pre["median"],
                   "white_balance": pre.get("gray_world", pre["median"]),
                   "exposure": exposure, "processed": processed},
        "hsv": hsv, "segment": seg, "mask": mask, "background": background,
        "brown_spots": brown_spots, "dark_spots": dark_spots, "green": green, "yellow": yellow,
        "lbp": lbp,
        "stats": {"spread_before": _spread(pre["median"]), "spread_after": _spread(processed),
                  "background_ratio": float(background.mean()), "s_threshold": s_threshold,
                  "reference_v": reference_v,
                  "exposure_gain": (config.EXPOSURE_TARGET_V / reference_v) if reference_v else 1.0,
                  "mask_ratio": float(mask.mean())},
        "baseline": baseline_path(features, baseline) if (baseline is not None and features) else [],
    }


# ---------------------------------------------------------------------------
# Images and figure
# ---------------------------------------------------------------------------

def _overlay(image: np.ndarray, layers: list[tuple[np.ndarray, tuple[int, int, int]]],
             mask: np.ndarray | None = None) -> np.ndarray:
    """Coloured pixel layers over the image, darkened outside the mask."""
    out = image.copy()
    if mask is not None:
        out[~mask] = (out[~mask] * 0.3).astype(np.uint8)
    for pixels, color in layers:
        out[pixels] = color
    return out


def _outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    return out


def step_images(result: dict) -> list[tuple[str, np.ndarray, str]]:
    """In order (file name, BGR or gray image, title); the images of the figure and of ``--steps``."""
    images, seg, stats, mask = result["images"], result["segment"], result["stats"], result["mask"]
    hsv = result["hsv"]
    hue_view = cv2.cvtColor(np.dstack([hsv[..., 0], np.full_like(hsv[..., 0], 255),
                                       np.full_like(hsv[..., 0], 255)]), cv2.COLOR_HSV2BGR)
    lbp = result["lbp"]
    lbp_view = np.where(mask, (lbp * 255 / max(lbp.max(), 1)).astype(np.uint8), 0)
    processed = images["processed"]
    return [
        ("01_original", images["original"], "1a original"),
        ("02_median", images["median"], "1b median 3×3"),
        ("03_white_balance", images["white_balance"],
         f"1c white balance\nbackground colour spread {stats['spread_before']:.1f} → {stats['spread_after']:.1f}"),
        ("04_exposure", images["exposure"],
         f"1d exposure normalization (experiment)\nbackground V {stats['reference_v']:.0f} → "
         f"{config.EXPOSURE_TARGET_V}; off in the model"),
        ("05_background", _overlay(processed, [], result["background"]),
         f"1e background reference (S < {config.WB_BG_S_MAX})\n{100 * stats['background_ratio']:.0f}%"),
        ("06_hue", hue_view, "2a H (hue, at full saturation)"),
        ("07_saturation", hsv[..., 1], "2b S (saturation)"),
        ("08_value", hsv[..., 2], "2c V (value)"),
        ("09_s_otsu", seg["s_otsu"], f"2d S > {stats['s_threshold']:.0f} (Otsu)"),
        ("10_hue_range", seg["hue"], f"2e hue {config.BANANA_HUE_RANGE[0]}–{config.BANANA_HUE_RANGE[1]}"),
        ("11_dark", seg["dark"], f"2f dark: V < {config.DARK_V_MAX}"),
        ("12_color", seg["color"], "3a colour = S AND hue"),
        ("13_combined", seg["combined"], "3b colour OR dark"),
        ("14_morphology", seg["closed"], "3c opening + closing"),
        ("15_mask", seg["mask"], f"3d largest component + holes\nbanana {100 * stats['mask_ratio']:.1f}%"),
        ("16_outline", _outline(processed, mask), "3e mask outline"),
        ("17_spots", _overlay(processed, [(result["brown_spots"], BROWN_COLOR),
                                          (result["dark_spots"], DARK_COLOR)], mask),
         "4a spots: brown (magenta)\ndark (blue)"),
        ("18_green_yellow", _overlay(processed, [(result["green"], GREEN_COLOR),
                                                 (result["yellow"], YELLOW_COLOR)], mask),
         "4b green and yellow pixels"),
        ("19_lbp", lbp_view, f"4c LBP codes (P={config.LBP_P}, R={config.LBP_R})"),
    ]


def _feature_lines(result: dict) -> list[str]:
    features = result["prediction"]["features"]
    if not features:
        return ["no features (no banana found)"]
    names = [("mean hue H", "hsv_h_mean", "{:.1f}"), ("spot ratio", "spot_ratio", "{:.3f}"),
             ("spot count", "spot_count", "{:.0f}"), ("green ratio", "ratio_green", "{:.3f}"),
             ("yellow ratio", "ratio_yellow", "{:.3f}"), ("Lab a* mean", "lab_a_mean", "{:.1f}"),
             ("Lab b* mean", "lab_b_mean", "{:.1f}"), ("V mean", "hsv_v_mean", "{:.1f}"),
             ("GLCM contrast (d=1)", "glcm_contrast_d1", "{:.2f}"),
             ("solidity", "shape_solidity", "{:.3f}")]
    lines = [f"{label:<22s}{fmt.format(features[key])}" for label, key, fmt in names if key in features]
    return lines + [f"({len(features)} features; the model uses all {len(features)} columns)"]


def _text_panel(ax, title: str, lines: list[str], size: int = 8, width: int | None = None) -> None:
    """Monospaced text panel with a title; long lines are wrapped if ``width`` is given."""
    if width:
        lines = [part for line in lines for part in textwrap.wrap(line, width, subsequent_indent="  ")]
    ax.axis("off")
    ax.set_title(title, fontsize=9, loc="left", color=TEXT)
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=size,
            color=TEXT, transform=ax.transAxes)


def plot_demo(result: dict, path: Path, title: str = "") -> None:
    """One-page demo figure: 4 rows of intermediate steps + a decision row."""
    steps = step_images(result)
    prediction = result["prediction"]
    fig = plt.figure(figsize=(19, 15))
    grid = GridSpec(5, 6, figure=fig, height_ratios=[1, 1, 1, 1, 0.9], hspace=0.35, wspace=0.15)
    rows = [steps[0:5], steps[5:11], steps[11:16], steps[16:19]]
    row_axes = []                                  # to align the row labels
    for r, row in enumerate(rows):
        for c, (_, image, name) in enumerate(row):
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image,
                      cmap=None if image.ndim == 3 else "gray")
            ax.set_title(name, fontsize=8, color=TEXT)
            ax.axis("off")
            if c == 0:
                row_axes.append(ax)

    # Row 4: hue histogram and feature summary
    ax = fig.add_subplot(grid[3, 3])
    hue = result["hsv"][..., 0][result["mask"]]
    if hue.size:
        ax.hist(hue, bins=45, range=(0, 90), color="#257de0")
        mean = prediction["features"].get("hsv_h_mean")
        if mean is not None:
            ax.axvline(mean, color=TEXT, linewidth=1.5, linestyle="--")
            ax.text(mean, ax.get_ylim()[1] * 0.92, f" mean {mean:.1f}", fontsize=7, color=TEXT)
    ax.set_title("4d hue histogram inside the mask", fontsize=8, color=TEXT)
    ax.set_xlabel("H (0–179)", fontsize=7)
    ax.tick_params(labelsize=7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _text_panel(fig.add_subplot(grid[3, 4:]), "4e features (inside the mask)", _feature_lines(result))

    # Row 5: rule-based decision path, probabilities, result
    lines = []
    for step in result["baseline"]:
        value = "" if step["value"] is None else f"  value {step['value']:.3f}"
        lines.append(f"{'✔' if step['hit'] else '✘'} {step['rule']}{value}")
    if not lines:
        lines = ["(no features.csv or no banana found)"]
    else:
        lines.append(f"decision: {result['baseline'][-1]['label']}")
    decision_ax = fig.add_subplot(grid[4, 0:2])
    row_axes.append(decision_ax)
    _text_panel(decision_ax, "5a rule-based baseline (thresholds from train)", lines)

    ax = fig.add_subplot(grid[4, 2:4])
    classes = list(config.CLASSES)
    values = [prediction["probabilities"].get(c, 0.0) for c in classes]
    colors = ["#257de0" if c == prediction["label"] else "#c8c8c8" for c in classes]
    ax.barh(classes[::-1], values[::-1], color=colors[::-1])
    for i, v in enumerate(values[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7, color=TEXT)
    ax.set_xlim(0, 1.1)
    ax.set_title("5b main model (all features, RF): probabilities", fontsize=8, color=TEXT)
    ax.tick_params(labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if prediction["label"] is None:
        headline = ["no prediction made"]
    else:
        confidence = prediction["confidence"]
        headline = [f"PREDICTION: {prediction['label']}"
                    + (f"  (confidence {confidence:.2f})" if confidence is not None else "")]
    if result["baseline"]:
        headline.append(f"baseline: {result['baseline'][-1]['label']}")
    headline += [f"warning: {w}" for w in prediction["warnings"]] or ["no warnings"]
    _text_panel(fig.add_subplot(grid[4, 4:]), "5c result", headline, size=10, width=42)

    names = ["1 preprocessing", "2 HSV and thresholds", "3 mask", "4 features", "5 decision"]
    for ax, name in zip(row_axes, names):          # at the vertical centre of each row's first panel
        box = ax.get_position()
        fig.text(box.x0 - 0.02, box.y0 + box.height / 2, name, rotation=90, fontsize=11,
                 color=TEXT, va="center", ha="right")
    fig.suptitle(title, fontsize=13, color=TEXT, y=0.995)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def demo_summary(result: dict, image_path: Path) -> dict:
    """A summary that can be written to JSON: prediction, baseline decision path and step measures."""
    out = summary(result["prediction"], image_path)
    out["baseline_path"] = [{k: v for k, v in step.items()} for step in result["baseline"]]
    out["baseline_label"] = result["baseline"][-1]["label"] if result["baseline"] else None
    out["steps"] = {k: round(v, 4) for k, v in result["stats"].items()}
    return out


def main(argv: list[str] | None = None) -> None:
    """Command line: demo figure; optional step images and JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEMO_DIR, help="output folder")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV,
                        help="for the baseline thresholds (train rows only)")
    parser.add_argument("--steps", action="store_true", help="also write each step as a separate PNG")
    parser.add_argument("--json", action="store_true", help="write the summary to a JSON file")
    parser.add_argument("--all-components", action="store_true", help="cluster mode")
    args = parser.parse_args(argv)

    image = read_image(args.image)
    result = demo_steps(image, load_model(args.model), fit_baseline(args.features),
                        args.all_components)
    stem = args.image.stem
    figure = args.out / f"{stem}_demo.png"
    plot_demo(result, figure, title=f"{args.image.name} — classical image processing chain and decision")
    print(f"Demo figure: {figure}")
    if args.steps:
        folder = args.out / f"{stem}_steps"
        for name, img, _ in step_images(result):
            write_image(folder / f"{name}.png", img)
        print(f"Step images: {folder}/")
    info = demo_summary(result, args.image)
    if args.json:
        path = args.out / f"{stem}_demo.json"
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Summary: {path}")
    label = info["label"] or "no prediction made"
    confidence = f" (confidence {info['confidence']:.2f})" if info["confidence"] is not None else ""
    print(f"{args.image.name}: {label}{confidence}; baseline: {info['baseline_label']}")
    for warning in info["warnings"]:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
