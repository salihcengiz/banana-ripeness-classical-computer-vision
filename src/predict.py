"""End-to-end prediction for a single image (CLI): ripeness label + confidence score.

The chain is the same one that builds the feature table (``extract_features.process_image``):
preprocessing → HSV segmentation → features from inside the mask → main model. The main model
is ``models/all/best_model.joblib`` saved by ``train.py`` (all features, Random Forest;
history [53], [55]). The confidence score is the largest of the model's class probabilities;
for a Random Forest it is the share of tree votes, not a calibrated probability.

Warnings (they do not change the prediction, they tell how reliable it is):

- no banana found (empty mask) → no prediction is made;
- banana too small (less than 1% of the image);
- no white background found → white balance not applied (models were trained on white paper);
- banana extends beyond the frame → shape features measure the cut-off banana;
- more than one component in cluster mode.

Usage::

    python -m src.predict --image path/to/banana.jpg
    python -m src.predict --image banana.jpg --out results/predictions/banana.png --json
    python -m src.predict --image bunch.jpg --all-components
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd

from src import config
from src.features import extract_all, spot_mask
from src.io_utils import read_image
from src.preprocess import preprocess
from src.segment import segment_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_MODEL = config.MODELS_DIR / "all" / "best_model.joblib"
MIN_BANANA_RATIO = config.MIN_COMPONENT_AREA_RATIO     # a banana smaller than this gets the "too small" warning


def load_model(path: Path = DEFAULT_MODEL) -> dict:
    """The model bundle saved by ``train.py``: ``model``, ``columns``, ``name``, ``feature_set``."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} missing. First run: python -m src.train --feature-set all")
    bundle = joblib.load(path)
    missing = {"model", "columns"} - set(bundle)
    if missing:
        raise ValueError(f"{path} is not the expected model bundle (missing: {sorted(missing)})")
    return bundle


def _background_ratio(image: np.ndarray) -> float:
    """Share of low-saturation background pixels, the reference of the white balance."""
    return float((cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1] < config.WB_BG_S_MAX).mean())


def predict_image(image: np.ndarray, bundle: dict, all_components: bool = False) -> dict:
    """Prediction and intermediate results for a BGR image (writes no files).

    Returns: ``label`` (None if there is no banana), ``confidence``, ``probabilities`` (class →
    probability; empty if the model gives no probabilities), ``warnings`` and, for the figure,
    ``processed``, ``mask``, ``spots``, ``features``.
    """
    processed = preprocess(image)
    steps = segment_steps(processed, all_components=all_components)
    mask = steps["mask"]
    warnings = []
    area_ratio = float((mask > 0).mean())
    result = {"label": None, "confidence": None, "probabilities": {}, "warnings": warnings,
              "banana_area_ratio": area_ratio, "processed": processed, "mask": mask,
              "spots": np.zeros(mask.shape, dtype=bool), "features": {}}
    if _background_ratio(image) < config.WB_BG_MIN_RATIO:
        warnings.append("no white background found: white balance not applied (models were "
                        "trained on a white paper background)")
    if not mask.any():
        warnings.append("no banana found (empty mask): no prediction made")
        return result
    if area_ratio < MIN_BANANA_RATIO:
        warnings.append(f"banana too small ({100 * area_ratio:.1f}% of the image)")
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.any():
        warnings.append("banana extends beyond the frame: shape features measure the cut-off banana")
    if all_components:
        n = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)[0] - 1
        if n > 1:
            warnings.append(f"cluster mode: {n} components evaluated together")

    features = extract_all(processed, mask)
    row = pd.DataFrame([features])[bundle["columns"]]          # column order used in training
    model = bundle["model"]
    label = str(model.predict(row)[0])
    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(row)[0]
        probabilities = {str(c): float(p) for c, p in zip(model.classes_, proba)}
    result.update(label=label, probabilities=probabilities, features=features,
                  confidence=probabilities.get(label), spots=spot_mask(processed, mask))
    return result


def plot_prediction(image: np.ndarray, result: dict, path: Path, title: str = "") -> None:
    """Four panels: original, mask outline, spot map, class probabilities."""
    rgb = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    processed, mask, spots = result["processed"], result["mask"], result["spots"]
    outlined = processed.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outlined, contours, -1, (0, 0, 255), 2)
    spot_view = processed.copy()
    spot_view[mask == 0] = (spot_view[mask == 0] * 0.3).astype(np.uint8)
    spot_view[spots] = (255, 0, 255)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    panels = [(rgb(image), "original"), (rgb(outlined), "preprocessing + mask"),
              (rgb(spot_view), f"spot map ({result['features'].get('spot_ratio', 0):.2f})")]
    for ax, (img, name) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    ax = axes[3]
    classes = list(config.CLASSES)
    values = [result["probabilities"].get(c, 0.0) for c in classes]
    colors = ["#257de0" if c == result["label"] else "#bbbbbb" for c in classes]
    ax.barh(classes[::-1], values[::-1], color=colors[::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=8)
    headline = (f"prediction: {result['label']} ({result['confidence']:.2f})"
                if result["label"] and result["confidence"] is not None
                else f"prediction: {result['label']}")
    ax.set_title(headline, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary(result: dict, image_path: Path) -> dict:
    """A summary that can be written to JSON (arrays excluded)."""
    keys = ("label", "confidence", "probabilities", "banana_area_ratio", "warnings")
    out = {"image": str(image_path), **{k: result[k] for k in keys}}
    for name in ("spot_ratio", "ratio_green", "hsv_h_mean"):     # features of the baseline
        if name in result["features"]:
            out[name] = float(result["features"][name])
    return out


def main(argv: list[str] | None = None) -> None:
    """Command line: prints the prediction; optional figure and JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, help="intermediate stage figure (e.g. results/predictions/x.png)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--all-components", action="store_true",
                        help="cluster mode: evaluate all large components together")
    args = parser.parse_args(argv)

    bundle = load_model(args.model)
    image = read_image(args.image)
    result = predict_image(image, bundle, args.all_components)
    info = summary(result, args.image)
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        if result["label"] is None:
            print("No prediction could be made.")
        else:
            confidence = f" (confidence {result['confidence']:.2f})" if result["confidence"] is not None else ""
            print(f"{args.image.name}: {result['label']}{confidence}")
            for name, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
                print(f"  {name:10s} {p:.3f}")
        for warning in result["warnings"]:
            print(f"  warning: {warning}")
    if args.out:
        plot_prediction(image, result, args.out, title=args.image.name)
        print(f"Figure: {args.out}")


if __name__ == "__main__":
    main()
