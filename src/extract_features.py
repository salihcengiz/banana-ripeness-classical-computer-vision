"""Preprocessing → segmentation → feature extraction for the whole dataset.

The image list and labels are read from the fixed split file (``splits/split.csv``), so
``path``, ``label``, ``group_id`` and ``split`` are the same everywhere. If the files in
``data/raw`` do not match this list exactly, the script stops (so it never runs silently with
an old split).

Output: ``data/features/features.csv``. Each row is an image; the columns are first
``config.META_COLUMNS``, then the features in the order of ``features.extract_all``
(rgb_/hsv_/lab_/spot_/ratio_/glcm_/lbp_/shape_). Optionally, example mask images for quality
control are written under ``results/masks/``.

Usage::

    python -m src.extract_features --data data/raw --out data/features/features.csv --save-masks 20
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.features import extract_all
from src.io_utils import list_images, load_split, read_image, write_image
from src.preprocess import preprocess
from src.segment import banana_mask


def brightness_csv(factor: float, mask_from_original: bool = False,
                   exposure_norm: bool = False) -> Path:
    """Path of the feature table with changed brightness (e.g. ``features_brightness_0.6.csv``).

    ``exposure_norm``: table extracted with background-referenced exposure normalization
    (``features_expnorm_brightness_0.6.csv``).
    """
    stem = "features_expnorm" if exposure_norm else "features"
    suffix = "_origmask" if mask_from_original else ""
    return config.FEATURES_DIR / f"{stem}_brightness_{factor:g}{suffix}.csv"


def change_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every channel of the image by ``factor`` (clipped to 0–255).

    For the illumination robustness test: when the light intensity changes, the camera image
    scales approximately linearly. Applied to the image as read, before preprocessing.
    """
    return np.clip(np.rint(image.astype(np.float32) * factor), 0, 255).astype(np.uint8)


def process_image(image: np.ndarray, brightness: float = 1.0,
                  mask_from_original: bool = False,
                  exposure_norm: bool | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Stages 1–3 for one image: preprocessing, mask and feature dictionary.

    Every experiment uses the same chain; the mask is computed in HSV and the features come from
    inside the mask. If ``brightness != 1`` the image is first changed with
    ``change_brightness`` and goes through the whole chain. With ``mask_from_original`` the mask
    is taken from the unchanged image, so the effect of brightness on the features alone is
    measured separately from its effect on the segmentation. ``exposure_norm``:
    background-referenced exposure normalization (see ``preprocess.preprocess_steps``); the mask
    is also taken from the normalized image.
    """
    processed = preprocess(change_brightness(image, brightness) if brightness != 1 else image,
                           exposure_norm)
    mask = banana_mask(preprocess(image, exposure_norm) if mask_from_original else processed)
    return mask, extract_all(processed, mask)


def check_index(index: pd.DataFrame, raw_dir: Path) -> None:
    """Check that the split file and the images in ``raw_dir`` are exactly the same.

    Raises a clear error if they differ (missing/extra files, different labels). The split file
    is fixed in git; if the data folder differs, the results are no longer comparable with the
    team's other runs.
    """
    missing = [c for c in config.META_COLUMNS if c not in index.columns]
    if missing:
        raise ValueError(f"Column missing in the split file: {missing}")
    on_disk = list_images(raw_dir).set_index("path")["label"]
    listed = index.set_index("path")["label"]
    only_disk = sorted(set(on_disk.index) - set(listed.index))
    only_split = sorted(set(listed.index) - set(on_disk.index))
    if only_disk or only_split:
        raise ValueError(f"The split file and {raw_dir} do not match. Only in the folder: "
                         f"{only_disk[:5]}; only in the split: {only_split[:5]}")
    wrong = (on_disk[listed.index] != listed).sum()
    if wrong:
        raise ValueError(f"{wrong} images have a different label than in the split file")


def extract_table(index: pd.DataFrame, raw_dir: Path, progress: bool = True,
                  brightness: float = 1.0, mask_from_original: bool = False,
                  exposure_norm: bool | None = None
                  ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """A feature row for every image in ``index``; also the masks (``path`` → mask).

    The row order is the order of ``index``. It is checked that all rows have the same columns
    in the same order and that no value is NaN/infinite. See ``process_image`` for
    ``brightness``, ``mask_from_original`` and ``exposure_norm``.
    """
    rows, masks, columns = [], {}, None
    for path in tqdm(index["path"], desc="features", disable=not progress):
        mask, features = process_image(read_image(raw_dir / path), brightness, mask_from_original,
                                       exposure_norm)
        if columns is None:
            columns = list(features)
        elif list(features) != columns:
            raise RuntimeError(f"{path}: feature columns differ from the other images")
        rows.append(list(features.values()))
        masks[path] = mask
    values = pd.DataFrame(rows, columns=columns, index=index.index)
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise RuntimeError("The feature table contains NaN or infinite values")
    table = pd.concat([index[list(config.META_COLUMNS)], values], axis=1)
    return table, masks


def mask_examples(index: pd.DataFrame, count: int) -> list[str]:
    """Example images for quality control: training only, equal per class, fixed seed.

    Test images are not chosen: these images are inspected by eye and decisions are made from
    them; the test set must not influence decisions.
    """
    train = index[index["split"] == "train"]
    per_class = -(-count // len(config.CLASSES))          # ceiling division
    picks = [train[train["label"] == c].sample(min(per_class, (train["label"] == c).sum()),
                                               random_state=config.SEED)["path"]
             for c in config.CLASSES]
    return list(pd.concat(picks))[:count]


def mask_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Original on the left; on the right, the image with the outside of the mask darkened and
    the boundary drawn."""
    overlay = image.copy()
    outside = mask == 0
    overlay[outside] = (overlay[outside] * 0.35).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)
    return np.hstack([image, overlay])


def main(argv: list[str] | None = None) -> None:
    """Command line: write the feature table, print a summary, optional example masks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=config.RAW_DIR, help="raw image folder")
    parser.add_argument("--out", type=Path, default=config.FEATURES_CSV, help="output CSV")
    parser.add_argument("--split", type=Path, default=config.SPLIT_CSV, help="split file")
    parser.add_argument("--save-masks", type=int, default=0, metavar="N",
                        help="write N example mask images under results/masks (training only)")
    parser.add_argument("--masks-dir", type=Path, default=config.MASKS_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", help="hide the progress bar")
    parser.add_argument("--brightness", type=float, default=1.0, metavar="K",
                        help="multiply the images by K (illumination test); without --out, "
                             "data/features/features_brightness_K.csv")
    parser.add_argument("--mask-from-original", action="store_true",
                        help="take the mask from the unchanged image (only with --brightness)")
    parser.add_argument("--exposure-norm", action="store_true",
                        help="background-referenced exposure normalization (experiment); "
                             "without --out, data/features/features_expnorm[_brightness_K].csv")
    args = parser.parse_args(argv)
    if args.out == config.FEATURES_CSV:
        if args.brightness != 1:
            args.out = brightness_csv(args.brightness, args.mask_from_original, args.exposure_norm)
        elif args.exposure_norm:
            args.out = config.FEATURES_EXPNORM_CSV

    start = time.perf_counter()
    index = load_split(args.split)
    check_index(index, args.data)
    table, masks = extract_table(index, args.data, progress=not args.quiet,
                                 brightness=args.brightness,
                                 mask_from_original=args.mask_from_original,
                                 exposure_norm=args.exposure_norm or None)  # otherwise config
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    n_features = table.shape[1] - len(config.META_COLUMNS)
    empty = [p for p, m in masks.items() if not m.any()]
    print(pd.crosstab(table["label"], table["split"], margins=True).to_string())
    print(f"{len(table)} images × {n_features} features, empty masks: {len(empty)} "
          f"{empty[:5] if empty else ''}, time {time.perf_counter() - start:.0f} s")
    print(f"Written: {args.out}")

    if args.save_masks > 0:
        examples = mask_examples(index, args.save_masks)
        for path in examples:
            name = f"{Path(path).parent.name}_{Path(path).stem}_mask.png"   # folder + name: unique
            write_image(args.masks_dir / name, mask_overlay(read_image(args.data / path), masks[path]))
        print(f"{len(examples)} example masks (training only): {args.masks_dir}")


if __name__ == "__main__":
    main()
