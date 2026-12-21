"""STAGE 2 — Separating the banana from the background (binary mask).

The input is the preprocessed BGR image (see ``preprocess.py``). The method works in HSV and
uses the same parameters in every experiment, so the masks stay fixed in the colour space
comparison:

1. Colour condition: Otsu on the S channel (floor ``SEG_S_MIN``) **AND** hue inside
   ``BANANA_HUE_RANGE``.
2. Dark pixel condition: ``V < DARK_V_MAX``. The two conditions are combined with **OR**;
   blackened bananas have low saturation, so the colour condition alone misses them.
3. Morphological opening (noise) and closing (gaps).
4. Largest connected component = banana.
5. Hole filling (spots left inside the mask).

No learning method (K-means, GMM, GrabCut etc.) is used.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from src import config


def _kernel(size: int) -> np.ndarray:
    """Elliptical structuring element: fits the banana's rounded outline better than a square."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected component of a binary mask.

    Each frame contains one banana, so the largest component is the banana; crumbs on the
    background, paper edges and small shadow pieces are dropped. Returns an empty mask if
    there is no component.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == biggest, 255, 0).astype(np.uint8)


def large_components(mask: np.ndarray, min_area_ratio: float) -> np.ndarray:
    """Keep every component whose area exceeds ``min_area_ratio`` times the image area.

    Cluster mode: each frame of the dataset contains one banana, but an external image given
    to ``predict.py`` may contain several. The largest component would select only one banana;
    this mode keeps every banana above a given size together (CLAUDE.md §9).
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_ratio * mask.size
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill gaps completely enclosed by the outer boundary of the mask.

    A spot or highlight in the middle of the banana is part of the banana even if it fails the
    colour condition; spot analysis runs inside the mask, so these pixels must not drop out.
    """
    return np.where(binary_fill_holes(mask > 0), 255, 0).astype(np.uint8)


def segment_steps(image: np.ndarray,
                  dark_v_max: int | None = config.DARK_V_MAX,
                  all_components: bool = False) -> dict[str, np.ndarray]:
    """Apply the segmentation steps in order and return the intermediate masks.

    Keys: ``s_otsu``, ``hue``, ``color`` (= s_otsu AND hue), ``dark``, ``combined``,
    ``opened``, ``closed``, ``largest``, ``mask`` (final mask with holes filled).
    All are uint8 arrays of the image size with values {0, 255}.

    ``dark_v_max=None`` turns the dark pixel condition off (S + hue rule only); used for the
    report's comparison of the two rules and for the threshold sweep. ``all_components=True``
    is cluster mode: instead of the largest component, every component larger than
    ``MIN_COMPONENT_AREA_RATIO`` is kept (``predict.py`` only; the dataset and the experiments
    use the default).
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected a BGR uint8 (H, W, 3) image, got: {image.dtype} {image.shape}")
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))

    # Otsu: finds, per image, the threshold that best splits the S histogram into two groups
    # (background / banana). Otsu always assumes two groups, so the threshold cannot go below
    # SEG_S_MIN: otherwise, on a plain background without a banana, the paper itself would
    # count as banana.
    otsu, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, s_otsu = cv2.threshold(sat, max(otsu, config.SEG_S_MIN), 255, cv2.THRESH_BINARY)
    if config.USE_HUE_RANGE:
        hue_ok = cv2.inRange(hue, *config.BANANA_HUE_RANGE)
    else:
        hue_ok = np.full_like(hue, 255)
    steps = {"s_otsu": s_otsu, "hue": hue_ok, "color": cv2.bitwise_and(s_otsu, hue_ok)}

    if dark_v_max is None:
        steps["dark"] = np.zeros_like(val)
    else:
        steps["dark"] = np.where(val < dark_v_max, 255, 0).astype(np.uint8)
    steps["combined"] = cv2.bitwise_or(steps["color"], steps["dark"])

    steps["opened"] = cv2.morphologyEx(steps["combined"], cv2.MORPH_OPEN,
                                       _kernel(config.MORPH_OPEN_KSIZE))
    steps["closed"] = cv2.morphologyEx(steps["opened"], cv2.MORPH_CLOSE,
                                       _kernel(config.MORPH_CLOSE_KSIZE))
    steps["largest"] = (large_components(steps["closed"], config.MIN_COMPONENT_AREA_RATIO)
                        if all_components else largest_component(steps["closed"]))
    steps["mask"] = fill_holes(steps["largest"])
    return steps


def banana_mask(image: np.ndarray, dark_v_max: int | None = config.DARK_V_MAX,
                all_components: bool = False) -> np.ndarray:
    """Banana mask from a preprocessed BGR image (uint8, banana=255, background=0).

    Does not raise if no banana is found; returns an empty mask, which the feature stage
    handles. See ``segment_steps`` for ``all_components``.
    """
    return segment_steps(image, dark_v_max, all_components)["mask"]
