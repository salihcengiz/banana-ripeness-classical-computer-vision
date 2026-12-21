"""STAGE 3 — Extracting the feature vector from the pixels inside the mask.

Input: a preprocessed BGR uint8 image and a binary mask of the same size (non-zero = banana).
Every feature is computed only from inside the mask; the background changes by class
(CLAUDE.md §1.1), so it never enters the vector.

Groups and column prefixes:
- ``color_features(img, mask, space)`` → ``rgb_*`` / ``hsv_*`` / ``lab_*``: for each channel the
  mean (circular for H), std, median and a normalized ``HIST_BINS``-bin histogram (ranges from
  the training set, ``config.HIST_RANGES``).
  The same template in all three spaces: 3 × (3 + 16) = 57 dimensions.
- ``spot_features`` → ``spot_*``: brown spot ratio, count and mean size.
- ``color_ratio_features`` → ``ratio_*``: green and yellow pixel ratio.
- ``glcm_features`` → ``glcm_*``, ``lbp_features`` → ``lbp_*``: texture.
- ``shape_features`` → ``shape_*``: solidity, eccentricity, extent.

Threshold ranges are half-open: ``low <= x < high`` (a pixel is not counted twice in adjacent
ranges). The vector length is the same for every image; with an empty mask every value is 0
and no NaN is produced.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops

from src import config
from src.color_spaces import CIRCULAR_CHANNELS, SPACES, convert, histogram_values


def _check_inputs(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Validate the inputs and convert the mask to a bool array."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected a BGR uint8 (H, W, 3) image, got: {image.dtype} {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape}, image shape {image.shape[:2]}")
    return mask.astype(bool)


def _in_range(values: np.ndarray, value_range: tuple[int, int]) -> np.ndarray:
    """True for elements with ``low <= value < high``."""
    return (values >= value_range[0]) & (values < value_range[1])


# ---------------------------------------------------------------------------
# A) Colour space dependent features
# ---------------------------------------------------------------------------

def _circular_mean_std(values: np.ndarray, period: int) -> tuple[float, float]:
    """Mean and standard deviation of a circular channel (in the channel's own unit).

    The values are turned into angles on the unit circle. The mean is the angle of the mean of
    the unit vectors: ``atan2(mean(sin), mean(cos))``. The mean of H = 2 and H = 178 is then 0,
    not 90. The std is the circular standard deviation computed from the length (R) of the mean
    vector: ``sqrt(-2 ln R)``; it is 0 when R = 1 (all equal).
    """
    angles = values.astype(np.float64) * (2 * np.pi / period)
    sin, cos = np.sin(angles).mean(), np.cos(angles).mean()
    mean = np.arctan2(sin, cos) % (2 * np.pi)
    length = min(np.hypot(sin, cos), 1.0)
    std = np.sqrt(-2 * np.log(length)) if length > 0 else np.pi
    scale = period / (2 * np.pi)
    return float(mean * scale) % period, float(std * scale)


def color_features(image: np.ndarray, mask: np.ndarray, space: str) -> dict[str, float]:
    """Channel statistics and histograms in the chosen colour space (57 dimensions).

    For each channel the mean, std, median and a ``HIST_BINS``-bin histogram; the histogram is
    divided by the number of mask pixels (sums to 1), so it does not depend on the banana's
    area in the image. The histogram range is not the channel's theoretical range (0–255) but
    the range banana pixels take in the training set (``config.HIST_RANGES``): with the
    theoretical range most Lab a*/b* bins stayed empty in every image and the spaces were
    measured at different resolutions. Out-of-range values are clipped into the end bins, so
    the sum is always 1 (e.g. images with changed brightness, or external images). In H,
    red-end hues are first moved below 0 (``color_spaces.histogram_values``).

    In the H channel of HSV the mean and std are circular (see ``_circular_mean_std``). The
    median stays linear: banana hues (about 5–90) are far from the 0/179 boundary; only very
    dark pixels, whose hue is meaningless, can cross it. For these dark pixels (black banana)
    the V and spot features are decisive.
    """
    mask = _check_inputs(image, mask)
    spec = SPACES[space]
    pixels = convert(image, space)[mask]
    features: dict[str, float] = {}
    for i, channel in enumerate(spec.channels):
        name = f"{space}_{channel}"
        values = pixels[:, i]
        if values.size == 0:
            stats = (0.0, 0.0, 0.0)
            hist = np.zeros(config.HIST_BINS)
        else:
            period = CIRCULAR_CHANNELS.get((space, i))
            if period is None:
                mean, std = float(values.mean()), float(values.std())
            else:
                mean, std = _circular_mean_std(values, period)
            stats = (mean, std, float(np.median(values)))
            lo, hi = config.HIST_RANGES[space][i]
            clipped = np.clip(histogram_values(values, space, i), lo, hi - 1)
            hist = np.histogram(clipped, bins=config.HIST_BINS, range=(lo, hi))[0] / values.size
        features.update({f"{name}_mean": stats[0], f"{name}_std": stats[1],
                         f"{name}_median": stats[2]})
        features.update({f"{name}_hist{b:02d}": float(v) for b, v in enumerate(hist)})
    return features


# ---------------------------------------------------------------------------
# B) Colour space independent features
# ---------------------------------------------------------------------------

def spot_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Brown/black spot pixels on the banana (bool).

    Two kinds of spot:
    - brown: H inside ``SPOT_HUE_RANGE``, V < ``SPOT_V_MAX`` and S < ``SPOT_S_MAX``;
    - dark: V < ``SPOT_DARK_V_MAX``, but not dark saturated green (a pixel with
      H >= ``SPOT_DARK_GREEN_H_MIN`` and S >= ``SPOT_DARK_GREEN_S_MIN`` is not a spot).

    The upper limit of the brown range (25) largely excludes the hue of healthy yellow peel
    (22–28); yellow peel that drops below V < 120 in dim light is therefore not counted as spot.

    The saturation conditions separate shadow. A shadow reduces the light but does not change
    the colour of the peel; in HSV, H and S are (approximately) invariant to scaling the light
    intensity, only V drops. Yellow peel in shadow therefore stays saturated, whereas a brown
    spot is pale. Green peel in shadow is dark but saturated; blackened regions have low
    saturation. Connected components smaller than ``SPOT_MIN_AREA`` are treated as noise and
    dropped. Also used as the spot map in the report figures.
    """
    mask = _check_inputs(image, mask)
    hsv = convert(image, "hsv")
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    brown = _in_range(hue, config.SPOT_HUE_RANGE) & (value < config.SPOT_V_MAX) \
        & (sat < config.SPOT_S_MAX)
    dark_green = (hue >= config.SPOT_DARK_GREEN_H_MIN) & (sat >= config.SPOT_DARK_GREEN_S_MIN)
    dark = (value < config.SPOT_DARK_V_MAX) & ~dark_green
    spots = (brown | dark) & mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(spots.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= config.SPOT_MIN_AREA
    return keep[labels]


def spot_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Brown spot analysis: area ratio, number of spots, mean spot size.

    - ``spot_ratio``: spot pixels / banana pixels (the main indicator of the ripe–overripe
      boundary).
    - ``spot_count``: number of 8-connected separate spots (a few large spots and many small
      specks correspond to different ripeness stages).
    - ``spot_mean_size``: mean spot area / banana area. Divided by the banana area because the
      camera distance changes by class and the raw pixel area would learn it (CLAUDE.md §1.1).
    """
    area = int(_check_inputs(image, mask).sum())
    spots = spot_mask(image, mask)
    count = cv2.connectedComponents(spots.astype(np.uint8), connectivity=8)[0] - 1
    spot_area = int(spots.sum())
    return {
        "spot_ratio": spot_area / area if area else 0.0,
        "spot_count": float(count),
        "spot_mean_size": spot_area / count / area if count else 0.0,
    }


def color_ratio_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Ratio of green and yellow pixels to the banana area.

    Green = H inside ``GREEN_HUE_RANGE``, yellow = H inside ``YELLOW_HUE_RANGE``. Both require
    S >= ``COLOR_RATIO_S_MIN`` and V >= ``COLOR_RATIO_V_MIN``: the hue of low-saturation or very
    dark pixels is unreliable (pixels of a blackened banana can fall randomly into the green
    range). The denominator is all banana pixels. An interpretable indicator of the unripe →
    semi-ripe → ripe transition.
    """
    mask = _check_inputs(image, mask)
    pixels = convert(image, "hsv")[mask]
    if len(pixels) == 0:
        return {"ratio_green": 0.0, "ratio_yellow": 0.0}
    hue = pixels[:, 0]
    reliable = (pixels[:, 1] >= config.COLOR_RATIO_S_MIN) & (pixels[:, 2] >= config.COLOR_RATIO_V_MIN)
    return {
        "ratio_green": float((_in_range(hue, config.GREEN_HUE_RANGE) & reliable).mean()),
        "ratio_yellow": float((_in_range(hue, config.YELLOW_HUE_RANGE) & reliable).mean()),
    }


def glcm_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """GLCM (Haralick) texture features, only from pixel pairs inside the banana.

    The grey image is quantized to ``GLCM_LEVELS`` levels (1..L); pixels outside the mask get a
    separate level 0. After the GLCM is computed, the row and column of level 0 are dropped, so
    pairs on the banana–background boundary do not mix into the texture. The properties are the
    mean over four angles for each distance (orientation independence); name example:
    ``glcm_contrast_d1``.
    """
    mask = _check_inputs(image, mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    levels = config.GLCM_LEVELS
    quantized = np.where(mask, gray.astype(np.int32) * levels // 256 + 1, 0).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=config.GLCM_DISTANCES,
                        angles=np.deg2rad(config.GLCM_ANGLES_DEG), levels=levels + 1)
    glcm = glcm[1:, 1:].astype(np.float64)
    totals = glcm.sum(axis=(0, 1))
    features: dict[str, float] = {}
    for d_index, distance in enumerate(config.GLCM_DISTANCES):
        valid = totals[d_index] > 0             # the banana has no pairs at this distance
        for prop in config.GLCM_PROPS:
            name = f"glcm_{prop}_d{distance}"
            if not valid.any():
                features[name] = 0.0
                continue
            sub = glcm[:, :, [d_index], :][..., valid]
            values = graycoprops(sub / sub.sum(axis=(0, 1)), prop)
            features[name] = float(np.nan_to_num(values).mean())
    return features


def lbp_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Uniform LBP histogram (P = ``LBP_P``, R = ``LBP_R`` → P + 2 bins).

    Each pixel is compared with its P neighbours on a circle of radius R and turned into a
    binary pattern (Ojala et al., 2002); the "uniform" method keeps patterns with at most two
    0/1 transitions in separate bins and collects the rest in a single bin. The histogram is
    taken from the mask eroded by R: border pixels see the background as a neighbour and encode
    the banana's edge rather than its texture.
    """
    mask = _check_inputs(image, mask)
    n_bins = config.LBP_P + 2
    size = 2 * config.LBP_R + 1
    inner = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    if not inner.any():
        hist = np.zeros(n_bins)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        codes = local_binary_pattern(gray, config.LBP_P, config.LBP_R, config.LBP_METHOD)
        hist = np.bincount(codes[inner].astype(int), minlength=n_bins)[:n_bins] / inner.sum()
    return {f"lbp_{b:02d}": float(v) for b, v in enumerate(hist)}


def shape_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Scale-invariant shape features.

    - ``shape_solidity``: area / convex hull area (curvature and dents lower it).
    - ``shape_eccentricity``: eccentricity of the ellipse with the same second moments (0 =
      circle, close to 1 = elongated).
    - ``shape_extent``: area / bounding box area. Bananas are photographed horizontally, so an
      axis-aligned box is enough (history [14]).
    Raw area and perimeter are not used: the camera distance changes by class (history [8]).
    """
    mask = _check_inputs(image, mask)
    names = ("shape_solidity", "shape_eccentricity", "shape_extent")
    if not mask.any():
        return dict.fromkeys(names, 0.0)
    region = regionprops(mask.astype(np.uint8))[0]
    return dict(zip(names, map(float, (region.solidity, region.eccentricity, region.extent))))


# ---------------------------------------------------------------------------
# Whole vector
# ---------------------------------------------------------------------------

def extract_all(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """All features of an image: the three colour spaces and the fixed features.

    The column order is the same for every image; ``features.csv`` is built from these
    dictionaries.
    """
    features: dict[str, float] = {}
    for space in config.COLOR_SPACES:
        features.update(color_features(image, mask, space))
    for group in (spot_features, color_ratio_features, glcm_features, lbp_features,
                  shape_features):
        features.update(group(image, mask))
    return features
