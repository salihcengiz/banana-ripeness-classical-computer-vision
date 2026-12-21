"""BGR → RGB / HSV / Lab conversions and channel definitions.

Channel names and OpenCV 8-bit value ranges for each space are defined here. Values are on
OpenCV's uint8 scale:
- RGB: every channel 0–255.
- HSV: H 0–179 (degrees / 2), S and V 0–255.
- Lab: L 0–255 (L* × 255/100), a* and b* centred on 128 (a* + 128, b* + 128).

Histograms do not use these theoretical ranges but the ranges that banana pixels take in the
training set (``config.HIST_RANGES``); those ranges are computed with ``hist_range``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src import config


@dataclass(frozen=True)
class ColorSpace:
    """Conversion code, channel names and per-channel [low, high) value range of a colour space."""

    code: int
    channels: tuple[str, str, str]
    ranges: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


SPACES: dict[str, ColorSpace] = {
    "rgb": ColorSpace(cv2.COLOR_BGR2RGB, ("r", "g", "b"), ((0, 256), (0, 256), (0, 256))),
    "hsv": ColorSpace(cv2.COLOR_BGR2HSV, ("h", "s", "v"), ((0, 180), (0, 256), (0, 256))),
    "lab": ColorSpace(cv2.COLOR_BGR2LAB, ("l", "a", "b"), ((0, 256), (0, 256), (0, 256))),
}

# Circular channels: (space, channel index) → period. In H, 0 and 179 are neighbours.
CIRCULAR_CHANNELS: dict[tuple[str, int], int] = {("hsv", 0): 180}


def convert(image: np.ndarray, space: str) -> np.ndarray:
    """Convert a BGR uint8 image to ``space`` (``rgb``, ``hsv`` or ``lab``)."""
    if space not in SPACES:
        raise ValueError(f"Unknown colour space: {space} (options: {', '.join(SPACES)})")
    return cv2.cvtColor(image, SPACES[space].code)


def histogram_values(values: np.ndarray, space: str, channel: int) -> np.ndarray:
    """Values that enter the histogram: on a circular channel, ``HUE_WRAP`` and above move back
    by one period.

    A red-end hue such as H = 178 then falls below 0 (towards its physical neighbours, red and
    brown) instead of into the top bin on the green side.
    """
    values = values.astype(np.int32)
    period = CIRCULAR_CHANNELS.get((space, channel))
    if period is None:
        return values
    return np.where(values >= config.HUE_WRAP, values - period, values)


def value_bounds(space: str, channel: int) -> tuple[int, int]:
    """[low, high) range a channel can take after ``histogram_values``."""
    period = CIRCULAR_CHANNELS.get((space, channel))
    if period is None:
        return SPACES[space].ranges[channel]
    return config.HUE_WRAP - period, config.HUE_WRAP


def hist_range(values: np.ndarray, bounds: tuple[int, int],
               bins: int = config.HIST_BINS,
               percentiles: tuple[float, float] = config.HIST_RANGE_PERCENTILES) -> tuple[int, int]:
    """Histogram range [low, high) for an integer-valued channel.

    The range covers the ``percentiles`` of the values; its width is enlarged (equally on both
    sides) to a multiple of ``bins`` so that every bin covers the same number of integer values.
    Otherwise some bins would collect 2 values and others 3, giving the histogram an artificial
    comb pattern. The result is shifted to stay inside ``bounds``.
    """
    lo = math.floor(np.percentile(values, percentiles[0]))
    hi = math.ceil(np.percentile(values, percentiles[1])) + 1
    width = math.ceil((hi - lo) / bins) * bins
    lo -= (width - (hi - lo)) // 2
    lo = min(max(lo, bounds[0]), bounds[1] - width)
    return lo, lo + width
