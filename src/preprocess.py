"""STAGE 1 — Preprocessing.

Steps (parameters in ``config.py``):
1. Downscale so that the long side is ``RESIZE_LONG_SIDE`` (aspect ratio kept, no upscaling).
2. Median blur — reduces salt-and-pepper noise while keeping edges.
3. Background-referenced gray-world white balance — reduces the colour cast of the light source.
4. (Experiment, off by default) Background-referenced exposure normalization — brings the
   background brightness to a fixed value, reducing differences in light intensity
   (``USE_EXPOSURE_NORM``).
5. CLAHE on the Lab L channel — balances contrast without changing colour. Off by default
   (``USE_CLAHE = False``): it darkened shadows and pulled them into the mask.

Every step is a separate pure function: it takes a BGR uint8 image, returns a new one and does
not modify its input. ``preprocess_steps`` returns the intermediate results in order for the
report figures.
"""

from __future__ import annotations

import cv2
import numpy as np

from src import config


def _check_bgr(image: np.ndarray) -> None:
    """Check that the input is a (height, width, 3) uint8 BGR image."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected a BGR uint8 (H, W, 3) image, got: {image.dtype} {image.shape}")


def resize_long_side(image: np.ndarray, long_side: int = config.RESIZE_LONG_SIDE) -> np.ndarray:
    """Downscale so that the long side is ``long_side`` pixels; the aspect ratio is kept.

    Only downscales: upscaling adds no information, only interpolation. The dataset is already
    256×256, so this step is mainly for large external images given to ``predict.py``.
    ``INTER_AREA`` is used for downscaling: it averages pixels and therefore does not alias.
    """
    h, w = image.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return image.copy()
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def median_denoise(image: np.ndarray, ksize: int = config.MEDIAN_KSIZE) -> np.ndarray:
    """Reduce noise with a median blur.

    Unlike a Gaussian, the median does not soften edges and removes isolated outlier pixels
    (salt-and-pepper, JPEG artefacts) completely. The kernel is kept at 3: at 256 px a larger
    kernel would also erase small brown spots.
    """
    return cv2.medianBlur(image, ksize)


def gray_world(image: np.ndarray,
               s_max: int = config.WB_BG_S_MAX,
               min_ratio: float = config.WB_BG_MIN_RATIO) -> np.ndarray:
    """Background-referenced gray-world white balance.

    Assumption: the background (white paper) is grey. The gains are computed only from
    low-saturation pixels (``S < s_max``); each channel is scaled to the common mean of these
    pixels (gain = overall mean / channel mean) and the gain is applied to the whole image.
    This removes the colour cast of the light and makes bananas comparable against the same
    reference.

    Why not the whole image: classical gray-world uses the mean of all pixels; here the yellow
    or green banana pixels pull the mean and the method adds blue to the image to "correct" it.
    The effect depends on the banana's colour and area and therefore varies by class (in the
    dataset the background cast went from 5 to 11–15; with the background reference, 0.3).

    If the fraction of background pixels is below ``min_ratio`` (e.g. an external image where
    the banana fills the frame) or a channel mean is 0, the image is returned unchanged.
    """
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    background = saturation < s_max
    if background.mean() < min_ratio:
        return image.copy()
    means = image[background].mean(axis=0)
    if means.min() <= 0:
        return image.copy()
    gains = means.mean() / means
    balanced = image.astype(np.float32) * gains.astype(np.float32)
    return np.clip(np.rint(balanced), 0, 255).astype(np.uint8)


def normalize_exposure(image: np.ndarray,
                       target_v: int = config.EXPOSURE_TARGET_V,
                       s_max: int = config.WB_BG_S_MAX,
                       min_ratio: float = config.WB_BG_MIN_RATIO) -> np.ndarray:
    """Background-referenced exposure normalization: scale so that the background median V is
    ``target_v``.

    The brightness counterpart of the white balance. Gray-world gains are ratios of channel
    means, so they correct the colour of the light but not its intensity. Here the same
    reference (low-saturation background pixels, ``S < s_max``) is used for brightness: all
    three channels are multiplied by the same factor, so hue and saturation do not change. If
    the light intensity changes by k, the background V also changes by k and the factor undoes
    it (as long as the background is not clipped at 255). Median instead of mean: shadows on
    the background and a few low-saturation banana pixels outside the mask affect the reference
    little.

    If the fraction of background pixels is below ``min_ratio`` or the background median V is 0,
    the image is returned unchanged.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    background = hsv[..., 1] < s_max
    if background.mean() < min_ratio:
        return image.copy()
    reference = float(np.median(hsv[..., 2][background]))
    if reference <= 0:
        return image.copy()
    scaled = image.astype(np.float32) * np.float32(target_v / reference)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def clahe_lightness(image: np.ndarray,
                    clip_limit: float = config.CLAHE_CLIP_LIMIT,
                    tile_grid: tuple[int, int] = config.CLAHE_TILE_GRID) -> np.ndarray:
    """Apply CLAHE to the L (lightness) channel of Lab only.

    CLAHE equalizes contrast separately in tiles of the image; ``clip_limit`` clips histogram
    peaks so that noise is not over-amplified (Zuiderveld, 1994). Only L changes, so colour
    (a*, b*) is preserved; applying it to the RGB channels separately would shift the hue.
    """
    lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab = cv2.merge((clahe.apply(lightness), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_steps(image: np.ndarray,
                     exposure_norm: bool | None = None) -> dict[str, np.ndarray]:
    """Apply the preprocessing steps in order and return the output of each step.

    Keys in order: ``original``, ``resized``, ``median``, ``gray_world``, ``exposure``,
    ``clahe``. If ``config.USE_GRAY_WORLD`` / ``config.USE_CLAHE`` is off, that step is skipped
    and its key is absent. ``exposure`` (background-referenced exposure normalization) is
    selected with ``exposure_norm``; ``None`` means ``config.USE_EXPOSURE_NORM`` (off by
    default). The last value is the preprocessed image.
    """
    _check_bgr(image)
    if exposure_norm is None:
        exposure_norm = config.USE_EXPOSURE_NORM
    steps = {"original": image.copy()}
    steps["resized"] = resize_long_side(image)
    steps["median"] = median_denoise(steps["resized"])
    current = steps["median"]
    if config.USE_GRAY_WORLD:
        current = steps["gray_world"] = gray_world(current)
    if exposure_norm:
        current = steps["exposure"] = normalize_exposure(current)
    if config.USE_CLAHE:
        current = steps["clahe"] = clahe_lightness(current)
    return steps


def preprocess(image: np.ndarray, exposure_norm: bool | None = None) -> np.ndarray:
    """Apply the whole preprocessing chain to an image (see ``preprocess_steps``)."""
    return list(preprocess_steps(image, exposure_norm).values())[-1]
