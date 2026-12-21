"""segment.py tests: mask format, spot/shadow/black banana behaviour and the real data."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import load_dataset_index, read_image
from src.preprocess import preprocess
from src.segment import (banana_mask, fill_holes, large_components, largest_component,
                         segment_steps)

PAPER = (215, 215, 210)          # light background (BGR)
YELLOW = (40, 200, 220)          # yellow banana
BRUISE = (90, 95, 100)           # pale, low-saturation spot: fails the colour condition
SHADOW = (150, 150, 150)         # gray shadow (S≈0, V=150)
BLACK = (25, 25, 30)             # blackened banana (V=30, hue close to red)


def _scene() -> np.ndarray:
    """A yellow ellipse with a spot inside on the background, and a shadow next to it."""
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (70, 64), (45, 22), 0, 0, 360, SHADOW, -1)     # shadow (shifted)
    cv2.ellipse(image, (60, 60), (45, 22), 0, 0, 360, YELLOW, -1)     # banana
    image[52:68, 50:66] = BRUISE                                       # 16×16 spot
    return image


def _black_banana() -> np.ndarray:
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (64, 64), (45, 20), 30, 0, 360, BLACK, -1)
    return image


def _banana_pixels() -> np.ndarray:
    """The true area of the banana in _scene (spot included)."""
    truth = np.zeros((128, 128), dtype=np.uint8)
    cv2.ellipse(truth, (60, 60), (45, 22), 0, 0, 360, 255, -1)
    return truth > 0


# --- mask format ---

def test_mask_format() -> None:
    image = _scene()
    mask = banana_mask(image)
    assert mask.shape == image.shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}


def test_mask_is_single_component() -> None:
    count, _ = cv2.connectedComponents(banana_mask(_scene()))
    assert count == 2          # background + banana


def test_steps_keys_and_final_mask() -> None:
    steps = segment_steps(_scene())
    assert list(steps) == ["s_otsu", "hue", "color", "dark", "combined",
                           "opened", "closed", "largest", "mask"]
    assert np.array_equal(steps["mask"], banana_mask(_scene()))


# --- banana, spot, shadow ---

def test_mask_matches_banana() -> None:
    mask = banana_mask(_scene()) > 0
    truth = _banana_pixels()
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.95


def test_bruise_is_inside_mask() -> None:
    steps = segment_steps(_scene())
    assert not steps["color"][52:68, 50:66].any()      # the spot fails the colour condition
    assert steps["mask"][52:68, 50:66].all()           # but hole filling puts it in the mask


def test_shadow_and_background_excluded() -> None:
    mask = banana_mask(_scene())
    assert not mask[64, 113]            # a point with only shadow
    assert not mask[:5].any() and not mask[-5:].any()


# --- black banana ---

def test_black_banana_needs_dark_condition() -> None:
    image = _black_banana()
    truth = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.ellipse(truth, (64, 64), (45, 20), 30, 0, 360, 255, -1)
    with_dark = banana_mask(image) > 0
    without_dark = banana_mask(image, dark_v_max=None) > 0
    assert (with_dark & (truth > 0)).sum() / (truth > 0).sum() > 0.95
    assert (without_dark & (truth > 0)).sum() / (truth > 0).sum() < 0.05


# --- edge cases ---

def test_empty_background_returns_empty_mask() -> None:
    paper = np.full((64, 64, 3), PAPER, dtype=np.uint8)
    mask = banana_mask(paper)
    assert mask.shape == (64, 64) and not mask.any()


def test_largest_component_keeps_biggest() -> None:
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[5:10, 5:10] = 255
    mask[20:40, 20:40] = 255
    out = largest_component(mask)
    assert not out[5:10, 5:10].any() and out[20:40, 20:40].all()


def test_cluster_mode_keeps_all_large_bananas() -> None:
    # Two bananas + a crumb: the default keeps only the largest, cluster mode keeps both bananas.
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (35, 40), (25, 12), 0, 0, 360, YELLOW, -1)
    cv2.ellipse(image, (90, 90), (30, 14), 0, 0, 360, YELLOW, -1)
    image[110:112, 10:12] = YELLOW                                     # crumb (4 px)
    count = lambda m: cv2.connectedComponents((m > 0).astype(np.uint8))[0] - 1
    assert count(banana_mask(image)) == 1
    assert count(banana_mask(image, all_components=True)) == 2
    tiny = np.zeros((100, 100), np.uint8)
    tiny[:3, :3] = 255                                                 # 0.09% < 1%
    tiny[50:70, 50:70] = 255
    assert (large_components(tiny, 0.01) > 0).sum() == 400


def test_fill_holes() -> None:
    ring = np.zeros((30, 30), dtype=np.uint8)
    ring[5:25, 5:25] = 255
    ring[10:20, 10:20] = 0
    assert fill_holes(ring)[10:20, 10:20].all()


def test_invalid_input_raises() -> None:
    with pytest.raises(ValueError):
        banana_mask(np.zeros((8, 8), dtype=np.uint8))


# --- real dataset ---

@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not any((config.RAW_DIR / "Green").glob("*.jpg")):
        pytest.skip("Dataset is not under data/raw")
    return load_dataset_index()


def test_whole_dataset_masks_are_plausible(dataset: pd.DataFrame) -> None:
    for path in dataset["path"]:
        image = preprocess(read_image(config.RAW_DIR / path))
        mask = banana_mask(image)
        ratio = (mask > 0).mean()
        assert mask.shape == image.shape[:2], path
        assert 0.01 < ratio < 0.6, f"{path}: mask area {ratio * 100:.1f}%"
