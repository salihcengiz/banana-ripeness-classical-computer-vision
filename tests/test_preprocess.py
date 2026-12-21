"""preprocess.py tests: resizing, noise, white balance, CLAHE and the chain."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import load_dataset_index, read_image
from src.preprocess import (clahe_lightness, gray_world, median_denoise, normalize_exposure,
                            preprocess, preprocess_steps, resize_long_side)


def _image(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


# --- resizing ---

@pytest.mark.parametrize("shape, expected", [
    ((256, 256), (256, 256)),   # dataset size: unchanged
    ((246, 223), (246, 223)),   # a small image like Ripe_157: not enlarged
    ((100, 80), (100, 80)),
    ((384, 512), (192, 256)),   # shrunk, aspect ratio kept
    ((1024, 300), (256, 75)),
])
def test_resize_long_side(shape: tuple[int, int], expected: tuple[int, int]) -> None:
    assert resize_long_side(_image(*shape)).shape[:2] == expected


def test_resize_returns_copy_when_unchanged() -> None:
    image = _image(64, 64)
    before = image.copy()
    resize_long_side(image)[:] = 0
    assert np.array_equal(image, before)


# --- noise ---

def test_median_removes_salt_noise() -> None:
    image = np.full((9, 9, 3), 100, dtype=np.uint8)
    image[4, 4] = 255
    assert (median_denoise(image) == 100).all()


# --- white balance ---

def _scene(paper: tuple[int, int, int], banana: tuple[int, int, int]) -> np.ndarray:
    """A rectangular 'banana' on a coloured paper background (BGR)."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:] = paper
    image[20:44, 10:54] = banana
    return image


def test_gray_world_neutralizes_background_only_from_paper() -> None:
    # Paper + yellow banana under bluish light; the banana must not enter the mean.
    out = gray_world(_scene(paper=(215, 205, 195), banana=(40, 190, 210)))
    paper = out[0, 0].astype(int)
    assert paper.max() - paper.min() <= 1


def test_gray_world_ignores_banana_color() -> None:
    # The background is already neutral: the image must not change whatever the banana colour
    # (the classic gray-world would add blue to the background because of the yellow banana).
    for banana in [(40, 190, 210), (60, 160, 90)]:
        scene = _scene(paper=(210, 210, 210), banana=banana)
        assert np.array_equal(gray_world(scene), scene)


def test_gray_world_skips_without_background() -> None:
    yellow = _scene(paper=(40, 190, 210), banana=(40, 190, 210))   # no background
    assert np.array_equal(gray_world(yellow), yellow)


def test_gray_world_handles_empty_channel() -> None:
    scene = _scene(paper=(0, 0, 0), banana=(40, 190, 210))         # black background
    assert np.array_equal(gray_world(scene), scene)


# --- background-based exposure normalization ---

def _v(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2].astype(int)


def test_exposure_brings_paper_to_target() -> None:
    out = normalize_exposure(_scene(paper=(150, 150, 150), banana=(40, 190, 210)), target_v=196)
    assert abs(_v(out)[0, 0] - 196) <= 1


def test_exposure_undoes_global_scaling() -> None:
    # When light intensity changes by k (and the background is not clipped) the normalized image stays the same.
    scene = _scene(paper=(200, 200, 200), banana=(40, 190, 210))
    reference = normalize_exposure(scene)
    for factor in (0.6, 0.8, 1.2):
        dimmed = np.clip(np.rint(scene * factor), 0, 255).astype(np.uint8)
        assert np.abs(normalize_exposure(dimmed).astype(int) - reference.astype(int)).max() <= 2


def test_exposure_keeps_hue_and_skips_without_background() -> None:
    # The banana colour is dark enough not to clip at 255 when scaled (196 / 150): clipping shifts the hue.
    scene = _scene(paper=(150, 150, 150), banana=(30, 140, 160))
    hue = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[20:44, 10:54, 0].astype(int)
    assert np.abs(hue(normalize_exposure(scene)) - hue(scene)).max() <= 1
    yellow = _scene(paper=(40, 190, 210), banana=(40, 190, 210))   # no background
    assert np.array_equal(normalize_exposure(yellow), yellow)
    black = _scene(paper=(0, 0, 0), banana=(40, 190, 210))         # black background
    assert np.array_equal(normalize_exposure(black), black)


def test_exposure_step_is_off_by_default_and_selectable() -> None:
    image = _scene(paper=(150, 150, 150), banana=(40, 190, 210))
    assert config.USE_EXPOSURE_NORM is False
    assert "exposure" not in preprocess_steps(image)
    steps = preprocess_steps(image, exposure_norm=True)
    assert list(steps)[list(steps).index("gray_world") + 1] == "exposure"   # after the white balance
    assert np.array_equal(preprocess(image, exposure_norm=True), list(steps.values())[-1])
    assert abs(_v(preprocess(image, exposure_norm=True))[0, 0] - config.EXPOSURE_TARGET_V) <= 1


# --- CLAHE ---

def test_clahe_increases_contrast_and_keeps_gray() -> None:
    ramp = np.tile(np.linspace(100, 140, 64, dtype=np.uint8), (64, 1))
    gray = np.dstack([ramp] * 3)
    out = clahe_lightness(gray)
    assert out.shape == gray.shape and out.dtype == np.uint8
    assert out.std() > gray.std()
    assert np.abs(out.astype(int) - out[..., [0]].astype(int)).max() <= 1  # no colour added


def test_clahe_keeps_color() -> None:
    yellow = np.zeros((32, 32, 3), dtype=np.uint8)
    yellow[:] = (40, 200, 220)
    hue = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 0].astype(int)
    assert np.abs(hue(clahe_lightness(yellow)) - hue(yellow)).max() <= 1


# --- chain ---

def test_steps_order_and_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "USE_GRAY_WORLD", True)
    monkeypatch.setattr(config, "USE_CLAHE", True)
    image = _image(300, 200)
    steps = preprocess_steps(image)
    assert list(steps) == ["original", "resized", "median", "gray_world", "clahe"]
    assert np.array_equal(preprocess(image), steps["clahe"])
    assert steps["clahe"].shape == (256, 171, 3) and steps["clahe"].dtype == np.uint8


def test_disabled_steps_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "USE_GRAY_WORLD", False)
    monkeypatch.setattr(config, "USE_CLAHE", False)
    steps = preprocess_steps(_image(32, 32))
    assert list(steps) == ["original", "resized", "median"]


def test_input_not_modified() -> None:
    image = _image(64, 64)
    before = image.copy()
    preprocess(image)
    assert np.array_equal(image, before)


@pytest.mark.parametrize("bad", [
    np.zeros((8, 8), dtype=np.uint8),          # grayscale
    np.zeros((8, 8, 4), dtype=np.uint8),       # with an alpha channel
    np.zeros((8, 8, 3), dtype=np.float32),     # wrong dtype
])
def test_invalid_input_raises(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        preprocess(bad)


# --- real dataset ---

@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not any((config.RAW_DIR / "Green").glob("*.jpg")):
        pytest.skip("Dataset is not under data/raw")
    return load_dataset_index()


def test_whole_dataset_preprocesses(dataset: pd.DataFrame) -> None:
    for path in dataset["path"]:
        image = read_image(config.RAW_DIR / path)
        out = preprocess(image)
        assert out.shape == image.shape and out.dtype == np.uint8, path
