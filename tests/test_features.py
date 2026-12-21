"""features.py tests: fixed vector length, no NaN, independence from pixels outside the mask
and the values of single features on known scenes."""

import cv2
import numpy as np
import pytest

from src import config
from src.color_spaces import hist_range, value_bounds
from src.features import (_circular_mean_std, color_features, color_ratio_features,
                          extract_all, glcm_features, lbp_features, shape_features,
                          spot_features, spot_mask)

SIZE = 128


def _hsv_color(h: int, s: int, v: int) -> tuple[int, int, int]:
    """Converts a single HSV colour (OpenCV scale) to BGR."""
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def _banana(color: tuple[int, int, int] = _hsv_color(25, 200, 200)) -> tuple[np.ndarray, np.ndarray]:
    """A flat-coloured horizontal ellipse on a gray background, and its mask."""
    image = np.full((SIZE, SIZE, 3), 220, dtype=np.uint8)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.ellipse(mask, (SIZE // 2, SIZE // 2), (50, 18), 0, 0, 360, 1, -1)
    image[mask > 0] = color
    return image, mask


def _noisy_banana(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    image, mask = _banana()
    noise = np.random.default_rng(seed).integers(-30, 31, image.shape)
    return np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8), mask


# --- whole vector ---

def test_vector_has_fixed_length_and_no_nan() -> None:
    empty = np.zeros((SIZE, SIZE), dtype=np.uint8)
    single = empty.copy()
    single[5, 5] = 1
    vectors = [extract_all(*_noisy_banana()), extract_all(*_banana()),
               extract_all(_banana()[0], empty), extract_all(_banana()[0], single)]
    assert len({tuple(v) for v in vectors}) == 1               # same columns, same order
    for vector in vectors:
        assert np.isfinite(list(vector.values())).all()


def test_empty_mask_gives_zeros() -> None:
    vector = extract_all(_banana()[0], np.zeros((SIZE, SIZE), dtype=np.uint8))
    assert not any(vector.values())


def test_column_prefixes_match_config() -> None:
    prefixes = tuple(p for group in config.FEATURE_PREFIXES.values() for p in group)
    assert all(name.startswith(prefixes) for name in extract_all(*_banana()))


def test_background_does_not_change_features() -> None:
    image, mask = _noisy_banana()
    other = image.copy()
    other[mask == 0] = (30, 200, 90)                            # change the background completely
    assert extract_all(image, mask) == extract_all(other, mask)


def test_mask_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        extract_all(_banana()[0], np.ones((SIZE, SIZE + 1), dtype=np.uint8))


# --- colour features ---

@pytest.mark.parametrize("space", config.COLOR_SPACES)
def test_color_template_is_same_for_every_space(space: str) -> None:
    features = color_features(*_noisy_banana(), space)
    assert len(features) == 3 * (3 + config.HIST_BINS) == 57
    assert all(name.startswith(f"{space}_") for name in features)
    for channel in {name.split("_")[1] for name in features}:
        hist = [v for k, v in features.items() if k.startswith(f"{space}_{channel}_hist")]
        assert sum(hist) == pytest.approx(1.0)


def test_hue_mean_is_circular() -> None:
    mean, std = _circular_mean_std(np.array([2, 178]), period=180)
    assert min(mean, 180 - mean) == pytest.approx(0, abs=1e-9)  # the linear mean would be 90
    assert std == pytest.approx(2, rel=0.01)
    assert _circular_mean_std(np.array([40, 40, 40]), period=180) == pytest.approx((40, 0), abs=1e-5)


def test_hue_mean_of_flat_banana() -> None:
    features = color_features(*_banana(_hsv_color(30, 220, 200)), "hsv")
    assert features["hsv_h_mean"] == pytest.approx(30, abs=1)
    assert features["hsv_h_std"] == pytest.approx(0, abs=1e-6)


def test_hist_ranges_are_bin_aligned_and_valid() -> None:
    for space in config.COLOR_SPACES:
        assert len(config.HIST_RANGES[space]) == 3
        for i, (lo, hi) in enumerate(config.HIST_RANGES[space]):
            bounds = value_bounds(space, i)
            assert (hi - lo) % config.HIST_BINS == 0 and hi > lo
            assert bounds[0] <= lo and hi <= bounds[1]


def test_hue_at_red_end_goes_to_lowest_bin() -> None:
    # H = 178 is red and neighbours 0: it must fall into the lowest bin, not the top bin on the green side.
    features = color_features(*_banana(_hsv_color(178, 200, 150)), "hsv")
    assert features["hsv_h_hist00"] == pytest.approx(1.0)


def test_values_outside_range_are_clipped_into_edge_bins() -> None:
    image, mask = _banana((250, 30, 5))                         # BGR: B = 250 > B range
    features = color_features(image, mask, "rgb")
    assert features["rgb_b_hist15"] == pytest.approx(1.0)       # top edge bin
    assert features["rgb_r_hist00"] == pytest.approx(1.0)       # R = 5 in the first bin


def test_hist_range_covers_percentiles_with_aligned_width() -> None:
    values = np.random.default_rng(0).integers(100, 141, 10_000)
    lo, hi = hist_range(values, (0, 256))
    assert (hi - lo) % config.HIST_BINS == 0
    assert lo <= 100 and hi >= 141
    assert hist_range(values + 110, (0, 256))[1] <= 256       # does not exceed the bound, shifted


# --- spots and colour ratios ---

def test_spot_features_count_and_ratio() -> None:
    image, mask = _banana(_hsv_color(25, 200, 220))            # yellow banana without spots
    assert spot_features(image, mask)["spot_ratio"] == 0
    for x in (40, 64, 88):                                      # three black spots, 5×5
        image[62:67, x - 2:x + 3] = 20
    image[50, 64] = 20                                          # single pixel: noise
    features = spot_features(image, mask)
    area = mask.sum()
    assert features["spot_count"] == 3
    assert features["spot_ratio"] == pytest.approx(75 / area)
    assert features["spot_mean_size"] == pytest.approx(25 / area)


def test_shadow_is_not_a_spot() -> None:
    # A shadow only lowers V: a dark yellow / dark green half with the same hue and saturation.
    for h, s, v_lit, v_shadow in ((25, 235, 200, 100), (36, 240, 100, 45)):
        image, mask = _banana(_hsv_color(h, s, v_lit))
        image[SIZE // 2:][mask[SIZE // 2:] > 0] = _hsv_color(h, s, v_shadow)
        assert not spot_mask(image, mask).any()


def test_brown_and_black_spots_are_found() -> None:
    image, mask = _banana(_hsv_color(25, 235, 200))
    image[60:68, 30:40] = _hsv_color(17, 150, 100)              # pale brown spot
    image[60:68, 80:90] = _hsv_color(40, 60, 30)                # blackened area (hue meaningless)
    spots = spot_mask(image, mask)
    assert spots[60:68, 30:40].all() and spots[60:68, 80:90].all()
    assert spots.sum() == 160


def test_dim_yellow_peel_is_not_a_spot() -> None:
    # A faded yellow peel (H 27) whose V drops below 120 in dim light: hue outside the spot range.
    image, mask = _banana(_hsv_color(27, 150, 100))
    image[60:68, 30:40] = _hsv_color(18, 150, 100)              # a real brown spot
    spots = spot_mask(image, mask)
    assert spots[60:68, 30:40].all() and spots.sum() == 80


def test_dark_olive_spot_kept_dark_green_excluded() -> None:
    # For dark pixels the green bound is separate from the upper bound of the brown range:
    # H 27 dark olive-black counts as a spot, H 36 dark saturated green (green peel in shadow) does not.
    image, mask = _banana(_hsv_color(36, 150, 40))
    image[60:68, 30:40] = _hsv_color(27, 150, 40)
    spots = spot_mask(image, mask)
    assert spots[60:68, 30:40].all() and spots.sum() == 80


def test_spots_outside_mask_are_ignored() -> None:
    image, mask = _banana(_hsv_color(25, 200, 220))
    image[:10, :10] = 20                                        # dark spot on the background
    assert not spot_mask(image, mask).any()


def test_color_ratios() -> None:
    green = color_ratio_features(*_banana(_hsv_color(60, 200, 180)))
    yellow = color_ratio_features(*_banana(_hsv_color(28, 200, 220)))
    pale = color_ratio_features(*_banana(_hsv_color(60, 20, 220)))  # low saturation
    dark = color_ratio_features(*_banana(_hsv_color(60, 200, 10)))  # almost black
    assert green == {"ratio_green": 1.0, "ratio_yellow": 0.0}
    assert yellow == {"ratio_green": 0.0, "ratio_yellow": 1.0}
    assert pale == {"ratio_green": 0.0, "ratio_yellow": 0.0}
    assert dark == {"ratio_green": 0.0, "ratio_yellow": 0.0}


# --- texture ---

def test_glcm_flat_vs_textured() -> None:
    flat = glcm_features(*_banana())
    textured = glcm_features(*_noisy_banana())
    for d in config.GLCM_DISTANCES:
        assert flat[f"glcm_contrast_d{d}"] == 0
        assert flat[f"glcm_energy_d{d}"] == pytest.approx(1)
        assert textured[f"glcm_contrast_d{d}"] > 0


def test_lbp_histogram_sums_to_one() -> None:
    features = lbp_features(*_noisy_banana())
    assert len(features) == config.LBP_P + 2
    assert sum(features.values()) == pytest.approx(1.0)


# --- shape ---

def test_shape_of_ellipse_and_rectangle() -> None:
    ellipse = shape_features(*_banana())
    assert ellipse["shape_extent"] == pytest.approx(np.pi / 4, abs=0.03)
    assert ellipse["shape_eccentricity"] == pytest.approx(np.sqrt(1 - (18 / 50) ** 2), abs=0.02)
    assert ellipse["shape_solidity"] > 0.97

    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[40:80, 20:100] = 1
    rect = shape_features(_banana()[0], mask)
    assert rect["shape_extent"] == pytest.approx(1)
    assert rect["shape_solidity"] == pytest.approx(1)


def test_shape_is_scale_invariant() -> None:
    small = shape_features(*_banana())
    image, mask = _banana()
    big = shape_features(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
                         cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    for name in small:
        assert big[name] == pytest.approx(small[name], abs=0.02)
