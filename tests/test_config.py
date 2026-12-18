"""config.py tutarlılık testleri."""

from src import config


def test_classes_in_ripeness_order() -> None:
    assert config.CLASSES == ("unripe", "semi_ripe", "ripe", "overripe")


def test_class_map_targets_valid() -> None:
    for target in config.CLASS_MAP.values():
        assert target is None or target in config.CLASSES


def test_every_class_has_a_source_folder() -> None:
    assert set(config.CLASSES) <= set(config.CLASS_MAP.values())


def test_excluded_files_are_in_known_folders() -> None:
    for name in config.EXCLUDED_FILES:
        assert name.split("/")[0] in config.CLASS_MAP


def test_color_vector_size_is_57() -> None:
    assert 3 * (3 + config.HIST_BINS) == 57


def test_dark_green_starts_above_brown_spot_range() -> None:
    assert config.SPOT_HUE_RANGE[1] <= config.SPOT_DARK_GREEN_H_MIN <= 179


def test_hue_thresholds_in_opencv_range() -> None:
    for lo, hi in (config.BANANA_HUE_RANGE, config.SPOT_HUE_RANGE,
                   config.GREEN_HUE_RANGE, config.YELLOW_HUE_RANGE):
        assert 0 <= lo < hi <= 179
