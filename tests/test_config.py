"""Consistency tests for config.py."""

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


def test_model_grids_keep_old_values_and_use_alpha() -> None:
    # The widened grid contains the old one (history [51]); LogReg uses alpha = 1/C instead of C.
    grids = config.MODEL_PARAM_GRIDS
    assert set(grids) == {"svm", "knn", "rf", "logreg"}
    assert "clf__C" not in grids["logreg"]
    assert {100, 10, 1, 0.1} <= set(grids["logreg"]["clf__alpha"])     # old C: 0.01 … 10
    assert {0.1, 1, 10, 100} <= set(grids["svm"]["clf__C"])
    assert {"scale", 0.001, 0.01} <= set(grids["svm"]["clf__gamma"])
    assert {3, 5, 9, 15} <= set(grids["knn"]["clf__n_neighbors"])
    assert {1, 3} <= set(grids["rf"]["clf__min_samples_leaf"])
