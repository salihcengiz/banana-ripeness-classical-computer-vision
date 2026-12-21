"""visualize.py tests: are the figures written, are the examples chosen from train only."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import write_image
from src.visualize import (class_examples_figure, collect_report_figures, image_figures,
                           pick_examples, preprocessing_figure, segmentation_figure,
                           pick_misclassified, spot_maps_figure)

PAPER = (215, 215, 210)
COLORS = {"unripe": (60, 170, 90), "semi_ripe": (40, 190, 200),
          "ripe": (40, 200, 225), "overripe": (25, 25, 30)}


def _scene(color: tuple[int, int, int], shift: int = 0, tint: int = 0) -> np.ndarray:
    paper = (PAPER[0] + tint, PAPER[1], PAPER[2] - tint)                # background with a colour cast
    image = np.full((96, 96, 3), paper, dtype=np.uint8)
    cv2.ellipse(image, (48 + shift, 48), (32, 14), 15, 0, 360, color, -1)
    cv2.circle(image, (48 + shift, 48), 4, (30, 60, 110), -1)            # brown spot
    return image


def test_pipeline_figures_are_written(tmp_path: Path) -> None:
    preprocessing_figure(_scene(COLORS["ripe"], tint=10), "a", _scene(COLORS["ripe"]), "b",
                         tmp_path / "pre.png")
    segmentation_figure(_scene(COLORS["semi_ripe"]), "c", _scene(COLORS["overripe"]), "d",
                        tmp_path / "seg.png")
    spot_maps_figure({label: (_scene(c), label) for label, c in COLORS.items()},
                     tmp_path / "spots.png")
    class_examples_figure({label: (_scene(c), label) for label, c in COLORS.items()},
                          tmp_path / "classes.png")
    for name in ("pre.png", "seg.png", "spots.png", "classes.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_image_figures(tmp_path: Path) -> None:
    paths = image_figures(_scene(COLORS["ripe"]), "Ripe_x.jpg", tmp_path)
    assert [p.name for p in paths] == ["Ripe_x_preprocess.png", "Ripe_x_segmentation.png",
                                       "Ripe_x_spots.png"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_pick_examples_uses_only_train(tmp_path: Path) -> None:
    rows = []
    for label, color in COLORS.items():
        for i in range(3):
            path = f"{label}/{label}_{i}.png"
            # The test images are the most "striking" ones: picking them would leak the test set.
            tint = 40 if i == 2 else 5 * i
            write_image(tmp_path / path, _scene(color, shift=4 * i, tint=tint))
            rows.append({"path": path, "label": label, "split": "test" if i == 2 else "train",
                         "spot_ratio": 0.9 if i == 2 else 0.1 * i,
                         "hsv_h_mean": 90.0 if i == 2 else 20.0 + i})
    index = pd.DataFrame(rows)
    picks = pick_examples(index, tmp_path, features=index)
    train = set(index.loc[index["split"] == "train", "path"])
    assert set(picks.values()) <= train
    assert {"wb", "clahe", "dark", "segment"} <= set(picks)
    assert {f"spot_{label}" for label in COLORS} <= set(picks)
    assert {f"class_{label}" for label in COLORS} <= set(picks)
    assert picks["wb"].endswith("_1.png")                                # strongest cast in train


def test_collect_report_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "present.png").write_bytes(b"png")
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(config, "REPORT_FIGURES", ("results/present.png", "results/missing.png"))
    missing = collect_report_figures(tmp_path / "report")
    assert missing == ["results/missing.png"]
    assert (tmp_path / "report" / "present.png").read_bytes() == b"png"


def test_pick_misclassified_follows_types() -> None:
    """Only the defined error types are chosen; at most the requested count per type, by number."""
    rows = [(f"Overripe/Overripe_{i}.jpg", "overripe", "semi_ripe") for i in range(1, 11)]
    rows += [("Ripe/Ripe_1.jpg", "ripe", "ripe"), ("Ripe/Ripe_2.jpg", "ripe", "semi_ripe"),
             ("Green/Green_1.jpg", "unripe", "semi_ripe")]
    predictions = pd.DataFrame(rows, columns=["path", "label", "main"])
    picks = pick_misclassified(predictions)
    paths = [row["path"] for row in picks]
    n_over = dict((t, n) for t, _, n in config.MISCLASSIFIED_EXAMPLE_TYPES)["overripe"]
    assert sum(p.startswith("Overripe") for p in paths) == n_over
    assert paths[0] == "Overripe/Overripe_1.jpg" and "Overripe/Overripe_10.jpg" in paths
    assert "Ripe/Ripe_2.jpg" in paths and "Ripe/Ripe_1.jpg" not in paths
    assert "Green/Green_1.jpg" not in paths
