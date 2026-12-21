"""Checks that data/raw matches the expected dataset (skipped when there is no data)."""

import pytest

from src import config

EXPECTED_COUNTS = {"Green": 212, "Semi-ripe": 204, "Ripe": 201, "Overripe": 203}


def _images(folder: str) -> list:
    return [p for p in (config.RAW_DIR / folder).glob("*")
            if p.suffix.lower() in config.IMAGE_EXTENSIONS]


pytestmark = pytest.mark.skipif(
    not any(_images(folder) for folder in EXPECTED_COUNTS),
    reason="Dataset is not under data/raw",
)


@pytest.mark.parametrize("folder, count", EXPECTED_COUNTS.items())
def test_image_count(folder: str, count: int) -> None:
    assert len(_images(folder)) == count


def test_excluded_files_exist() -> None:
    for name in config.EXCLUDED_FILES:
        assert (config.RAW_DIR / name).is_file()
