"""segment.py testleri: maske biçimi, leke/gölge/siyah muz davranışı ve gerçek veri."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src import config
from src.io_utils import load_dataset_index, read_image
from src.preprocess import preprocess
from src.segment import (banana_mask, fill_holes, large_components, largest_component,
                         segment_steps)

PAPER = (215, 215, 210)          # açık renkli zemin (BGR)
YELLOW = (40, 200, 220)          # sarı muz
BRUISE = (90, 95, 100)           # soluk, doygunluğu düşük leke: renk koşulunu sağlamaz
SHADOW = (150, 150, 150)         # gri gölge (S≈0, V=150)
BLACK = (25, 25, 30)             # siyahlaşmış muz (V=30, ton kırmızıya yakın)


def _scene() -> np.ndarray:
    """Zeminde, içinde leke olan sarı bir elips ve yanında gölge."""
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (70, 64), (45, 22), 0, 0, 360, SHADOW, -1)     # gölge (kaydırılmış)
    cv2.ellipse(image, (60, 60), (45, 22), 0, 0, 360, YELLOW, -1)     # muz
    image[52:68, 50:66] = BRUISE                                       # 16×16 leke
    return image


def _black_banana() -> np.ndarray:
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (64, 64), (45, 20), 30, 0, 360, BLACK, -1)
    return image


def _banana_pixels() -> np.ndarray:
    """_scene'deki muzun gerçek alanı (leke dahil)."""
    truth = np.zeros((128, 128), dtype=np.uint8)
    cv2.ellipse(truth, (60, 60), (45, 22), 0, 0, 360, 255, -1)
    return truth > 0


# --- maske biçimi ---

def test_mask_format() -> None:
    image = _scene()
    mask = banana_mask(image)
    assert mask.shape == image.shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}


def test_mask_is_single_component() -> None:
    count, _ = cv2.connectedComponents(banana_mask(_scene()))
    assert count == 2          # arka plan + muz


def test_steps_keys_and_final_mask() -> None:
    steps = segment_steps(_scene())
    assert list(steps) == ["s_otsu", "hue", "color", "dark", "combined",
                           "opened", "closed", "largest", "mask"]
    assert np.array_equal(steps["mask"], banana_mask(_scene()))


# --- muz, leke, gölge ---

def test_mask_matches_banana() -> None:
    mask = banana_mask(_scene()) > 0
    truth = _banana_pixels()
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.95


def test_bruise_is_inside_mask() -> None:
    steps = segment_steps(_scene())
    assert not steps["color"][52:68, 50:66].any()      # leke renk koşulunu sağlamıyor
    assert steps["mask"][52:68, 50:66].all()           # ama delik doldurmayla maskede


def test_shadow_and_background_excluded() -> None:
    mask = banana_mask(_scene())
    assert not mask[64, 113]            # yalnızca gölgenin olduğu nokta
    assert not mask[:5].any() and not mask[-5:].any()


# --- siyah muz ---

def test_black_banana_needs_dark_condition() -> None:
    image = _black_banana()
    truth = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.ellipse(truth, (64, 64), (45, 20), 30, 0, 360, 255, -1)
    with_dark = banana_mask(image) > 0
    without_dark = banana_mask(image, dark_v_max=None) > 0
    assert (with_dark & (truth > 0)).sum() / (truth > 0).sum() > 0.95
    assert (without_dark & (truth > 0)).sum() / (truth > 0).sum() < 0.05


# --- kenar durumları ---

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
    # İki muz + bir kırıntı: varsayılan yalnız en büyüğünü, salkım modu iki muzu da tutar.
    image = np.full((128, 128, 3), PAPER, dtype=np.uint8)
    cv2.ellipse(image, (35, 40), (25, 12), 0, 0, 360, YELLOW, -1)
    cv2.ellipse(image, (90, 90), (30, 14), 0, 0, 360, YELLOW, -1)
    image[110:112, 10:12] = YELLOW                                     # kırıntı (4 px)
    count = lambda m: cv2.connectedComponents((m > 0).astype(np.uint8))[0] - 1
    assert count(banana_mask(image)) == 1
    assert count(banana_mask(image, all_components=True)) == 2
    tiny = np.zeros((100, 100), np.uint8)
    tiny[:3, :3] = 255                                                 # %0,09 < %1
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


# --- gerçek veri seti ---

@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not any((config.RAW_DIR / "Green").glob("*.jpg")):
        pytest.skip("Veri seti data/raw altında değil")
    return load_dataset_index()


def test_whole_dataset_masks_are_plausible(dataset: pd.DataFrame) -> None:
    for path in dataset["path"]:
        image = preprocess(read_image(config.RAW_DIR / path))
        mask = banana_mask(image)
        ratio = (mask > 0).mean()
        assert mask.shape == image.shape[:2], path
        assert 0.01 < ratio < 0.6, f"{path}: maske alanı %{ratio * 100:.1f}"
