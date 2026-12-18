"""BGR → RGB / HSV / Lab dönüşümleri ve kanal tanımları.

Her uzay için kanal adları ve OpenCV 8-bit değer aralıkları burada tanımlıdır. Değerler
OpenCV'nin uint8 ölçeğindedir:
- RGB: her kanal 0–255.
- HSV: H 0–179 (derece / 2), S ve V 0–255.
- Lab: L 0–255 (L* × 255/100), a* ve b* 128 merkezli (a* + 128, b* + 128).

Histogramlar bu teorik aralıkları değil, muz piksellerinin train setinde aldığı aralıkları
kullanır (``config.HIST_RANGES``); bu aralıklar ``hist_range`` ile hesaplanır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src import config


@dataclass(frozen=True)
class ColorSpace:
    """Bir renk uzayının dönüşüm kodu, kanal adları ve kanal başına [alt, üst) değer aralığı."""

    code: int
    channels: tuple[str, str, str]
    ranges: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


SPACES: dict[str, ColorSpace] = {
    "rgb": ColorSpace(cv2.COLOR_BGR2RGB, ("r", "g", "b"), ((0, 256), (0, 256), (0, 256))),
    "hsv": ColorSpace(cv2.COLOR_BGR2HSV, ("h", "s", "v"), ((0, 180), (0, 256), (0, 256))),
    "lab": ColorSpace(cv2.COLOR_BGR2LAB, ("l", "a", "b"), ((0, 256), (0, 256), (0, 256))),
}

# Döngüsel kanallar: (uzay, kanal indeksi) → periyot. H'de 0 ile 179 komşudur.
CIRCULAR_CHANNELS: dict[tuple[str, int], int] = {("hsv", 0): 180}


def convert(image: np.ndarray, space: str) -> np.ndarray:
    """BGR uint8 görüntüyü ``space`` uzayına çevirir (``rgb``, ``hsv`` veya ``lab``)."""
    if space not in SPACES:
        raise ValueError(f"Bilinmeyen renk uzayı: {space} (seçenekler: {', '.join(SPACES)})")
    return cv2.cvtColor(image, SPACES[space].code)


def histogram_values(values: np.ndarray, space: str, channel: int) -> np.ndarray:
    """Histograma girecek değerler: döngüsel kanalda ``HUE_WRAP`` ve üstü periyot kadar geri.

    Böylece H = 178 gibi kırmızı ucundaki bir ton, yeşil tarafındaki üst bine değil, 0'ın
    altına (fiziksel komşusu olan kırmızı/kahve tarafına) düşer.
    """
    values = values.astype(np.int32)
    period = CIRCULAR_CHANNELS.get((space, channel))
    if period is None:
        return values
    return np.where(values >= config.HUE_WRAP, values - period, values)


def value_bounds(space: str, channel: int) -> tuple[int, int]:
    """``histogram_values`` sonrası kanalın alabileceği [alt, üst) aralık."""
    period = CIRCULAR_CHANNELS.get((space, channel))
    if period is None:
        return SPACES[space].ranges[channel]
    return config.HUE_WRAP - period, config.HUE_WRAP


def hist_range(values: np.ndarray, bounds: tuple[int, int],
               bins: int = config.HIST_BINS,
               percentiles: tuple[float, float] = config.HIST_RANGE_PERCENTILES) -> tuple[int, int]:
    """Tam sayı değerli bir kanal için histogram aralığı [alt, üst).

    Aralık değerlerin ``percentiles`` yüzdeliklerini kapsar; genişliği ``bins``'in katına
    büyütülür (iki yana eşit) ki her bin aynı sayıda tam sayı değeri kapsasın. Aksi hâlde
    bazı binler 2, bazıları 3 değer toplar ve histogramda yapay bir dişli desen oluşur.
    Sonuç ``bounds`` içinde kalacak şekilde kaydırılır.
    """
    lo = math.floor(np.percentile(values, percentiles[0]))
    hi = math.ceil(np.percentile(values, percentiles[1])) + 1
    width = math.ceil((hi - lo) / bins) * bins
    lo -= (width - (hi - lo)) // 2
    lo = min(max(lo, bounds[0]), bounds[1] - width)
    return lo, lo + width
