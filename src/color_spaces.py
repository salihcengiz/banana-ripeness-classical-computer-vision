"""BGR → RGB / HSV / Lab dönüşümleri ve kanal tanımları.

Her uzay için kanal adları ve OpenCV 8-bit değer aralıkları burada tanımlıdır; histogram
aralıkları bunlardan gelir. Değerler OpenCV'nin uint8 ölçeğindedir:
- RGB: her kanal 0–255.
- HSV: H 0–179 (derece / 2), S ve V 0–255.
- Lab: L 0–255 (L* × 255/100), a* ve b* 128 merkezli (a* + 128, b* + 128).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorSpace:
    """Bir renk uzayının dönüşüm kodu, kanal adları ve kanal başına [alt, üst) aralığı."""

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
