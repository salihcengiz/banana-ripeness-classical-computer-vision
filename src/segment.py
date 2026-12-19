"""AŞAMA 2 — Muzu arka plandan ayırma (ikili maske).

Girdi ön işlenmiş BGR görüntüdür (bkz. ``preprocess.py``). Yöntem HSV üzerindedir ve tüm
deneylerde aynı parametrelerle çalışır; böylece renk uzayı karşılaştırmasında maskeler sabit
kalır:

1. Renk koşulu: S kanalına Otsu (tabanı ``SEG_S_MIN``) **VE** hue ``BANANA_HUE_RANGE`` içinde.
2. Koyu piksel koşulu: ``V < DARK_V_MAX``. İki koşul **VEYA** ile birleşir; siyahlaşmış
   muzların doygunluğu düşük olduğu için yalnız renk koşulu onları kaçırır.
3. Morfolojik opening (gürültü) ve closing (boşluk).
4. En büyük bağlı bileşen = muz.
5. Delik doldurma (maskenin içinde kalan lekeler).

Öğrenen yöntem (K-means, GMM, GrabCut vb.) kullanılmaz.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from src import config


def _kernel(size: int) -> np.ndarray:
    """Eliptik yapı elemanı: muzun yuvarlak hatlarına kare kernelden daha iyi uyar."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """İkili maskede yalnızca en büyük 8-bağlı bileşeni bırakır.

    Her karede tek muz olduğu için en büyük bileşen muzdur; zemindeki kırıntılar, kâğıt
    kenarları ve küçük gölge parçaları atılır. Bileşen yoksa boş maske döner.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == biggest, 255, 0).astype(np.uint8)


def large_components(mask: np.ndarray, min_area_ratio: float) -> np.ndarray:
    """Alanı görüntü alanının ``min_area_ratio`` katından büyük bütün bileşenleri bırakır.

    Salkım modu: veri setinde her karede tek muz vardır, ama ``predict.py``'ye verilen dış bir
    görüntüde birden fazla muz olabilir. En büyük bileşen yalnız bir muzu seçerdi; bu mod
    belli büyüklüğün üstündeki bütün muzları birlikte tutar (CLAUDE.md §9).
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_ratio * mask.size
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Maskenin dış sınırıyla tamamen çevrili boşlukları doldurur.

    Muzun ortasındaki leke veya parlama renk koşulunu sağlamasa da muzun parçasıdır; leke
    analizi maske içinde yapılacağı için bu pikseller maskeden düşmemelidir.
    """
    return np.where(binary_fill_holes(mask > 0), 255, 0).astype(np.uint8)


def segment_steps(image: np.ndarray,
                  dark_v_max: int | None = config.DARK_V_MAX,
                  all_components: bool = False) -> dict[str, np.ndarray]:
    """Segmentasyon adımlarını sırayla uygular ve ara maskeleri döndürür.

    Anahtarlar: ``s_otsu``, ``hue``, ``color`` (= s_otsu VE hue), ``dark``, ``combined``,
    ``opened``, ``closed``, ``largest``, ``mask`` (delikleri doldurulmuş son maske).
    Hepsi görüntüyle aynı boyutta, {0, 255} değerli uint8 dizilerdir.

    ``dark_v_max=None`` koyu piksel koşulunu kapatır (yalnız S + hue kuralı); rapordaki
    iki kuralın karşılaştırması ve eşik taraması için kullanılır. ``all_components=True``
    salkım modudur: en büyük bileşen yerine ``MIN_COMPONENT_AREA_RATIO``'dan büyük bütün
    bileşenler tutulur (yalnız ``predict.py``; veri seti ve deneyler varsayılanı kullanır).
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"BGR uint8 (H, W, 3) görüntü bekleniyordu, gelen: {image.dtype} {image.shape}")
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))

    # Otsu: S histogramını iki gruba (zemin / muz) en iyi ayıran eşiği görüntü başına bulur.
    # Otsu her zaman iki grup varsaydığı için eşik SEG_S_MIN'in altına inemez: aksi hâlde
    # muz olmayan düz bir zeminde kâğıdın kendisi muz sayılırdı.
    otsu, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, s_otsu = cv2.threshold(sat, max(otsu, config.SEG_S_MIN), 255, cv2.THRESH_BINARY)
    if config.USE_HUE_RANGE:
        hue_ok = cv2.inRange(hue, *config.BANANA_HUE_RANGE)
    else:
        hue_ok = np.full_like(hue, 255)
    steps = {"s_otsu": s_otsu, "hue": hue_ok, "color": cv2.bitwise_and(s_otsu, hue_ok)}

    if dark_v_max is None:
        steps["dark"] = np.zeros_like(val)
    else:
        steps["dark"] = np.where(val < dark_v_max, 255, 0).astype(np.uint8)
    steps["combined"] = cv2.bitwise_or(steps["color"], steps["dark"])

    steps["opened"] = cv2.morphologyEx(steps["combined"], cv2.MORPH_OPEN,
                                       _kernel(config.MORPH_OPEN_KSIZE))
    steps["closed"] = cv2.morphologyEx(steps["opened"], cv2.MORPH_CLOSE,
                                       _kernel(config.MORPH_CLOSE_KSIZE))
    steps["largest"] = (large_components(steps["closed"], config.MIN_COMPONENT_AREA_RATIO)
                        if all_components else largest_component(steps["closed"]))
    steps["mask"] = fill_holes(steps["largest"])
    return steps


def banana_mask(image: np.ndarray, dark_v_max: int | None = config.DARK_V_MAX,
                all_components: bool = False) -> np.ndarray:
    """Ön işlenmiş BGR görüntüden muz maskesi (uint8, muz=255, zemin=0).

    Muz bulunamazsa hata vermez, boş maske döndürür; öznitelik aşaması bu durumu ele alır.
    ``all_components`` için bkz. ``segment_steps``.
    """
    return segment_steps(image, dark_v_max, all_components)["mask"]
