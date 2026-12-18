"""AŞAMA 3 — Maske içi piksellerden öznitelik vektörü çıkarma.

Girdi: ön işlenmiş BGR uint8 görüntü ve aynı boyutta ikili maske (sıfırdan farklı = muz).
Bütün öznitelikler yalnızca maske içinden hesaplanır; arka plan sınıfa göre değiştiği için
(CLAUDE.md §1.1) vektöre girmez.

Gruplar ve sütun önekleri:
- ``color_features(img, mask, space)`` → ``rgb_*`` / ``hsv_*`` / ``lab_*``: her kanal için
  ortalama (H için dairesel), std, medyan ve ``HIST_BINS`` binlik normalize histogram
  (aralıklar train setinden, ``config.HIST_RANGES``).
  Üç uzayda da aynı şablon: 3 × (3 + 16) = 57 boyut.
- ``spot_features`` → ``spot_*``: kahverengi leke oranı, sayısı, ortalama boyutu.
- ``color_ratio_features`` → ``ratio_*``: yeşil ve sarı piksel oranı.
- ``glcm_features`` → ``glcm_*``, ``lbp_features`` → ``lbp_*``: doku.
- ``shape_features`` → ``shape_*``: solidity, eccentricity, extent.

Eşik aralıkları yarı açıktır: ``alt <= x < üst`` (bitişik aralıklarda bir piksel iki kez
sayılmaz). Vektör uzunluğu her görüntüde sabittir; boş maskede bütün değerler 0 olur, NaN
üretilmez.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops

from src import config
from src.color_spaces import CIRCULAR_CHANNELS, SPACES, convert, histogram_values


def _check_inputs(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Girdileri doğrular ve maskeyi bool diziye çevirir."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"BGR uint8 (H, W, 3) görüntü bekleniyordu, gelen: {image.dtype} {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Maske boyutu {mask.shape}, görüntü boyutu {image.shape[:2]}")
    return mask.astype(bool)


def _in_range(values: np.ndarray, value_range: tuple[int, int]) -> np.ndarray:
    """``alt <= değer < üst`` olan elemanlar için True."""
    return (values >= value_range[0]) & (values < value_range[1])


# ---------------------------------------------------------------------------
# A) Renk uzayına bağlı öznitelikler
# ---------------------------------------------------------------------------

def _circular_mean_std(values: np.ndarray, period: int) -> tuple[float, float]:
    """Döngüsel bir kanalın ortalaması ve standart sapması (kanalın kendi biriminde).

    Değerler birim çember üzerinde açılara çevrilir. Ortalama, birim vektörlerin
    ortalamasının açısıdır: ``atan2(mean(sin), mean(cos))``. Böylece H = 2 ile H = 178'in
    ortalaması 90 değil 0 çıkar. Std, ortalama vektörün uzunluğundan (R) hesaplanan dairesel
    standart sapmadır: ``sqrt(-2 ln R)``; R = 1 (hepsi aynı) iken 0 olur.
    """
    angles = values.astype(np.float64) * (2 * np.pi / period)
    sin, cos = np.sin(angles).mean(), np.cos(angles).mean()
    mean = np.arctan2(sin, cos) % (2 * np.pi)
    length = min(np.hypot(sin, cos), 1.0)
    std = np.sqrt(-2 * np.log(length)) if length > 0 else np.pi
    scale = period / (2 * np.pi)
    return float(mean * scale) % period, float(std * scale)


def color_features(image: np.ndarray, mask: np.ndarray, space: str) -> dict[str, float]:
    """Seçilen renk uzayında kanal istatistikleri ve histogramları (57 boyut).

    Her kanal için ortalama, std, medyan ve ``HIST_BINS`` binlik histogram; histogram maske
    piksel sayısına bölünür (toplamı 1), böylece muzun görüntüde kapladığı alandan
    bağımsızdır. Histogram aralığı kanalın teorik aralığı (0–255) değil, muz piksellerinin
    train setinde aldığı aralıktır (``config.HIST_RANGES``): teorik aralıkta Lab a*/b*
    binlerinin çoğu her görüntüde boş kalıyor, uzaylar farklı çözünürlükte ölçülüyordu.
    Aralık dışı değerler uç bine kırpılır, böylece toplam hep 1'dir (ör. parlaklığı
    değiştirilmiş ya da dış görüntüler). H'de kırmızı ucundaki tonlar önce 0'ın altına
    taşınır (``color_spaces.histogram_values``).

    HSV'nin H kanalında ortalama ve std dairesel hesaplanır (bkz. ``_circular_mean_std``).
    Medyan doğrusal kalır: muz tonları (yaklaşık 5–90) 0/179 sınırından uzaktır, sınırı
    yalnızca hue'su anlamsız olan çok koyu pikseller geçebilir. Bu koyu pikseller (siyah
    muz) için V ve leke öznitelikleri belirleyicidir.
    """
    mask = _check_inputs(image, mask)
    spec = SPACES[space]
    pixels = convert(image, space)[mask]
    features: dict[str, float] = {}
    for i, channel in enumerate(spec.channels):
        name = f"{space}_{channel}"
        values = pixels[:, i]
        if values.size == 0:
            stats = (0.0, 0.0, 0.0)
            hist = np.zeros(config.HIST_BINS)
        else:
            period = CIRCULAR_CHANNELS.get((space, i))
            if period is None:
                mean, std = float(values.mean()), float(values.std())
            else:
                mean, std = _circular_mean_std(values, period)
            stats = (mean, std, float(np.median(values)))
            lo, hi = config.HIST_RANGES[space][i]
            clipped = np.clip(histogram_values(values, space, i), lo, hi - 1)
            hist = np.histogram(clipped, bins=config.HIST_BINS, range=(lo, hi))[0] / values.size
        features.update({f"{name}_mean": stats[0], f"{name}_std": stats[1],
                         f"{name}_median": stats[2]})
        features.update({f"{name}_hist{b:02d}": float(v) for b, v in enumerate(hist)})
    return features


# ---------------------------------------------------------------------------
# B) Renk uzayından bağımsız öznitelikler
# ---------------------------------------------------------------------------

def spot_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Muz üzerindeki kahverengi/siyah leke pikselleri (bool).

    İki tür leke:
    - kahverengi: H ``SPOT_HUE_RANGE`` içinde, V < ``SPOT_V_MAX`` ve S < ``SPOT_S_MAX``;
    - koyu: V < ``SPOT_DARK_V_MAX``, ama koyu doygun yeşil değil (H >= ``SPOT_DARK_GREEN_H_MIN``
      ve S >= ``SPOT_DARK_GREEN_S_MIN`` olan piksel leke sayılmaz).

    Kahverengi aralığın üst sınırı (25) sağlıklı sarı kabuğun tonunu (22–28) büyük ölçüde
    dışarıda bırakır; loş ışıkta V < 120'ye inen sarı kabuk böylece leke sayılmaz.

    Doygunluk koşulları gölgeyi ayırmak içindir. Gölge ışığı azaltır ama kabuğun rengini
    değiştirmez; HSV'de H ve S ışık şiddetinin ölçeklenmesine karşı (yaklaşık) değişmezdir,
    yalnızca V düşer. Gölgedeki sarı kabuk bu yüzden doygun kalır, kahverengi leke ise
    soluktur. Gölgedeki yeşil kabuk da koyu ama doygundur; siyahlaşmış bölgelerin
    doygunluğu ise düşüktür. ``SPOT_MIN_AREA``'dan küçük bağlı bileşenler gürültü sayılıp
    atılır. Rapor figürlerinde leke haritası olarak da kullanılır.
    """
    mask = _check_inputs(image, mask)
    hsv = convert(image, "hsv")
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    brown = _in_range(hue, config.SPOT_HUE_RANGE) & (value < config.SPOT_V_MAX) \
        & (sat < config.SPOT_S_MAX)
    dark_green = (hue >= config.SPOT_DARK_GREEN_H_MIN) & (sat >= config.SPOT_DARK_GREEN_S_MIN)
    dark = (value < config.SPOT_DARK_V_MAX) & ~dark_green
    spots = (brown | dark) & mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(spots.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= config.SPOT_MIN_AREA
    return keep[labels]


def spot_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Kahverengi leke analizi: alan oranı, leke sayısı, ortalama leke boyutu.

    - ``spot_ratio``: leke pikseli / muz pikseli (olgun–aşırı olgun ayrımının ana göstergesi).
    - ``spot_count``: 8-komşulukla ayrık leke sayısı (az sayıda büyük leke ile çok sayıda
      küçük benek farklı olgunluk evrelerine karşılık gelir).
    - ``spot_mean_size``: ortalama leke alanı / muz alanı. Muz alanına bölünür, çünkü kamera
      mesafesi sınıfa göre değişir ve ham piksel alanı bunu öğrenirdi (CLAUDE.md §1.1).
    """
    area = int(_check_inputs(image, mask).sum())
    spots = spot_mask(image, mask)
    count = cv2.connectedComponents(spots.astype(np.uint8), connectivity=8)[0] - 1
    spot_area = int(spots.sum())
    return {
        "spot_ratio": spot_area / area if area else 0.0,
        "spot_count": float(count),
        "spot_mean_size": spot_area / count / area if count else 0.0,
    }


def color_ratio_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Yeşil ve sarı piksellerin muz alanına oranı.

    Yeşil = H ``GREEN_HUE_RANGE`` içinde, sarı = H ``YELLOW_HUE_RANGE`` içinde. İkisinde de
    S >= ``COLOR_RATIO_S_MIN`` ve V >= ``COLOR_RATIO_V_MIN`` şartı aranır: doygunluğu düşük
    ya da çok koyu piksellerin tonu güvenilmezdir (siyahlaşmış muzun pikselleri rastgele
    yeşil aralığına düşebiliyor). Oranın paydası bütün muz pikselleridir. Ham → yarı olgun →
    olgun geçişinin yorumlanabilir bir göstergesidir.
    """
    mask = _check_inputs(image, mask)
    pixels = convert(image, "hsv")[mask]
    if len(pixels) == 0:
        return {"ratio_green": 0.0, "ratio_yellow": 0.0}
    hue = pixels[:, 0]
    reliable = (pixels[:, 1] >= config.COLOR_RATIO_S_MIN) & (pixels[:, 2] >= config.COLOR_RATIO_V_MIN)
    return {
        "ratio_green": float((_in_range(hue, config.GREEN_HUE_RANGE) & reliable).mean()),
        "ratio_yellow": float((_in_range(hue, config.YELLOW_HUE_RANGE) & reliable).mean()),
    }


def glcm_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """GLCM (Haralick) doku öznitelikleri, yalnızca muz içindeki piksel çiftlerinden.

    Gri görüntü ``GLCM_LEVELS`` seviyeye nicemlenir (1..L); maske dışı pikseller ayrı bir 0
    seviyesi alır. GLCM hesaplandıktan sonra 0 seviyesinin satır ve sütunu atılır, böylece
    muz–zemin sınırındaki çiftler dokuya karışmaz. Özellikler her mesafe için dört açının
    ortalamasıdır (yönden bağımsızlık); ad örneği: ``glcm_contrast_d1``.
    """
    mask = _check_inputs(image, mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    levels = config.GLCM_LEVELS
    quantized = np.where(mask, gray.astype(np.int32) * levels // 256 + 1, 0).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=config.GLCM_DISTANCES,
                        angles=np.deg2rad(config.GLCM_ANGLES_DEG), levels=levels + 1)
    glcm = glcm[1:, 1:].astype(np.float64)
    totals = glcm.sum(axis=(0, 1))
    features: dict[str, float] = {}
    for d_index, distance in enumerate(config.GLCM_DISTANCES):
        valid = totals[d_index] > 0             # muz bu mesafede hiç çift içermiyorsa
        for prop in config.GLCM_PROPS:
            name = f"glcm_{prop}_d{distance}"
            if not valid.any():
                features[name] = 0.0
                continue
            sub = glcm[:, :, [d_index], :][..., valid]
            values = graycoprops(sub / sub.sum(axis=(0, 1)), prop)
            features[name] = float(np.nan_to_num(values).mean())
    return features


def lbp_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Uniform LBP histogramı (P = ``LBP_P``, R = ``LBP_R`` → P + 2 bin).

    Her piksel, R yarıçaplı çemberdeki P komşusuyla karşılaştırılıp ikili bir desene
    çevrilir (Ojala vd., 2002); "uniform" yöntem en fazla iki 0/1 geçişi olan desenleri
    ayrı, geri kalanları tek bir binde toplar. Histogram, maskenin R kadar aşındırılmış
    halinden alınır: sınırdaki pikseller komşu olarak zemini görür ve muzun dokusunu değil
    kenarını kodlar.
    """
    mask = _check_inputs(image, mask)
    n_bins = config.LBP_P + 2
    size = 2 * config.LBP_R + 1
    inner = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    if not inner.any():
        hist = np.zeros(n_bins)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        codes = local_binary_pattern(gray, config.LBP_P, config.LBP_R, config.LBP_METHOD)
        hist = np.bincount(codes[inner].astype(int), minlength=n_bins)[:n_bins] / inner.sum()
    return {f"lbp_{b:02d}": float(v) for b, v in enumerate(hist)}


def shape_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Ölçekten bağımsız şekil öznitelikleri.

    - ``shape_solidity``: alan / dışbükey zarf alanı (eğrilik ve girintiler düşürür).
    - ``shape_eccentricity``: aynı ikinci momentlere sahip elipsin dış merkezliği (0 = daire,
      1'e yakın = uzun).
    - ``shape_extent``: alan / sınırlayıcı kutu alanı. Muzlar yatay çekildiği için eksene
      hizalı kutu yeterlidir (history [14]).
    Ham alan ve çevre kullanılmaz: kamera mesafesi sınıfa göre değişiyor (history [8]).
    """
    mask = _check_inputs(image, mask)
    names = ("shape_solidity", "shape_eccentricity", "shape_extent")
    if not mask.any():
        return dict.fromkeys(names, 0.0)
    region = regionprops(mask.astype(np.uint8))[0]
    return dict(zip(names, map(float, (region.solidity, region.eccentricity, region.extent))))


# ---------------------------------------------------------------------------
# Tüm vektör
# ---------------------------------------------------------------------------

def extract_all(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Bir görüntünün bütün öznitelikleri: üç renk uzayı ve sabit öznitelikler.

    Sütun sırası her görüntüde aynıdır; ``features.csv`` bu sözlüklerden oluşur.
    """
    features: dict[str, float] = {}
    for space in config.COLOR_SPACES:
        features.update(color_features(image, mask, space))
    for group in (spot_features, color_ratio_features, glcm_features, lbp_features,
                  shape_features):
        features.update(group(image, mask))
    return features
