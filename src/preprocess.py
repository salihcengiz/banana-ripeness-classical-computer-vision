"""AŞAMA 1 — Ön işleme.

Adımlar (parametreler ``config.py``):
1. Uzun kenarı ``RESIZE_LONG_SIDE`` olacak şekilde küçültme (en-boy korunur, büyütme yok).
2. Median blur — tuz-biber gürültüsünü kenarları koruyarak azaltır.
3. Zemin referanslı gray-world beyaz dengesi — ışık kaynağından gelen renk kaymasını azaltır.
4. (Deney, varsayılan kapalı) Zemine göre parlaklık normalizasyonu — zeminin parlaklığını
   sabit bir değere getirir, ışık şiddetindeki farkı azaltır (``USE_EXPOSURE_NORM``).
5. Lab L kanalına CLAHE — renk bilgisini bozmadan kontrastı dengeler. Varsayılan olarak
   kapalı (``USE_CLAHE = False``): gölgeleri koyulaştırıp maskeye sokuyordu.

Her adım ayrı, saf bir fonksiyondur: BGR uint8 görüntü alır, yenisini döndürür, girdiyi
değiştirmez. ``preprocess_steps`` ara sonuçları rapor figürleri için sırayla verir.
"""

from __future__ import annotations

import cv2
import numpy as np

from src import config


def _check_bgr(image: np.ndarray) -> None:
    """Girdinin (yükseklik, genişlik, 3) boyutlu uint8 BGR görüntü olduğunu doğrular."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"BGR uint8 (H, W, 3) görüntü bekleniyordu, gelen: {image.dtype} {image.shape}")


def resize_long_side(image: np.ndarray, long_side: int = config.RESIZE_LONG_SIDE) -> np.ndarray:
    """Uzun kenarı ``long_side`` piksele indirir; en-boy oranı korunur.

    Yalnızca küçültür: büyütme yeni bilgi eklemez, yalnızca enterpolasyon yapar. Veri seti
    zaten 256×256 olduğu için bu adım esas olarak ``predict.py``'ye verilen büyük dış
    görüntüler içindir. Küçültmede ``INTER_AREA`` kullanılır: pikselleri ortaladığı için
    örtüşme (aliasing) üretmez.
    """
    h, w = image.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return image.copy()
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def median_denoise(image: np.ndarray, ksize: int = config.MEDIAN_KSIZE) -> np.ndarray:
    """Median blur ile gürültü azaltır.

    Median, Gaussian'ın aksine kenarları yumuşatmaz ve tek tük aykırı pikselleri (tuz-biber,
    JPEG kalıntısı) tamamen siler. Kernel 3 tutulur: 256 px'te daha büyük kernel küçük
    kahverengi lekeleri de silerdi.
    """
    return cv2.medianBlur(image, ksize)


def gray_world(image: np.ndarray,
               s_max: int = config.WB_BG_S_MAX,
               min_ratio: float = config.WB_BG_MIN_RATIO) -> np.ndarray:
    """Zemin referanslı gray-world beyaz dengesi.

    Varsayım: zemin (beyaz kâğıt) gridir. Kazançlar yalnızca doygunluğu düşük
    (``S < s_max``) piksellerden hesaplanır; her kanal bu piksellerin ortak ortalamasına
    ölçeklenir (kazanç = genel ortalama / kanal ortalaması) ve kazanç tüm görüntüye uygulanır.
    Böylece ışığın renk kayması giderilir ve muzlar aynı referansa göre karşılaştırılır.

    Neden tüm görüntü değil: klasik gray-world bütün piksellerin ortalamasını kullanır;
    burada muzun sarı/yeşil pikselleri ortalamayı çeker ve yöntem bunu "düzeltmek" için
    görüntüye mavi ekler. Etki muzun rengine ve kapladığı alana bağlı olduğundan sınıfa göre
    değişir (veri setinde zemin kayması 5'ten 11–15'e çıkıyordu; zemin referansıyla 0,3).

    Zemin piksellerinin oranı ``min_ratio``'dan azsa (ör. muzun kareyi doldurduğu dış
    görüntü) ya da bir kanalın ortalaması 0 ise görüntü değiştirilmeden döndürülür.
    """
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    background = saturation < s_max
    if background.mean() < min_ratio:
        return image.copy()
    means = image[background].mean(axis=0)
    if means.min() <= 0:
        return image.copy()
    gains = means.mean() / means
    balanced = image.astype(np.float32) * gains.astype(np.float32)
    return np.clip(np.rint(balanced), 0, 255).astype(np.uint8)


def normalize_exposure(image: np.ndarray,
                       target_v: int = config.EXPOSURE_TARGET_V,
                       s_max: int = config.WB_BG_S_MAX,
                       min_ratio: float = config.WB_BG_MIN_RATIO) -> np.ndarray:
    """Zemine göre parlaklık normalizasyonu: zeminin medyan V'si ``target_v`` olacak şekilde ölçekler.

    Beyaz dengesinin parlaklık karşılığıdır. Gray-world kazançları kanal ortalamalarının
    oranıdır, bu yüzden ışığın rengini düzeltir ama şiddetini düzeltmez. Burada aynı referans
    (doygunluğu düşük zemin pikselleri, ``S < s_max``) parlaklık için kullanılır: üç kanal aynı
    katsayıyla çarpılır, ton ve doygunluk değişmez. Işık şiddeti k ile değişirse zeminin V'si
    de k ile değişir ve katsayı bunu geri alır (zemin 255'e kırpılmadıkça). Ortalama yerine
    medyan: zemindeki gölge ve maskeye girmeyen birkaç düşük doygunluklu muz pikseli
    referansı az etkiler.

    Zemin piksellerinin oranı ``min_ratio``'dan azsa ya da zeminin medyan V'si 0 ise görüntü
    değiştirilmeden döndürülür.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    background = hsv[..., 1] < s_max
    if background.mean() < min_ratio:
        return image.copy()
    reference = float(np.median(hsv[..., 2][background]))
    if reference <= 0:
        return image.copy()
    scaled = image.astype(np.float32) * np.float32(target_v / reference)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def clahe_lightness(image: np.ndarray,
                    clip_limit: float = config.CLAHE_CLIP_LIMIT,
                    tile_grid: tuple[int, int] = config.CLAHE_TILE_GRID) -> np.ndarray:
    """Lab uzayında yalnızca L (açıklık) kanalına CLAHE uygular.

    CLAHE, kontrastı görüntünün parçalarında (tile) ayrı ayrı dengeler; ``clip_limit``
    histogram tepelerini kırparak gürültünün aşırı güçlenmesini önler (Zuiderveld, 1994).
    Yalnızca L değiştiği için renk bilgisi (a*, b*) korunur; RGB kanallarına ayrı ayrı
    uygulamak ise renk tonunu kaydırırdı.
    """
    lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab = cv2.merge((clahe.apply(lightness), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_steps(image: np.ndarray,
                     exposure_norm: bool | None = None) -> dict[str, np.ndarray]:
    """Ön işleme adımlarını sırayla uygular ve her adımın çıktısını döndürür.

    Anahtarlar sırasıyla: ``original``, ``resized``, ``median``, ``gray_world``, ``exposure``,
    ``clahe``. ``config.USE_GRAY_WORLD`` / ``config.USE_CLAHE`` kapalıysa ilgili adım atlanır
    ve anahtarı olmaz. ``exposure`` (zemine göre parlaklık normalizasyonu) ``exposure_norm``
    ile seçilir; ``None`` ise ``config.USE_EXPOSURE_NORM`` (varsayılan kapalı). Son değer, ön
    işlenmiş görüntüdür.
    """
    _check_bgr(image)
    if exposure_norm is None:
        exposure_norm = config.USE_EXPOSURE_NORM
    steps = {"original": image.copy()}
    steps["resized"] = resize_long_side(image)
    steps["median"] = median_denoise(steps["resized"])
    current = steps["median"]
    if config.USE_GRAY_WORLD:
        current = steps["gray_world"] = gray_world(current)
    if exposure_norm:
        current = steps["exposure"] = normalize_exposure(current)
    if config.USE_CLAHE:
        current = steps["clahe"] = clahe_lightness(current)
    return steps


def preprocess(image: np.ndarray, exposure_norm: bool | None = None) -> np.ndarray:
    """Görüntüye tüm ön işleme zincirini uygular (bkz. ``preprocess_steps``)."""
    return list(preprocess_steps(image, exposure_norm).values())[-1]
