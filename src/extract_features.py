"""Tüm veri seti için ön işleme → segmentasyon → öznitelik çıkarma.

Görüntü listesi ve etiketler sabitlenmiş ayrım dosyasından (``splits/split.csv``) okunur;
böylece ``path``, ``label``, ``group_id`` ve ``split`` her yerde aynıdır. ``data/raw``'daki
dosyalar bu listeyle birebir eşleşmezse betik durur (eski bir ayrımla sessizce çalışmasın).

Çıktı: ``data/features/features.csv``. Her satır bir görüntüdür; sütunlar önce
``config.META_COLUMNS``, sonra ``features.extract_all``'ın sırasıyla öznitelikler
(rgb_/hsv_/lab_/spot_/ratio_/glcm_/lbp_/shape_). İsteğe bağlı olarak ``results/masks/``
altına kalite kontrolü için örnek maske görselleri yazılır.

Kullanım::

    python -m src.extract_features --data data/raw --out data/features/features.csv --save-masks 20
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.features import extract_all
from src.io_utils import list_images, load_split, read_image, write_image
from src.preprocess import preprocess
from src.segment import banana_mask


def brightness_csv(factor: float, mask_from_original: bool = False,
                   exposure_norm: bool = False) -> Path:
    """Parlaklığı değiştirilmiş öznitelik tablosunun yolu (ör. ``features_brightness_0.6.csv``).

    ``exposure_norm``: zemine göre parlaklık normalizasyonuyla çıkarılmış tablo
    (``features_expnorm_brightness_0.6.csv``).
    """
    stem = "features_expnorm" if exposure_norm else "features"
    suffix = "_origmask" if mask_from_original else ""
    return config.FEATURES_DIR / f"{stem}_brightness_{factor:g}{suffix}.csv"


def change_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Görüntünün bütün kanallarını ``factor`` ile çarpar (0–255'e kırpılır).

    Aydınlatma dayanıklılığı testi içindir: ışık şiddeti değişince kamera görüntüsü yaklaşık
    olarak doğrusal ölçeklenir. Ön işlemeden önce, okunan görüntüye uygulanır.
    """
    return np.clip(np.rint(image.astype(np.float32) * factor), 0, 255).astype(np.uint8)


def process_image(image: np.ndarray, brightness: float = 1.0,
                  mask_from_original: bool = False,
                  exposure_norm: bool | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Tek görüntü için Aşama 1–3: ön işleme, maske ve öznitelik sözlüğü.

    Bütün deneylerde aynı zincir kullanılır; maske HSV'de, öznitelikler maske içinden çıkar.
    ``brightness != 1`` ise görüntü önce ``change_brightness`` ile değiştirilir ve bütün zincirden
    geçer. ``mask_from_original`` ise maske değiştirilmemiş görüntüden alınır; böylece parlaklığın
    yalnız özniteliklere etkisi, segmentasyona etkisinden ayrı ölçülür. ``exposure_norm``: zemine
    göre parlaklık normalizasyonu (bkz. ``preprocess.preprocess_steps``); maske de normalize
    edilmiş görüntüden alınır.
    """
    processed = preprocess(change_brightness(image, brightness) if brightness != 1 else image,
                           exposure_norm)
    mask = banana_mask(preprocess(image, exposure_norm) if mask_from_original else processed)
    return mask, extract_all(processed, mask)


def check_index(index: pd.DataFrame, raw_dir: Path) -> None:
    """Ayrım dosyası ile ``raw_dir``'deki görüntülerin birebir aynı olduğunu doğrular.

    Fark varsa (eksik/fazla dosya, farklı etiket) açık bir hata verir. Ayrım dosyası git'te
    sabittir; veri klasörü farklıysa sonuçlar ekipteki diğer çalıştırmalarla
    karşılaştırılamaz olur.
    """
    missing = [c for c in config.META_COLUMNS if c not in index.columns]
    if missing:
        raise ValueError(f"Ayrım dosyasında sütun eksik: {missing}")
    on_disk = list_images(raw_dir).set_index("path")["label"]
    listed = index.set_index("path")["label"]
    only_disk = sorted(set(on_disk.index) - set(listed.index))
    only_split = sorted(set(listed.index) - set(on_disk.index))
    if only_disk or only_split:
        raise ValueError(f"Ayrım dosyası ile {raw_dir} eşleşmiyor. Yalnız klasörde: "
                         f"{only_disk[:5]}; yalnız ayrımda: {only_split[:5]}")
    wrong = (on_disk[listed.index] != listed).sum()
    if wrong:
        raise ValueError(f"{wrong} görüntünün etiketi ayrım dosyasındakiyle farklı")


def extract_table(index: pd.DataFrame, raw_dir: Path, progress: bool = True,
                  brightness: float = 1.0, mask_from_original: bool = False,
                  exposure_norm: bool | None = None
                  ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """``index``'teki her görüntü için öznitelik satırı; ayrıca maskeler (``path`` → maske).

    Satır sırası ``index``'in sırasıdır. Bütün satırların aynı sütunlara aynı sırada sahip
    olduğu ve hiçbir değerin NaN/sonsuz olmadığı kontrol edilir. ``brightness``,
    ``mask_from_original`` ve ``exposure_norm`` için bkz. ``process_image``.
    """
    rows, masks, columns = [], {}, None
    for path in tqdm(index["path"], desc="öznitelik", disable=not progress):
        mask, features = process_image(read_image(raw_dir / path), brightness, mask_from_original,
                                       exposure_norm)
        if columns is None:
            columns = list(features)
        elif list(features) != columns:
            raise RuntimeError(f"{path}: öznitelik sütunları diğer görüntülerden farklı")
        rows.append(list(features.values()))
        masks[path] = mask
    values = pd.DataFrame(rows, columns=columns, index=index.index)
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise RuntimeError("Öznitelik tablosunda NaN veya sonsuz değer var")
    table = pd.concat([index[list(config.META_COLUMNS)], values], axis=1)
    return table, masks


def mask_examples(index: pd.DataFrame, count: int) -> list[str]:
    """Kalite kontrolü için örnek görüntüler: yalnız train, sınıflardan eşit, sabit seed.

    Test görüntüleri seçilmez: bu görseller gözle incelenip karar verilir, test seti
    kararları etkilememeli.
    """
    train = index[index["split"] == "train"]
    per_class = -(-count // len(config.CLASSES))          # yukarı yuvarlanmış bölme
    picks = [train[train["label"] == c].sample(min(per_class, (train["label"] == c).sum()),
                                               random_state=config.SEED)["path"]
             for c in config.CLASSES]
    return list(pd.concat(picks))[:count]


def mask_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Solda orijinal, sağda maske dışı karartılmış ve sınırı çizilmiş görüntü."""
    overlay = image.copy()
    outside = mask == 0
    overlay[outside] = (overlay[outside] * 0.35).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)
    return np.hstack([image, overlay])


def main(argv: list[str] | None = None) -> None:
    """Komut satırı: öznitelik tablosunu yazar, özetini basar, isteğe bağlı örnek maskeler."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=config.RAW_DIR, help="ham görüntü klasörü")
    parser.add_argument("--out", type=Path, default=config.FEATURES_CSV, help="çıktı CSV")
    parser.add_argument("--split", type=Path, default=config.SPLIT_CSV, help="ayrım dosyası")
    parser.add_argument("--save-masks", type=int, default=0, metavar="N",
                        help="results/masks altına N örnek maske görseli yaz (yalnız train)")
    parser.add_argument("--masks-dir", type=Path, default=config.MASKS_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", help="ilerleme çubuğunu gizle")
    parser.add_argument("--brightness", type=float, default=1.0, metavar="K",
                        help="görüntüleri K ile çarp (aydınlatma testi); --out verilmezse "
                             "data/features/features_brightness_K.csv")
    parser.add_argument("--mask-from-original", action="store_true",
                        help="maskeyi değiştirilmemiş görüntüden al (yalnız --brightness ile)")
    parser.add_argument("--exposure-norm", action="store_true",
                        help="zemine göre parlaklık normalizasyonu (deney); --out verilmezse "
                             "data/features/features_expnorm[_brightness_K].csv")
    args = parser.parse_args(argv)
    if args.out == config.FEATURES_CSV:
        if args.brightness != 1:
            args.out = brightness_csv(args.brightness, args.mask_from_original, args.exposure_norm)
        elif args.exposure_norm:
            args.out = config.FEATURES_EXPNORM_CSV

    start = time.perf_counter()
    index = load_split(args.split)
    check_index(index, args.data)
    table, masks = extract_table(index, args.data, progress=not args.quiet,
                                 brightness=args.brightness,
                                 mask_from_original=args.mask_from_original,
                                 exposure_norm=args.exposure_norm or None)  # yoksa config
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    n_features = table.shape[1] - len(config.META_COLUMNS)
    empty = [p for p, m in masks.items() if not m.any()]
    print(pd.crosstab(table["label"], table["split"], margins=True).to_string())
    print(f"{len(table)} görüntü × {n_features} öznitelik, boş maske: {len(empty)} "
          f"{empty[:5] if empty else ''}, süre {time.perf_counter() - start:.0f} sn")
    print(f"Yazıldı: {args.out}")

    if args.save_masks > 0:
        examples = mask_examples(index, args.save_masks)
        for path in examples:
            name = f"{Path(path).parent.name}_{Path(path).stem}_mask.png"   # klasör + ad: benzersiz
            write_image(args.masks_dir / name, mask_overlay(read_image(args.data / path), masks[path]))
        print(f"{len(examples)} örnek maske (yalnız train): {args.masks_dir}")


if __name__ == "__main__":
    main()
