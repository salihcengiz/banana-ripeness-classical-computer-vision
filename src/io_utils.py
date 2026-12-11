"""Görüntü okuma/yazma ve veri setini sınıf klasörlerinden listeleme.

Görüntüler OpenCV ile BGR olarak okunur. Klasör adları ``config.CLASS_MAP``
üzerinden proje sınıflarına eşlenir; ``None`` eşlenen klasörler ve
``config.EXCLUDED_FILES`` içindeki dosyalar atlanır. Uzantı kontrolü büyük/küçük harfe
duyarsızdır (``.jpg``, ``.JPG``, ``.jpeg``).

Her görüntüye bir ``group_id`` verilir: küçültülmüş görüntüler arası RMSE'si
``NEAR_DUP_RMSE_MAX`` altında kalan yakın kopyalar aynı gruptadır (veri sızıntısı önlemi).

Veri seti özeti ve ``dataset_index.csv`` için: ``python -m src.io_utils``
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from src import config


def read_image(path: str | Path) -> np.ndarray:
    """Görüntüyü BGR, uint8 (yükseklik, genişlik, 3) dizisi olarak okur.

    ``cv2.imread`` Windows'ta Türkçe karakterli yolları açamaz ve hata yerine ``None``
    döndürür; bu yüzden baytlar ayrı okunur ve sorun açık bir hatayla bildirilir.
    """
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Görüntü okunamadı (bozuk veya desteklenmeyen dosya): {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Görüntüyü uzantısına göre kodlayıp yazar; eksik klasörleri oluşturur."""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Görüntü yazılamadı: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def list_images(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Kullanılacak görüntüleri listeler: ``path`` (raw_dir'e göre) ve ``label``.

    Sıra her çalıştırmada aynıdır (sınıf sırası, sonra dosya adı); böylece aynı seed
    aynı train/test ayrımını verir.
    """
    rows = []
    for folder, label in config.CLASS_MAP.items():
        if label is None:
            continue
        if not (raw_dir / folder).is_dir():
            raise FileNotFoundError(f"Sınıf klasörü yok: {raw_dir / folder} (bkz. data/README.md)")
        for file in sorted((raw_dir / folder).iterdir(), key=lambda p: p.name):
            name = f"{folder}/{file.name}"
            if file.suffix.lower() in config.IMAGE_EXTENSIONS and name not in config.EXCLUDED_FILES:
                rows.append((name, label))
    if not rows:
        raise FileNotFoundError(f"{raw_dir} altında görüntü yok (bkz. data/README.md)")
    return pd.DataFrame(rows, columns=["path", "label"])


def near_duplicate_groups(images: list[np.ndarray]) -> np.ndarray:
    """Her görüntüye grup numarası verir; yakın kopyalar aynı numarayı alır.

    Görüntüler küçültülüp piksel piksel karşılaştırılır (RMSE): küçültme, JPEG gürültüsü
    gibi ince farkları siler. Eşiğin altındaki çiftler birer bağlantı sayılır ve bağlı
    bileşenler grup olur (A~B ve B~C ise üçü aynı gruptadır).
    """
    size = (config.NEAR_DUP_THUMB_SIZE, config.NEAR_DUP_THUMB_SIZE)
    thumbs = np.stack([
        cv2.resize(image, size, interpolation=cv2.INTER_AREA).ravel() for image in images
    ]).astype(np.float64)
    # ||a-b||² = ||a||² + ||b||² - 2a·b : tüm çiftler tek matris çarpımıyla
    norms = (thumbs ** 2).sum(axis=1)
    squared = norms[:, None] + norms[None, :] - 2 * thumbs @ thumbs.T
    rmse = np.sqrt(np.maximum(squared, 0) / thumbs.shape[1])
    return connected_components(rmse < config.NEAR_DUP_RMSE_MAX, directed=False)[1]


def load_dataset_index(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Veri setinin tam listesi: ``path``, ``label``, ``group_id``."""
    index = list_images(raw_dir)
    index["group_id"] = near_duplicate_groups([read_image(raw_dir / p) for p in index["path"]])
    return index


def main() -> None:
    """Listeyi ``data/processed/dataset_index.csv``'ye yazar ve özetini basar."""
    index = load_dataset_index()
    out = config.PROCESSED_DIR / "dataset_index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False)

    sizes = index.groupby("group_id").size()
    print(index["label"].value_counts(sort=False).to_string())
    print(f"Toplam: {len(index)} görüntü, {len(sizes)} grup")
    print(f"Yakın kopya: {(sizes > 1).sum()} grup, {sizes[sizes > 1].sum()} görüntü")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
