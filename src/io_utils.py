"""Görüntü okuma/yazma, veri setini listeleme, çekim grupları ve sabit train/test ayrımı.

Görüntüler OpenCV ile BGR olarak okunur. Klasör adları ``config.CLASS_MAP``
üzerinden proje sınıflarına eşlenir; ``None`` eşlenen klasörler ve
``config.EXCLUDED_FILES`` içindeki dosyalar atlanır. Uzantı kontrolü büyük/küçük harfe
duyarsızdır (``.jpg``, ``.JPG``, ``.jpeg``).

Gruplar (veri sızıntısı önlemi, history.txt [38]):

- ``dup_group``: küçültülmüş görüntüler arası RMSE'si ``NEAR_DUP_RMSE_MAX`` altında kalan yakın
  kopyalar. Yalnız bilgi ve kontrol içindir.
- ``group_id`` (S1) ve ``group_s2`` (S2): ``splits/sessions.csv``'deki elle işaretlenmiş çekim
  aralıklarından. Veri setinde aynı muzun aynı gün 4–6 yönden çekildiği *gün setleri* (``set``)
  ve aynı zemin/ışıkta birkaç muzun dönüşümlü çekildiği *çekim bölümleri* (``run``) vardır.
  S1'de her set ve her run bir gruptur; S2'de art arda gelen ``S2_MERGE_SETS`` set
  birleştirilir. Ayrım ve CV bu gruplarla yapılır; ``dup_group`` her zaman bir S1 grubunun
  içinde kalır (kontrol edilir).

Train/test ayrımı bir kez üretilip ``splits/split.csv``'de sabitlenir (``make_split``,
``load_split``). Test seti bütün S2 gruplarından kurulur, böylece ne S1 ne S2 grubu bölünür.

Veri seti özeti ve ``dataset_index.csv`` için: ``python -m src.io_utils``
Ayrımı üretmek için (yalnızca bir kez): ``python -m src.io_utils --make-split``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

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


def file_number(path: str) -> int:
    """Dosya adındaki sıra numarası (ör. ``Ripe/Ripe_157.JPG`` → 157)."""
    stem = Path(path).stem
    number = stem.rsplit("_", 1)[-1]
    if not number.isdigit():
        raise ValueError(f"Dosya adında sıra numarası yok: {path}")
    return int(number)


def load_sessions(path: Path = config.SESSIONS_CSV) -> pd.DataFrame:
    """Elle işaretlenmiş çekim aralıkları: ``label``, ``start``, ``end``, ``kind`` (set/run).

    Aralıklar aynı sınıfta çakışmamalı ve ``start <= end`` olmalıdır; aksi hâlde hata verir.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Çekim aralıkları dosyası yok: {path}")
    sessions = pd.read_csv(path)
    if not set(sessions["kind"]) <= {"set", "run"}:
        raise ValueError(f"Bilinmeyen kind: {set(sessions['kind']) - {'set', 'run'}}")
    if (sessions["start"] > sessions["end"]).any():
        raise ValueError("start > end olan aralık var")
    for label, rows in sessions.sort_values("start").groupby("label"):
        if (rows["start"].to_numpy()[1:] <= rows["end"].to_numpy()[:-1]).any():
            raise ValueError(f"{label}: çakışan aralıklar var")
    return sessions


def session_groups(index: pd.DataFrame, sessions: pd.DataFrame,
                   merge_sets: int = 1) -> pd.Series:
    """Her görüntünün çekim grubu adı (ör. ``ripe_run15``, ``unripe_set11``).

    Görüntü, kendi sınıfında dosya numarasını içeren aralığa atanır. ``merge_sets > 1`` ise
    aynı sınıfta art arda gelen ``merge_sets`` set tek grup olur (S2); run'lar hep tek gruptur.
    Hiçbir aralığa düşmeyen görüntü varsa hata verir (işaretleme eksik olmasın).
    """
    names: dict[tuple[str, int], str] = {}
    for label, rows in sessions.sort_values("start").groupby("label"):
        set_rank = 0
        for start, end, kind in rows[["start", "end", "kind"]].itertuples(index=False):
            if kind == "run":
                name = f"{label}_run{start}"
            else:
                name = f"{label}_set{start}" if merge_sets == 1 else \
                    f"{label}_block{set_rank // merge_sets}"
                set_rank += 1
            for number in range(start, end + 1):
                names[(label, number)] = name
    keys = [(label, file_number(p)) for p, label in zip(index["path"], index["label"])]
    missing = [p for p, k in zip(index["path"], keys) if k not in names]
    if missing:
        raise ValueError(f"{len(missing)} görüntü hiçbir çekim aralığında değil: {missing[:5]}")
    return pd.Series([names[k] for k in keys], index=index.index)


def _as_ids(names: pd.Series) -> pd.Series:
    """Grup adlarını sıralı tam sayılara çevirir (aynı ad → aynı numara, sıra sabit)."""
    return pd.Series(pd.factorize(names, sort=True)[0], index=names.index)


def merge_linked_groups(groups: pd.Series, dup_group: pd.Series) -> pd.Series:
    """Yakın kopyayla bağlı çekim gruplarını birleştirir.

    İki çekim grubunda piksel piksel neredeyse aynı birer kare varsa, gruplar aynı muzları
    içeriyor demektir (veri setinde bazı fotoğraflar rötuşlanıp başka bir bölümde tekrar
    kullanılmış, ör. Ripe_140 / Ripe_196). Bağlantılar zincirlenir (bağlı bileşenler); birleşen
    grubun adı, içerdiği grup adlarının ``+`` ile birleşimidir.
    """
    names = sorted(groups.unique())
    position = {name: i for i, name in enumerate(names)}
    links = np.eye(len(names), dtype=bool)
    for members in groups.groupby(dup_group).unique():
        ids = [position[m] for m in members]
        links[np.ix_(ids, ids)] = True
    _, component = connected_components(links, directed=False)
    merged = {name: "+".join(n for n, c in zip(names, component) if c == component[position[name]])
              for name in names}
    return groups.map(merged)


def load_dataset_index(raw_dir: Path = config.RAW_DIR,
                       sessions_csv: Path = config.SESSIONS_CSV) -> pd.DataFrame:
    """Veri setinin tam listesi: ``path``, ``label``, ``dup_group``, ``group_id``, ``group_s2``.

    ``group_id`` (S1) ve ``group_s2`` (S2) çekim aralıklarından hesaplanır; yakın kopyayla
    bağlı çekim grupları birleştirilir (``merge_linked_groups``). Böylece bir yakın kopya
    grubu hiçbir zaman iki çekim grubuna bölünmez.
    """
    index = list_images(raw_dir)
    index["dup_group"] = near_duplicate_groups([read_image(raw_dir / p) for p in index["path"]])
    sessions = load_sessions(sessions_csv)
    s1 = merge_linked_groups(session_groups(index, sessions), index["dup_group"])
    s2 = merge_linked_groups(session_groups(index, sessions, merge_sets=config.S2_MERGE_SETS),
                             index["dup_group"])
    index["group_name"], index["group_id"], index["group_s2"] = s1, _as_ids(s1), _as_ids(s2)
    return index


def make_split(index: pd.DataFrame) -> pd.Series:
    """Çekim gruplarına göre train/test ayrımı (``train`` / ``test``).

    Test seti her sınıf için bütün ``group_s2`` gruplarından kurulur (S2, S1'den kaba
    olduğu için ikisi de bölünmez). Kural: toplamı sınıfın ``TEST_SIZE`` oranına
    ``±TEST_TOLERANCE`` görüntü yakın ve en az ``TEST_MIN_GROUPS`` gruptan oluşan grup
    kombinasyonları rastgele sıralamaların önekleriyle aranır, adaylar arasından ``SEED`` ile
    rastgele biri seçilir. Kural yalnız grup boyutlarına bakar, hiçbir skora bakmaz. Düz
    ``StratifiedGroupKFold`` büyük gruplarda bir sınıfın testini tek bölüme bırakıyordu.
    """
    rng = np.random.default_rng(config.SEED)
    test_groups: list[int] = []
    for label in config.CLASSES:
        sizes = index.loc[index["label"] == label, "group_s2"].value_counts().sort_index()
        target = config.TEST_SIZE * sizes.sum()
        candidates: set[tuple[int, ...]] = set()
        for _ in range(config.TEST_SEARCH_ITER):
            total, chosen = 0, []
            for group in rng.permutation(sizes.index.to_numpy()):
                chosen.append(int(group))
                total += int(sizes[group])
                if total > target + config.TEST_TOLERANCE:
                    break
                if abs(total - target) <= config.TEST_TOLERANCE and len(chosen) >= config.TEST_MIN_GROUPS:
                    candidates.add(tuple(sorted(chosen)))
        if not candidates:
            raise RuntimeError(f"{label}: test kuralını sağlayan grup kombinasyonu bulunamadı")
        ordered = sorted(candidates)
        test_groups += list(ordered[rng.integers(len(ordered))])
    return pd.Series(np.where(index["group_s2"].isin(test_groups), "test", "train"),
                     index=index.index, name="split")


def group_kfold() -> StratifiedGroupKFold:
    """Train içindeki çapraz doğrulamanın kat üreticisi (bütün yöntemlerde aynı).

    Gruplu ve stratified, ``CV_FOLDS`` kat, ``SEED`` ile karıştırılmış. Baseline, ML
    modelleri ve renk uzayı deneyi bu fonksiyonu kullanır; aynı train tablosunda aynı katları
    üretir, böylece CV skorları doğrudan karşılaştırılabilir.
    """
    return StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)


def load_split(path: Path = config.SPLIT_CSV) -> pd.DataFrame:
    """Sabitlenmiş ayrımı okur: ``config.META_COLUMNS`` (path, label, group_id, group_s2, split).

    Ayrım bir kez üretilip git'e eklenmiştir; kod onu yeniden hesaplamaz, bu dosyayı kullanır.
    Bütün eşik ayarı, model seçimi ve çapraz doğrulama yalnızca ``train`` satırlarında yapılır.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Ayrım dosyası yok: {path} (python -m src.io_utils --make-split)")
    return pd.read_csv(path)


def main() -> None:
    """Listeyi ``data/processed/dataset_index.csv``'ye yazar ve özetini basar.

    ``--make-split`` ile ayrıca ``splits/split.csv`` üretilir. Bu dosya git'te olduğu için
    varsa üzerine yazılmaz (``--force`` gerekir): ayrım değişirse önceki sonuçlar
    karşılaştırılamaz olur.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--make-split", action="store_true", help="splits/split.csv üret")
    parser.add_argument("--force", action="store_true", help="var olan ayrımın üzerine yaz")
    args = parser.parse_args()

    index = load_dataset_index()
    out = config.PROCESSED_DIR / "dataset_index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False)

    dups = index.groupby("dup_group").size()
    print(index["label"].value_counts(sort=False).to_string())
    print(f"Toplam: {len(index)} görüntü; yakın kopya: {(dups > 1).sum()} grup, "
          f"{dups[dups > 1].sum()} görüntü")
    print("Sınıf başına çekim grubu (S1 / S2):")
    print(index.groupby("label")[["group_id", "group_s2"]].nunique().to_string())
    print(f"Yazıldı: {out}")

    if args.make_split:
        if config.SPLIT_CSV.exists() and not args.force:
            raise SystemExit(f"{config.SPLIT_CSV} zaten var; değiştirmek için --force")
        index["split"] = make_split(index)
        config.SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
        index[list(config.META_COLUMNS)].to_csv(config.SPLIT_CSV, index=False)
        print(pd.crosstab(index["label"], index["split"], margins=True).to_string())
        print("Test'teki S2 grubu sayısı:",
              index[index["split"] == "test"].groupby("label")["group_s2"].nunique().to_dict())
        print(f"Yazıldı: {config.SPLIT_CSV}")


if __name__ == "__main__":
    main()
