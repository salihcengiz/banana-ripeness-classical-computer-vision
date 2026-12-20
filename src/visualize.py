"""Rapor için pipeline ara aşama figürleri (ön işleme, segmentasyon, leke haritası).

İki kullanım:

- ``--image``: tek bir görüntünün bütün ara aşamaları (ön işleme, segmentasyon adımları, leke
  haritası) → ``--out`` klasörüne.
- ``--report``: raporun şekilleri. Örnek görüntüler elle değil, kuralla ve **yalnız train**
  görüntülerinden seçilir (``pick_examples``); seçilen adlar figür başlığında yazar. Ardından
  sonuç figürleri (``config.REPORT_FIGURES``) ``report/figures/``'a kopyalanır, çünkü
  ``results/`` git'e girmez.

Figürler yalnızca gösterim içindir: hiçbir eşik veya sonuç buradan seçilmez.

Kullanım::

    python -m src.visualize --image data/raw/Ripe/Ripe_1.jpg --out results/figures/
    python -m src.visualize --report
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from src import config
from src.features import spot_mask
from src.io_utils import load_split, read_image
from src.preprocess import clahe_lightness, preprocess, preprocess_steps
from src.segment import segment_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPOT_COLOR = (255, 0, 255)                 # BGR macenta: leke pikselleri
LEAK_COLOR = (0, 0, 255)                   # BGR kırmızı: bir kuralın eklediği pikseller


def _rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _outline(image: np.ndarray, mask: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    out = image.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def _difference(image: np.ndarray, base: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """``extra`` maskesinin ``base``'e eklediği pikseller kırmızı; maske dışı karartılmış."""
    out = image.copy()
    union = (base > 0) | (extra > 0)
    out[~union] = (out[~union] * 0.35).astype(np.uint8)
    out[(extra > 0) & (base == 0)] = LEAK_COLOR
    return out


def _spot_view(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Leke pikselleri macenta, maske dışı karartılmış; ikinci değer leke oranı."""
    spots = spot_mask(image, mask)
    out = image.copy()
    out[mask == 0] = (out[mask == 0] * 0.35).astype(np.uint8)
    out[spots] = SPOT_COLOR
    area = int((mask > 0).sum())
    return out, (int(spots.sum()) / area if area else 0.0)


def _background_spread(image: np.ndarray) -> float:
    """Zeminin (S < WB_BG_S_MAX) kanal ortalamaları arasındaki en büyük fark (renk kayması)."""
    background = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1] < config.WB_BG_S_MAX
    if background.mean() < config.WB_BG_MIN_RATIO:
        return 0.0
    means = image[background].mean(axis=0)
    return float(means.max() - means.min())


def _grid(panels: list[list[tuple[np.ndarray, str]]], title: str, path: Path,
          size: float = 2.4) -> None:
    rows, cols = len(panels), max(len(r) for r in panels)
    # Satır başına iki satırlık başlık için ek yükseklik (başlıklar üstteki görüntüyle çakışmasın)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, (size + 0.6) * rows + 0.4),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, row in enumerate(panels):
        for c, (image, name) in enumerate(row):
            ax = axes[r, c]
            ax.imshow(image, cmap=None if image.ndim == 3 else "gray")
            ax.set_title(name, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(h_pad=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figürler
# ---------------------------------------------------------------------------

def preprocessing_figure(wb_image: np.ndarray, wb_name: str, clahe_image: np.ndarray,
                         clahe_name: str, path: Path) -> None:
    """Üst satır: orijinal → median → zemin referanslı beyaz dengesi (zemin renk farkıyla).
    Alt satır: CLAHE'siz ve CLAHE'li ön işleme; CLAHE'nin maskeye soktuğu gölge kırmızı."""
    steps = preprocess_steps(wb_image, exposure_norm=False)
    top = [(_rgb(steps["original"]), f"original\nbackground colour cast {_background_spread(steps['median']):.1f}"),
           (_rgb(steps["median"]), "median 3×3"),
           (_rgb(steps["gray_world"]),
            f"white balance\nbackground colour cast {_background_spread(steps['gray_world']):.1f}")]
    plain = preprocess(clahe_image, exposure_norm=False)       # son zincir (CLAHE kapalı)
    with_clahe = clahe_lightness(plain)
    mask_plain = segment_steps(plain)["mask"]
    mask_clahe = segment_steps(with_clahe)["mask"]
    grow = (mask_clahe > 0).sum() / max((mask_plain > 0).sum(), 1) - 1
    bottom = [(_rgb(_outline(plain, mask_plain)), "without CLAHE (final) + mask"),
              (_rgb(with_clahe), "with CLAHE"),
              (_rgb(_difference(with_clahe, mask_plain, mask_clahe)),
               f"mask added by CLAHE (red)\narea +{100 * grow:.0f}%")]
    _grid([top, bottom], f"Preprocessing — top: {wb_name}, bottom: {clahe_name} (train)", path, size=2.8)


def segmentation_figure(image: np.ndarray, name: str, dark_image: np.ndarray, dark_name: str,
                        path: Path) -> None:
    """Üst satır: segmentasyon adımları. Alt satır: yalnız renk kuralı ile koyu piksel koşulu
    eklenmiş kural; koyu piksel koşulunun eklediği siyahlaşmış bölgeler kırmızı."""
    processed = preprocess(image, exposure_norm=False)
    s = segment_steps(processed)
    top = [(_rgb(processed), "preprocessed"), (s["s_otsu"], "S, Otsu"), (s["hue"], "hue range"),
           (s["color"], "colour = S AND hue"), (s["dark"], f"dark: V < {config.DARK_V_MAX}"),
           (s["closed"], "OR + opening + closing"), (s["mask"], "largest component\n+ hole filling")]
    processed_dark = preprocess(dark_image, exposure_norm=False)
    color_only = segment_steps(processed_dark, dark_v_max=None)["mask"]
    full = segment_steps(processed_dark)["mask"]
    grow = (full > 0).sum() / max((color_only > 0).sum(), 1) - 1
    bottom = [(_rgb(processed_dark), "preprocessed"),
              (_rgb(_outline(processed_dark, color_only)), "colour rule only"),
              (_rgb(_outline(processed_dark, full)), "colour OR dark (final rule)"),
              (_rgb(_difference(processed_dark, color_only, full)),
               f"added by dark condition (red)\narea +{100 * grow:.0f}%")]
    _grid([top, bottom], f"Segmentation — top: {name}, bottom: {dark_name} (train)", path, size=2.2)


def class_examples_figure(examples: dict[str, tuple[np.ndarray, str]], path: Path) -> None:
    """Veri seti figürü: sınıf başına bir ham (işlenmemiş) train görüntüsü, olgunluk sırasıyla."""
    row = [(_rgb(examples[label][0]), f"{label}\n{examples[label][1]}")
           for label in config.CLASSES if label in examples]
    _grid([row], "Class examples — training image with mean hue closest to the class median",
          path, size=2.2)


def pick_misclassified(predictions: pd.DataFrame, column: str = "main") -> list[pd.Series]:
    """Hata türü başına (config.MISCLASSIFIED_EXAMPLE_TYPES) temsili test hataları: dosya
    numarası sırasında eşit aralıklı seçilir (kural; gözle seçim yok). Yalnız kayıtlı tahminler
    okunur, test yeniden çalıştırılmaz."""
    rows = predictions.assign(number=predictions["path"].str.extract(r"_(\d+)\.")[0].astype(int))
    picks = []
    for true, predicted, n in config.MISCLASSIFIED_EXAMPLE_TYPES:
        wrong = rows[(rows["label"] == true) & (rows[column] == predicted)].sort_values("number")
        if wrong.empty:
            continue
        positions = np.unique(np.linspace(0, len(wrong) - 1, min(n, len(wrong))).round().astype(int))
        picks += [wrong.iloc[i] for i in positions]
    return picks


def misclassified_examples_figure(picks: list[pd.Series], raw_dir: Path, path: Path,
                                  cols: int = 4) -> None:
    """Hata analizi figürü: seçilen test hataları, başlıkta dosya adı ve gerçek → tahmin."""
    panels = [(_rgb(read_image(raw_dir / row["path"])),
               f"{Path(row['path']).stem}\n{row['label']} → {row['main']}") for row in picks]
    _grid([panels[i:i + cols] for i in range(0, len(panels), cols)],
          "Misclassified test images (main model) — true → predicted", path, size=1.9)


def spot_maps_figure(examples: dict[str, tuple[np.ndarray, str]], path: Path) -> None:
    """Sınıf başına bir örnek: maske sınırı ve leke haritası (macenta) ile leke oranı."""
    top, bottom = [], []
    for label in config.CLASSES:
        if label not in examples:
            continue
        image, name = examples[label]
        processed = preprocess(image, exposure_norm=False)
        mask = segment_steps(processed)["mask"]
        view, ratio = _spot_view(processed, mask)
        top.append((_rgb(_outline(processed, mask)), f"{label}\n{name}"))
        bottom.append((_rgb(view), f"spot ratio {ratio:.2f}"))
    _grid([top, bottom], "Brown spot maps — training image with the median spot ratio of each class",
          path, size=2.6)


def image_figures(image: np.ndarray, name: str, out: Path) -> list[Path]:
    """Tek görüntünün ara aşamaları: ön işleme, segmentasyon, leke haritası."""
    stem = Path(name).stem
    paths = [out / f"{stem}_preprocess.png", out / f"{stem}_segmentation.png",
             out / f"{stem}_spots.png"]
    preprocessing_figure(image, name, image, name, paths[0])
    segmentation_figure(image, name, image, name, paths[1])
    processed = preprocess(image, exposure_norm=False)
    mask = segment_steps(processed)["mask"]
    view, ratio = _spot_view(processed, mask)
    _grid([[(_rgb(_outline(processed, mask)), "maske"), (_rgb(view), f"leke oranı {ratio:.2f}")]],
          name, paths[2], size=3.0)
    return paths


# ---------------------------------------------------------------------------
# Örnek seçimi ve rapor figürleri
# ---------------------------------------------------------------------------

def pick_examples(index: pd.DataFrame, raw_dir: Path, features: pd.DataFrame | None = None
                  ) -> dict[str, str]:
    """Rapor figürlerinin örnekleri, yalnız train görüntülerinden ve kuralla.

    - ``wb``: beyaz dengesinden önce zemin renk farkı en büyük görüntü (etkisi en görünür).
    - ``clahe``: CLAHE açıkken maskesi en çok büyüyen ``ripe`` görüntü (3.1'deki gölge sızıntısı).
    - ``dark``: koyu piksel koşulunun maskeyi en çok büyüttüğü ``overripe`` görüntü (3.3).
    - ``segment``: ``semi_ripe`` sınıfında maske alanı medyana en yakın görüntü (tipik örnek).
    - ``spot_<sınıf>``: leke oranı sınıf medyanına en yakın görüntü (``features`` verilirse).
    - ``class_<sınıf>``: ortalama tonu (``hsv_h_mean``) sınıf medyanına en yakın görüntü
      (veri seti figürü; sınıfın tipik rengini gösterir; ``features``'ta sütun varsa).
    """
    train = index[index["split"] == "train"]
    wb, clahe, dark, area = {}, {}, {}, {}
    for row in train.itertuples():
        steps = preprocess_steps(read_image(raw_dir / row.path), exposure_norm=False)
        wb[row.path] = _background_spread(steps["median"])
        processed = list(steps.values())[-1]                  # = preprocess(...)
        mask = segment_steps(processed)["mask"]
        n = max(int((mask > 0).sum()), 1)
        if row.label == "ripe":
            clahe[row.path] = int((segment_steps(clahe_lightness(processed))["mask"] > 0).sum()) / n
        if row.label == "overripe":
            dark[row.path] = n / max(int((segment_steps(processed, dark_v_max=None)["mask"] > 0)
                                         .sum()), 1)
        if row.label == "semi_ripe":
            area[row.path] = n
    picks = {"wb": max(wb, key=wb.get), "clahe": max(clahe, key=clahe.get),
             "dark": max(dark, key=dark.get)}
    median_area = float(np.median(list(area.values())))
    picks["segment"] = min(area, key=lambda p: abs(area[p] - median_area))
    if features is not None:
        table = features[features["split"] == "train"]
        for label, rows in table.groupby("label"):
            target = rows["spot_ratio"].median()
            picks[f"spot_{label}"] = rows.loc[(rows["spot_ratio"] - target).abs().idxmin(), "path"]
            if "hsv_h_mean" in rows:
                hue = rows["hsv_h_mean"]
                picks[f"class_{label}"] = rows.loc[(hue - hue.median()).abs().idxmin(), "path"]
    return picks


def collect_report_figures(destination: Path = config.REPORT_FIGURES_DIR) -> list[str]:
    """``config.REPORT_FIGURES``'ı ``destination``'a kopyalar; bulunamayanların listesini döndürür."""
    destination.mkdir(parents=True, exist_ok=True)
    missing = []
    for relative in config.REPORT_FIGURES:
        source = config.ROOT_DIR / relative
        if source.is_file():
            shutil.copy2(source, destination / source.name)
        else:
            missing.append(relative)
    return missing


def test_figures(test_dir: Path, out: Path) -> list[Path]:
    """Son test figürlerini kayıtlı tablolardan yeniden çizer (İngilizce metinle); test yeniden
    çalıştırılmaz, results/test/ değişmez."""
    from src.baseline import plot_confusion
    from src.evaluate import confusion_title, plot_robustness
    written = []
    for column in ("main", "baseline"):
        csv = test_dir / f"confusion_{column}.csv"
        if csv.is_file():
            matrix = pd.read_csv(csv, index_col=0).loc[list(config.CLASSES), list(config.CLASSES)]
            path = out / f"confusion_{column}.png"
            plot_confusion(matrix.to_numpy(), confusion_title(column, int(matrix.to_numpy().sum())), path)
            written.append(path)
    csv = test_dir / "test_robustness.csv"
    if csv.is_file():
        plot_robustness(pd.read_csv(csv), out / "test_robustness.png")
        written.append(out / "test_robustness.png")
    return written


def report_figures(raw_dir: Path, features_csv: Path, out: Path = config.REPORT_FIGURES_DIR
                   ) -> dict[str, str]:
    """Raporun pipeline figürlerini üretir ve sonuç figürlerini toplar; seçilen örnekleri döndürür."""
    index = load_split()
    features = pd.read_csv(features_csv) if Path(features_csv).is_file() else None
    picks = pick_examples(index, raw_dir, features)
    name = lambda key: Path(picks[key]).stem
    load = lambda key: read_image(raw_dir / picks[key])
    preprocessing_figure(load("wb"), name("wb"), load("clahe"), name("clahe"),
                         out / "pipeline_preprocess.png")
    segmentation_figure(load("segment"), name("segment"), load("dark"), name("dark"),
                        out / "pipeline_segmentation.png")
    spots = {key.removeprefix("spot_"): (load(key), name(key)) for key in picks if key.startswith("spot_")}
    if spots:
        spot_maps_figure(spots, out / "spot_maps.png")
    classes = {key.removeprefix("class_"): (load(key), name(key)) for key in picks
               if key.startswith("class_")}
    if classes:
        class_examples_figure(classes, out / "dataset_examples.png")
    predictions_csv = config.TEST_DIR / "test_predictions.csv"
    if predictions_csv.is_file():
        misclassified_examples_figure(pick_misclassified(pd.read_csv(predictions_csv)), raw_dir,
                                      out / "misclassified_examples.png")
    test_figures(config.TEST_DIR, out)
    missing = collect_report_figures(out)
    if missing:
        print("Bulunamayan sonuç figürleri (önce ilgili betikleri çalıştırın):", *missing, sep="\n  ")
    return picks


def main(argv: list[str] | None = None) -> None:
    """Komut satırı: tek görüntü figürleri ya da rapor figürleri."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, help="tek görüntünün ara aşamaları")
    parser.add_argument("--out", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--report", action="store_true",
                        help="rapor figürleri → report/figures/ (örnekler yalnız train'den)")
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR)
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    args = parser.parse_args(argv)
    if not args.image and not args.report:
        parser.error("--image veya --report gerekli")
    if args.image:
        for path in image_figures(read_image(args.image), args.image.name, args.out):
            print(f"Yazıldı: {path}")
    if args.report:
        picks = report_figures(args.raw, args.features)
        print("Seçilen örnekler (train):")
        for key, path in picks.items():
            print(f"  {key:16s} {path}")
        print(f"Yazıldı: {config.REPORT_FIGURES_DIR}/")


if __name__ == "__main__":
    main()
