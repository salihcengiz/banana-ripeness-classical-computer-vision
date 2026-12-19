"""Demo: tek bir görüntünün bütün görüntü işleme adımları ve sonucu (sunum için).

Ders görüntü işleme ağırlıklı olduğu için demo, öznitelik vektörüne kadar her ara adımı
gösterir ve sonunda modelin kararını verir (history [61]):

1. **Ön işleme:** orijinal → median 3×3 → zemin referanslı gray-world beyaz dengesi →
   zemine göre parlaklık normalizasyonu (yalnız gösterim; ana zincirde kapalı, history [50]) ve
   beyaz dengesinin referansı olan zemin pikselleri.
2. **HSV ve eşikler:** H, S, V kanalları; S'de Otsu eşiği, ton aralığı, koyu piksel koşulu.
3. **Maske:** renk koşulu (S VE ton) → VEYA koyu → açma + kapama → en büyük bileşen + delik
   doldurma → son maske.
4. **Öznitelikler:** leke haritası (kahverengi / koyu ayrı renkte), yeşil ve sarı pikseller,
   LBP doku kodları, ton histogramı ve başlıca öznitelik değerleri.
5. **Karar:** kural tabanlı temel modelin karar yolu (eşikler yalnız train'den), ana modelin
   sınıf olasılıkları, tahmin ve uyarılar.

Zincir ``predict.py``'nin zinciridir; tahmin ve olasılıklar aynı fonksiyondan gelir. Hiçbir
eşik veya model burada seçilmez.

Kullanım::

    python -m src.demo --image data/raw/Ripe/Ripe_1.jpg
    python -m src.demo --image banana.jpg --out results/demo/ --steps --json
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from skimage.feature import local_binary_pattern

from src import config
from src.baseline import RuleBasedClassifier
from src.io_utils import read_image, write_image
from src.predict import DEFAULT_MODEL, load_model, predict_image, summary
from src.preprocess import normalize_exposure, preprocess_steps
from src.segment import segment_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEMO_DIR = config.RESULTS_DIR / "demo"
BROWN_COLOR = (255, 0, 255)                  # BGR macenta: kahverengi leke
DARK_COLOR = (224, 125, 37)                  # BGR mavi (#257de0): koyu / siyahlaşmış leke
GREEN_COLOR = (0, 170, 0)
YELLOW_COLOR = (0, 215, 255)
TEXT = "#191919"


# ---------------------------------------------------------------------------
# Hesap (dosya yazmaz)
# ---------------------------------------------------------------------------

def _background(image: np.ndarray) -> np.ndarray:
    """Beyaz dengesinin ve parlaklık normalizasyonunun referansı: S < WB_BG_S_MAX pikselleri."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1] < config.WB_BG_S_MAX


def _spread(image: np.ndarray) -> float:
    """Zeminin kanal ortalamaları arasındaki en büyük fark (renk kayması); zemin yoksa 0."""
    background = _background(image)
    if background.mean() < config.WB_BG_MIN_RATIO:
        return 0.0
    means = image[background].mean(axis=0)
    return float(means.max() - means.min())


def fit_baseline(features_csv: Path = config.FEATURES_CSV) -> RuleBasedClassifier | None:
    """Kural tabanlı model, eşikleri yalnız train satırlarından (``baseline.py`` ile aynı)."""
    if not Path(features_csv).is_file():
        return None
    table = pd.read_csv(features_csv)
    train = table[table["split"] == "train"]
    return RuleBasedClassifier().fit(train, train["label"].to_numpy())


def baseline_path(features: dict[str, float], baseline: RuleBasedClassifier) -> list[dict]:
    """Karar listesinin adımları: her kural için değer, eşik ve sağlanıp sağlanmadığı.

    İlk sağlanan kural sınıfı belirler; hiçbiri sağlanmazsa varsayılan sınıf. Döndürülen son
    satır kararın kendisidir.
    """
    steps = []
    for label, feature in baseline.rules:
        value, threshold = float(features[feature]), float(baseline.thresholds_[feature])
        hit = value >= threshold
        steps.append({"rule": f"{feature} ≥ {threshold:.3f} → {label}", "value": value,
                      "hit": hit, "label": label})
        if hit:
            return steps
    steps.append({"rule": f"hiçbiri → {baseline.default}", "value": None, "hit": True,
                  "label": baseline.default})
    return steps


def demo_steps(image: np.ndarray, bundle: dict, baseline: RuleBasedClassifier | None = None,
               all_components: bool = False) -> dict:
    """Görüntünün bütün ara adımları, öznitelikleri ve kararı (dizi ve sayı olarak).

    Tahmin ``predict.predict_image``'den gelir; ara adımlar aynı fonksiyonlarla (ön işleme,
    segmentasyon) yeniden hesaplanır ve son görüntü / maske onunkiyle aynıdır.
    """
    prediction = predict_image(image, bundle, all_components)
    pre = preprocess_steps(image, exposure_norm=False)
    processed = prediction["processed"]
    seg = segment_steps(processed, all_components=all_components)
    hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
    mask = seg["mask"] > 0

    # S'de Otsu eşiği (segment.segment_steps ile aynı kural; yalnız gösterim için)
    otsu, _ = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    s_threshold = max(float(otsu), float(config.SEG_S_MIN))

    # Zemine göre parlaklık normalizasyonu (deney; ana zincirde kapalı)
    background = _background(processed)
    reference_v = float(np.median(hsv[..., 2][background])) if background.any() else 0.0
    exposure = normalize_exposure(processed)

    # Leke türleri: son leke maskesinin koyu (V < SPOT_DARK_V_MAX) ve kahverengi kısımları
    spots = prediction["spots"]
    dark_spots = spots & (hsv[..., 2] < config.SPOT_DARK_V_MAX)
    brown_spots = spots & ~dark_spots

    # Yeşil / sarı pikseller (features.color_ratio_features ile aynı koşullar)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    reliable = mask & (sat >= config.COLOR_RATIO_S_MIN) & (val >= config.COLOR_RATIO_V_MIN)
    green = reliable & (hue >= config.GREEN_HUE_RANGE[0]) & (hue < config.GREEN_HUE_RANGE[1])
    yellow = reliable & (hue >= config.YELLOW_HUE_RANGE[0]) & (hue < config.YELLOW_HUE_RANGE[1])

    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, config.LBP_P, config.LBP_R, config.LBP_METHOD)

    features = prediction["features"]
    return {
        "prediction": prediction,
        "images": {"original": pre["original"], "median": pre["median"],
                   "white_balance": pre.get("gray_world", pre["median"]),
                   "exposure": exposure, "processed": processed},
        "hsv": hsv, "segment": seg, "mask": mask, "background": background,
        "brown_spots": brown_spots, "dark_spots": dark_spots, "green": green, "yellow": yellow,
        "lbp": lbp,
        "stats": {"spread_before": _spread(pre["median"]), "spread_after": _spread(processed),
                  "background_ratio": float(background.mean()), "s_threshold": s_threshold,
                  "reference_v": reference_v,
                  "exposure_gain": (config.EXPOSURE_TARGET_V / reference_v) if reference_v else 1.0,
                  "mask_ratio": float(mask.mean())},
        "baseline": baseline_path(features, baseline) if (baseline is not None and features) else [],
    }


# ---------------------------------------------------------------------------
# Görüntüler ve figür
# ---------------------------------------------------------------------------

def _overlay(image: np.ndarray, layers: list[tuple[np.ndarray, tuple[int, int, int]]],
             mask: np.ndarray | None = None) -> np.ndarray:
    """Maske dışı karartılmış görüntü üzerine renkli piksel katmanları."""
    out = image.copy()
    if mask is not None:
        out[~mask] = (out[~mask] * 0.3).astype(np.uint8)
    for pixels, color in layers:
        out[pixels] = color
    return out


def _outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    return out


def step_images(result: dict) -> list[tuple[str, np.ndarray, str]]:
    """Sırayla (dosya adı, BGR veya gri görüntü, başlık); figürün ve ``--steps``'in görüntüleri."""
    images, seg, stats, mask = result["images"], result["segment"], result["stats"], result["mask"]
    hsv = result["hsv"]
    hue_view = cv2.cvtColor(np.dstack([hsv[..., 0], np.full_like(hsv[..., 0], 255),
                                       np.full_like(hsv[..., 0], 255)]), cv2.COLOR_HSV2BGR)
    lbp = result["lbp"]
    lbp_view = np.where(mask, (lbp * 255 / max(lbp.max(), 1)).astype(np.uint8), 0)
    processed = images["processed"]
    return [
        ("01_original", images["original"], "1a orijinal"),
        ("02_median", images["median"], "1b median 3×3"),
        ("03_white_balance", images["white_balance"],
         f"1c beyaz dengesi\nzemin renk farkı {stats['spread_before']:.1f} → {stats['spread_after']:.1f}"),
        ("04_exposure", images["exposure"],
         f"1d parlaklık normalizasyonu (deney)\nzemin V {stats['reference_v']:.0f} → "
         f"{config.EXPOSURE_TARGET_V}; modelde kapalı"),
        ("05_background", _overlay(processed, [], result["background"]),
         f"1e zemin referansı (S < {config.WB_BG_S_MAX})\n%{100 * stats['background_ratio']:.0f}"),
        ("06_hue", hue_view, "2a H (ton, tam doygunlukta)"),
        ("07_saturation", hsv[..., 1], "2b S (doygunluk)"),
        ("08_value", hsv[..., 2], "2c V (parlaklık)"),
        ("09_s_otsu", seg["s_otsu"], f"2d S > {stats['s_threshold']:.0f} (Otsu)"),
        ("10_hue_range", seg["hue"], f"2e ton {config.BANANA_HUE_RANGE[0]}–{config.BANANA_HUE_RANGE[1]}"),
        ("11_dark", seg["dark"], f"2f koyu: V < {config.DARK_V_MAX}"),
        ("12_color", seg["color"], "3a renk = S VE ton"),
        ("13_combined", seg["combined"], "3b renk VEYA koyu"),
        ("14_morphology", seg["closed"], "3c açma + kapama"),
        ("15_mask", seg["mask"], f"3d en büyük bileşen + delik\nmuz %{100 * stats['mask_ratio']:.1f}"),
        ("16_outline", _outline(processed, mask), "3e maske sınırı"),
        ("17_spots", _overlay(processed, [(result["brown_spots"], BROWN_COLOR),
                                          (result["dark_spots"], DARK_COLOR)], mask),
         "4a leke: kahverengi (macenta)\nkoyu (mavi)"),
        ("18_green_yellow", _overlay(processed, [(result["green"], GREEN_COLOR),
                                                 (result["yellow"], YELLOW_COLOR)], mask),
         "4b yeşil ve sarı pikseller"),
        ("19_lbp", lbp_view, f"4c LBP kodları (P={config.LBP_P}, R={config.LBP_R})"),
    ]


def _feature_lines(result: dict) -> list[str]:
    features = result["prediction"]["features"]
    if not features:
        return ["öznitelik yok (muz bulunamadı)"]
    names = [("ortalama ton H", "hsv_h_mean", "{:.1f}"), ("leke oranı", "spot_ratio", "{:.3f}"),
             ("leke sayısı", "spot_count", "{:.0f}"), ("yeşil oranı", "ratio_green", "{:.3f}"),
             ("sarı oranı", "ratio_yellow", "{:.3f}"), ("Lab a* ortalama", "lab_a_mean", "{:.1f}"),
             ("Lab b* ortalama", "lab_b_mean", "{:.1f}"), ("V ortalama", "hsv_v_mean", "{:.1f}"),
             ("GLCM kontrast (d=1)", "glcm_contrast_d1", "{:.2f}"),
             ("solidity", "shape_solidity", "{:.3f}")]
    lines = [f"{label:<22s}{fmt.format(features[key])}" for label, key, fmt in names if key in features]
    return lines + [f"({len(features)} öznitelik; model {len(features)} sütunun hepsini kullanır)"]


def _text_panel(ax, title: str, lines: list[str], size: int = 8, width: int | None = None) -> None:
    """Başlıklı, eşit aralıklı metin paneli; ``width`` verilirse uzun satırlar kaydırılır."""
    if width:
        lines = [part for line in lines for part in textwrap.wrap(line, width, subsequent_indent="  ")]
    ax.axis("off")
    ax.set_title(title, fontsize=9, loc="left", color=TEXT)
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=size,
            color=TEXT, transform=ax.transAxes)


def plot_demo(result: dict, path: Path, title: str = "") -> None:
    """Tek sayfalık demo figürü: 4 satır ara adım + karar satırı."""
    steps = step_images(result)
    prediction = result["prediction"]
    fig = plt.figure(figsize=(19, 15))
    grid = GridSpec(5, 6, figure=fig, height_ratios=[1, 1, 1, 1, 0.9], hspace=0.35, wspace=0.15)
    rows = [steps[0:5], steps[5:11], steps[11:16], steps[16:19]]
    row_axes = []                                  # satır etiketlerini hizalamak için
    for r, row in enumerate(rows):
        for c, (_, image, name) in enumerate(row):
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image,
                      cmap=None if image.ndim == 3 else "gray")
            ax.set_title(name, fontsize=8, color=TEXT)
            ax.axis("off")
            if c == 0:
                row_axes.append(ax)

    # 4. satır: ton histogramı ve öznitelik özeti
    ax = fig.add_subplot(grid[3, 3])
    hue = result["hsv"][..., 0][result["mask"]]
    if hue.size:
        ax.hist(hue, bins=45, range=(0, 90), color="#257de0")
        mean = prediction["features"].get("hsv_h_mean")
        if mean is not None:
            ax.axvline(mean, color=TEXT, linewidth=1.5, linestyle="--")
            ax.text(mean, ax.get_ylim()[1] * 0.92, f" ortalama {mean:.1f}", fontsize=7, color=TEXT)
    ax.set_title("4d maske içi ton histogramı", fontsize=8, color=TEXT)
    ax.set_xlabel("H (0–179)", fontsize=7)
    ax.tick_params(labelsize=7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _text_panel(fig.add_subplot(grid[3, 4:]), "4e öznitelikler (maske içi)", _feature_lines(result))

    # 5. satır: kural tabanlı karar yolu, olasılıklar, sonuç
    lines = []
    for step in result["baseline"]:
        value = "" if step["value"] is None else f"  değer {step['value']:.3f}"
        lines.append(f"{'✔' if step['hit'] else '✘'} {step['rule']}{value}")
    if not lines:
        lines = ["(features.csv yok ya da muz bulunamadı)"]
    else:
        lines.append(f"karar: {result['baseline'][-1]['label']}")
    decision_ax = fig.add_subplot(grid[4, 0:2])
    row_axes.append(decision_ax)
    _text_panel(decision_ax, "5a kural tabanlı temel model (eşikler train'den)", lines)

    ax = fig.add_subplot(grid[4, 2:4])
    classes = list(config.CLASSES)
    values = [prediction["probabilities"].get(c, 0.0) for c in classes]
    colors = ["#257de0" if c == prediction["label"] else "#c8c8c8" for c in classes]
    ax.barh(classes[::-1], values[::-1], color=colors[::-1])
    for i, v in enumerate(values[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7, color=TEXT)
    ax.set_xlim(0, 1.1)
    ax.set_title("5b ana model (bütün öznitelikler, RF): olasılıklar", fontsize=8, color=TEXT)
    ax.tick_params(labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if prediction["label"] is None:
        headline = ["tahmin yapılamadı"]
    else:
        confidence = prediction["confidence"]
        headline = [f"TAHMİN: {prediction['label']}"
                    + (f"  (güven {confidence:.2f})" if confidence is not None else "")]
    if result["baseline"]:
        headline.append(f"temel model: {result['baseline'][-1]['label']}")
    headline += [f"uyarı: {w}" for w in prediction["warnings"]] or ["uyarı yok"]
    _text_panel(fig.add_subplot(grid[4, 4:]), "5c sonuç", headline, size=10, width=42)

    names = ["1 ön işleme", "2 HSV ve eşikler", "3 maske", "4 öznitelikler", "5 karar"]
    for ax, name in zip(row_axes, names):          # her satırın ilk panelinin dikey ortasına
        box = ax.get_position()
        fig.text(box.x0 - 0.02, box.y0 + box.height / 2, name, rotation=90, fontsize=11,
                 color=TEXT, va="center", ha="right")
    fig.suptitle(title, fontsize=13, color=TEXT, y=0.995)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def demo_summary(result: dict, image_path: Path) -> dict:
    """JSON'a yazılabilir özet: tahmin, temel modelin karar yolu ve ara adım ölçüleri."""
    out = summary(result["prediction"], image_path)
    out["baseline_path"] = [{k: v for k, v in step.items()} for step in result["baseline"]]
    out["baseline_label"] = result["baseline"][-1]["label"] if result["baseline"] else None
    out["steps"] = {k: round(v, 4) for k, v in result["stats"].items()}
    return out


def main(argv: list[str] | None = None) -> None:
    """Komut satırı: demo figürü; isteğe bağlı adım görüntüleri ve JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEMO_DIR, help="çıktı klasörü")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV,
                        help="temel modelin eşikleri için (yalnız train satırları)")
    parser.add_argument("--steps", action="store_true", help="her adımı ayrı PNG olarak da yaz")
    parser.add_argument("--json", action="store_true", help="özeti JSON dosyasına yaz")
    parser.add_argument("--all-components", action="store_true", help="salkım modu")
    args = parser.parse_args(argv)

    image = read_image(args.image)
    result = demo_steps(image, load_model(args.model), fit_baseline(args.features),
                        args.all_components)
    stem = args.image.stem
    figure = args.out / f"{stem}_demo.png"
    plot_demo(result, figure, title=f"{args.image.name} — klasik görüntü işleme zinciri ve karar")
    print(f"Demo figürü: {figure}")
    if args.steps:
        folder = args.out / f"{stem}_steps"
        for name, img, _ in step_images(result):
            write_image(folder / f"{name}.png", img)
        print(f"Adım görüntüleri: {folder}/")
    info = demo_summary(result, args.image)
    if args.json:
        path = args.out / f"{stem}_demo.json"
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Özet: {path}")
    label = info["label"] or "tahmin yapılamadı"
    confidence = f" (güven {info['confidence']:.2f})" if info["confidence"] is not None else ""
    print(f"{args.image.name}: {label}{confidence}; temel model: {info['baseline_label']}")
    for warning in info["warnings"]:
        print(f"  uyarı: {warning}")


if __name__ == "__main__":
    main()
