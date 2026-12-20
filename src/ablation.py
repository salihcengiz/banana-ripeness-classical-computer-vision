"""AŞAMA 4.5 — Ablation: renk uzayından bağımsız (sabit) öznitelik gruplarının katkısı.

Soru: leke, renk oranı, doku ve şekil öznitelikleri renk özniteliklerine ne katıyor, hangisi
gerçekten gerekli ve hangisi parlaklık değişimine dayanıklı?

Hepsi yalnız train görüntüleriyle, çekim gruplarına göre 3-kat CV ve birleşik out-of-fold
skorla (``cross_val``; test seti bu betikte kullanılmaz). Her renk uzayında
(``config.ABLATION_SPACES``) aynı dört model, aynı ızgarayla aranır
(``compare_color_spaces.compare_feature_sets``):

1. **Ekleyerek:** renk → + leke → + renk oranı → + doku → + şekil
   (``config.ABLATION_GROUPS`` sırası). Her adımın farkı eklenen gruba bağlanır; ama bir grubun
   katkısı kendisinden önce eklenenlere bağlıdır.
2. **Birini çıkararak:** renk + bütün gruplar setinden her seferinde bir grup çıkarılır.
   ``ΔF1 = F1(tümü) − F1(tümü − grup)``: grubun yerini diğerlerinin dolduramadığı kısım.
   Sıradan bağımsızdır; ilişkili iki grup birbirinin yerini tutuyorsa ikisi de küçük çıkar.
3. **Aydınlatma dayanıklılığı:** her setin en iyi ayarı sabit; her katta orijinalle eğit,
   parlaklığı ``BRIGHTNESS_FACTORS`` ile değiştirilmiş doğrulama katını tahmin et
   (``compare_color_spaces.robustness``). Maske değişmiş görüntüden alınır (tam zincir); maskenin
   etkisi renk uzayı deneyinde en fazla 0,06 çıktı (history [44]). Figür dört modelin
   ortalamasını gösterir; böylece adımlar arasında model değişmez.
4. **Öznitelik önemi:** renk + bütün gruplar setinde aranmış Random Forest'ın safsızlık (Gini)
   önemi, grup bazında toplanır. Safsızlık önemi çok değerli ve ilişkili özniteliklerde yanlıdır;
   bu yüzden yalnız 2'deki ölçümü tamamlayan bir gösterge olarak verilir.
5. **Parlaklık kanalı:** HSV'den V, Lab'dan L çıkarılır (``config.LUMINANCE_EXPERIMENTS``;
   yalnız renk ve renk + sabit). Soru: aydınlatma testindeki çöküş parlaklık kanalından mı
   geliyor? Işık şiddeti ölçeklenince H ve S değişmez, V ve L kayar (notebook 01). Kanal
   çıkarılınca orijinal parlaklıkta ne kaybedildiği ve karanlıkta ne kazanıldığı ölçülür.
6. **Zemine göre parlaklık normalizasyonu** (yalnız ``--exposure-only`` ile): ön işlemede zemin
   sabit parlaklığa getirilir (``preprocess.normalize_exposure``); maske, leke ve bütün
   öznitelikler göreli olur. ``config.EXPOSURE_EXPERIMENTS`` setleri mevcut ve normalize edilmiş
   tablolarla aynı CV ve aydınlatma testiyle ölçülür. Ana pipeline'da kapalıdır (history [50]).

Çıktılar: ``results/metrics/ablation.csv``, ``ablation_robustness.csv``,
``feature_importance.csv``, ``ablation_luminance.csv``, ``ablation_exposure.csv`` ve
``results/figures/ablation_cumulative.png``, ``ablation_leave_one_out.png``,
``ablation_robustness.png``, ``feature_importance.png``, ``ablation_luminance.png``,
``ablation_exposure.png``.

Kullanım::

    python -m src.ablation --features data/features/features.csv --out results/
    python -m src.ablation --luminance-only      # yalnız 5 (birkaç dakika)
    python -m src.ablation --exposure-only       # yalnız 6; önce --exposure-norm tabloları
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.compare_color_spaces import (MODEL_COLORS, REFERENCE_COLOR, SPACE_COLORS, TEXT_COLOR,
                                      _style, compare_feature_sets, load_shifted, robustness)
from src.train import feature_columns, load_train, make_models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUP_NAMES = {"color": "renk", "spot": "leke", "ratio": "renk oranı", "texture": "doku",
               "shape": "şekil"}
GROUP_NAMES_EN = {"color": "colour", "spot": "spots", "ratio": "colour ratios",
                  "texture": "texture", "shape": "shape"}
# Aydınlatma figürü: koyulaşma ve parlaklaşma iki kutup (mavi / kırmızı), orijinal gri
FACTOR_COLORS = {0.6: "#257de0", 1.0: REFERENCE_COLOR, 1.4: "#ec4647"}


def ablation_design() -> pd.DataFrame:
    """Deney listesi: her satır bir (uzay, tasarım, grup) ve öznitelik seti (``train`` sözdizimi).

    ``design`` = ``ekle`` (``group`` o adımda eklenen grup; ilk adımda ``color``) ya da
    ``çıkar`` (``group`` çıkarılan grup). Ekleme tasarımının son adımı (renk + bütün gruplar),
    çıkarma tasarımının referansıdır.
    """
    spaces, groups = config.ABLATION_SPACES, config.ABLATION_GROUPS
    rows = []
    for space in spaces:
        for step in range(len(groups) + 1):
            rows.append({"space": space, "design": "ekle", "step": step,
                         "group": "color" if step == 0 else groups[step - 1],
                         "feature_set": "+".join((space, *groups[:step]))})
        for step, removed in enumerate(groups):
            rows.append({"space": space, "design": "çıkar", "step": step, "group": removed,
                         "feature_set": "+".join((space, *(g for g in groups if g != removed)))})
    return pd.DataFrame(rows)


def column_group(column: str) -> str:
    """Bir öznitelik sütununun grubu: ``color`` ya da ``config.ABLATION_GROUPS``'tan biri."""
    for group in config.ABLATION_GROUPS:
        if column.startswith(config.FEATURE_PREFIXES[group]):
            return group
    return "color"


def group_importance(estimator: Pipeline, columns: list[str]) -> pd.DataFrame:
    """Random Forest safsızlık öneminin grup bazında toplamı ve öznitelik başına ortalaması.

    Toplam, büyük grupları (renk: 57 öznitelik) kayırır; öznitelik başına ortalama küçük ama
    güçlü grupları (leke: 3) görünür kılar. İkisi birlikte okunmalıdır.
    """
    importance = pd.Series(estimator.named_steps["clf"].feature_importances_, index=columns)
    by_group = importance.groupby(importance.index.map(column_group))
    table = pd.DataFrame({"importance": by_group.sum(), "n_features": by_group.size()})
    table["importance_per_feature"] = table["importance"] / table["n_features"]
    order = ["color", *config.ABLATION_GROUPS]
    return table.reindex([g for g in order if g in table.index]).rename_axis("group").reset_index()


def leave_one_out_delta(table: pd.DataFrame) -> pd.DataFrame:
    """Çıkarma tasarımı için ``ΔF1 = F1(renk + tümü) − F1(renk + tümü − grup)``, uzay × model."""
    full = (table[(table["design"] == "ekle") & (table["step"] == len(config.ABLATION_GROUPS))]
            .set_index(["space", "model"])["cv_f1_macro"])
    drop = table[table["design"] == "çıkar"].copy()
    drop["delta_f1"] = full.loc[list(zip(drop["space"], drop["model"]))].to_numpy() - drop["cv_f1_macro"]
    return drop


def _step_labels() -> list[str]:
    return ["renk", *(f"+ {GROUP_NAMES[g]}" for g in config.ABLATION_GROUPS)]


def _panels(n: int, height: float = 3.4):
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, height), sharey=True)
    return fig, np.atleast_1d(axes)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative(table: pd.DataFrame, path: Path) -> None:
    """Ekleme tasarımı: uzay başına bir panel, adım × F1, model başına bir çizgi; baseline kesikli."""
    spaces = list(dict.fromkeys(table.loc[table["design"] == "ekle", "space"]))
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    base = table.loc[table["model"] == "baseline", "cv_f1_macro"].iloc[0]
    fig, axes = _panels(len(spaces))
    for ax, space in zip(axes, spaces):
        for model in models:
            rows = table[(table["design"] == "ekle") & (table["space"] == space)
                         & (table["model"] == model)].sort_values("step")
            ax.plot(rows["step"], rows["cv_f1_macro"], color=MODEL_COLORS[model], linewidth=2,
                    marker="o", markersize=5, label=model)
        ax.axhline(base, color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, label="baseline")
        ax.set_xticks(range(len(config.ABLATION_GROUPS) + 1), _step_labels(), rotation=30,
                      ha="right")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("F1-macro (birleşik out-of-fold)", fontsize=9, color=TEXT_COLOR)
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Ablation, ekleyerek — sabit öznitelik grupları sırayla eklenir (train, 3-kat "
                 "gruplu CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def plot_leave_one_out(delta: pd.DataFrame, path: Path) -> None:
    """Çıkarma tasarımı: uzay başına bir panel, grup × ΔF1, model başına bir çubuk."""
    spaces = list(dict.fromkeys(delta["space"]))
    models = [m for m in MODEL_COLORS if m in set(delta["model"])]
    groups = list(config.ABLATION_GROUPS)
    width = 0.8 / len(models)
    x = np.arange(len(groups))
    fig, axes = _panels(len(spaces))
    for ax, space in zip(axes, spaces):
        for i, model in enumerate(models):
            rows = delta[(delta["space"] == space) & (delta["model"] == model)].set_index("group")
            ax.bar(x + (i - (len(models) - 1) / 2) * width, rows.loc[groups, "delta_f1"],
                   width * 0.9, color=MODEL_COLORS[model], label=model)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set_xticks(x, [GROUP_NAMES[g] for g in groups])
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("ΔF1 = F1(tümü) − F1(tümü − grup)", fontsize=9, color=TEXT_COLOR)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Ablation, birini çıkararak — pozitif: grup çıkarılınca başarı düşüyor",
                 fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def cumulative_robustness(robust: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Ekleme tasarımının aydınlatma skorları: (uzay, adım, grup, model, katsayı) → F1."""
    steps = table.loc[table["design"] == "ekle", ["space", "step", "group", "feature_set"]]
    return steps.merge(robust.rename(columns={"experiment": "feature_set"}), on="feature_set")


def plot_robustness(robust: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """Ekleme adımı × F1, parlaklık katsayısı başına bir çizgi (k = 0,6 / 1,0 / 1,4).

    Değer dört modelin ortalamasıdır. Adım başına en iyi model alınsaydı model değişimi grubun
    etkisine karışırdı (ör. Lab'da 0. adımın en iyisi kNN, 1. adımın RF; RF yalnız renkle de
    koyulaşmaya kNN'den dayanıklı).
    """
    view = cumulative_robustness(robust, table)
    # Rapor figürü: etiketler İngilizce (İngilizce rapor da aynı figürü kullanır).
    steps = ["colour", *(f"+ {GROUP_NAMES_EN[g]}" for g in config.ABLATION_GROUPS)]
    spaces = [s for s in config.ABLATION_SPACES if s in set(view["space"])]
    fig, axes = _panels(len(spaces), height=3.7)
    for ax, space in zip(axes, spaces):
        for factor, color in FACTOR_COLORS.items():
            rows = (view[(view["space"] == space) & np.isclose(view["factor"], factor)]
                    .groupby("step")["cv_f1_macro"].mean())
            ax.plot(rows.index, rows.to_numpy(), color=color, linewidth=2, marker="o",
                    markersize=5, label=f"k = {factor:g}" + (" (original)" if factor == 1.0 else ""))
        ax.set_xticks(range(len(config.ABLATION_GROUPS) + 1), steps, rotation=30, ha="right")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("F1-macro (mean of 4 models)", fontsize=9, color=TEXT_COLOR)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Ablation × illumination — trained on original images, validation fold "
                 "brightness multiplied by k", fontsize=10, color=TEXT_COLOR)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(labels), loc="lower center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path) -> None:
    """Grup bazında RF önemi: solda toplam, sağda öznitelik başına ortalama; uzay başına bir çubuk."""
    spaces = list(dict.fromkeys(importance["space"]))
    groups = list(dict.fromkeys(importance["group"]))
    width = 0.8 / len(spaces)
    x = np.arange(len(groups))
    counts = importance.drop_duplicates("group").set_index("group")["n_features"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, column, title in zip(axes, ["importance", "importance_per_feature"],
                                 ["total importance", "importance per feature"]):
        for i, space in enumerate(spaces):
            rows = importance[importance["space"] == space].set_index("group")
            ax.bar(x + (i - (len(spaces) - 1) / 2) * width, rows.loc[groups, column], width * 0.9,
                   color=SPACE_COLORS[space], label=space.upper())
        ax.set_xticks(x, [f"{GROUP_NAMES_EN[g]}\n({counts[g]})" for g in groups])
        ax.set_title(title, fontsize=9, color=TEXT_COLOR)
        _style(ax)
    axes[0].set_ylabel("RF impurity importance", fontsize=9, color=TEXT_COLOR)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Feature importance — Random Forest tuned on colour + all fixed groups "
                 "(in brackets: number of features)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def luminance_table(train: pd.DataFrame, models: dict, shifted: dict | None,
                    group_column: str = "group_id") -> pd.DataFrame:
    """Parlaklık kanalı deneyi: ``config.LUMINANCE_EXPERIMENTS`` × model, her parlaklık katsayısında F1.

    ``shifted`` yoksa yalnız orijinal parlaklık (k = 1) satırları döner. ``space`` = hsv/lab,
    ``luminance`` = kanal var mı, ``fixed`` = sabit öznitelikler ekli mi.
    """
    sets = {name: feature_columns(list(train.columns), fs)
            for name, fs in config.LUMINANCE_EXPERIMENTS.items()}
    scores, fitted = compare_feature_sets(train, sets, models, group_column, log=False)
    if shifted:
        table = robustness(train, sets, fitted, shifted, group_column)
    else:
        table = scores.assign(factor=1.0, mask="—")[["experiment", "model", "factor", "mask",
                                                      "cv_accuracy", "cv_f1_macro",
                                                      "cv_f1_macro_fold_std"]]
    table = table[table["model"] != "baseline"].copy()
    fs = table["experiment"].map(config.LUMINANCE_EXPERIMENTS)
    table["space"] = fs.str.split("_|\\+", regex=True).str[0]
    table["luminance"] = ~fs.str.contains("_hs|_ab", regex=True)
    table["fixed"] = fs.str.contains("fixed")
    return table


def plot_luminance(table: pd.DataFrame, base: pd.DataFrame, path: Path) -> None:
    """Parlaklık katsayısı × F1 (4 modelin ortalaması); uzay başına bir panel.

    Renk: parlaklık kanalı var (mavi) / yok (turuncu); düz çizgi yalnız renk, kesikli renk +
    sabit. Gri kesikli: temel model.
    """
    spaces = [s for s in ("hsv", "lab") if s in set(table["space"])]
    channel = {"hsv": "V", "lab": "L"}
    colors = {True: "#257de0", False: "#f47230"}
    fig, axes = _panels(len(spaces), height=3.7)
    for ax, space in zip(axes, spaces):
        for (luminance, fixed), rows in table[table["space"] == space].groupby(["luminance", "fixed"]):
            mean = rows.groupby("factor")["cv_f1_macro"].mean()
            label = (f"{space.upper()}" + ("" if luminance else f" − {channel[space]}")
                     + (" + sabit" if fixed else ""))
            ax.plot(mean.index, mean.to_numpy(), color=colors[luminance], linewidth=2,
                    linestyle="--" if fixed else "-", marker="o", markersize=5, label=label)
        b = base.sort_values("factor")
        ax.plot(b["factor"], b["cv_f1_macro"], color=REFERENCE_COLOR, linestyle=":",
                linewidth=1.5, label="baseline")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel("parlaklık katsayısı k", fontsize=8, color=TEXT_COLOR)
        _style(ax)
        ax.legend(frameon=False, fontsize=7, loc="lower center")
    axes[0].set_ylabel("F1-macro (4 modelin ortalaması)", fontsize=9, color=TEXT_COLOR)
    fig.suptitle("Parlaklık kanalı — V / L çıkarılınca aydınlatma dayanıklılığı (train, 3-kat "
                 "gruplu CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def exposure_table(train: pd.DataFrame, train_norm: pd.DataFrame, models: dict,
                   shifted: dict | None, shifted_norm: dict | None,
                   group_column: str = "group_id") -> pd.DataFrame:
    """Parlaklık normalizasyonu deneyi: ``config.EXPOSURE_EXPERIMENTS`` × model × tablo, her k'da F1.

    ``variant`` = ``mevcut`` (``train``, ``shifted``) ya da ``normalize`` (``train_norm``,
    ``shifted_norm``). İki tabloda da aynı görüntüler, aynı sırada ve aynı gruplarla olmalı:
    katlar aynı kalır, fark yalnız ön işlemeden gelir. Baseline da iki tabloda ayrı ölçülür
    (leke, yeşil oranı ve ton da normalize edilmiş görüntüden çıkar). ``shifted`` yoksa yalnız
    orijinal parlaklık (k = 1) satırları döner.
    """
    if not (train_norm["path"].to_numpy() == train["path"].to_numpy()).all():
        raise ValueError("Normalize edilmiş tablo train ile aynı görüntüleri aynı sırada içermiyor")
    if not (train_norm[group_column].to_numpy() == train[group_column].to_numpy()).all():
        raise ValueError("Normalize edilmiş tablonun grupları train ile farklı")
    parts = []
    for variant, table, moved in (("mevcut", train, shifted), ("normalize", train_norm, shifted_norm)):
        sets = {fs: feature_columns(list(table.columns), fs) for fs in config.EXPOSURE_EXPERIMENTS}
        scores, fitted = compare_feature_sets(table, sets, models, group_column, log=False)
        if moved:
            result = robustness(table, sets, fitted, moved, group_column)
        else:
            result = scores.assign(factor=1.0, mask="—")[["experiment", "model", "factor", "mask",
                                                           "cv_accuracy", "cv_f1_macro",
                                                           "cv_f1_macro_fold_std"]]
        parts.append(result.assign(variant=variant))
    result = pd.concat(parts, ignore_index=True)
    result["space"] = result["experiment"].str.split("+").str[0]
    result["fixed"] = result["experiment"].str.contains("fixed")
    return result


def plot_exposure(table: pd.DataFrame, path: Path) -> None:
    """Parlaklık katsayısı × F1 (4 modelin ortalaması); uzay başına bir panel.

    Renk: mevcut (mavi) / normalize (turuncu); düz çizgi yalnız renk, kesikli renk + sabit.
    Noktalı: temel model, aynı renklerle.
    """
    spaces = [s for s in config.ABLATION_SPACES if s in set(table["space"])]
    colors = {"mevcut": "#257de0", "normalize": "#f47230"}
    names = {"mevcut": "mevcut", "normalize": "zemine göre normalize"}
    fig, axes = _panels(len(spaces), height=3.7)
    models = table[(table["model"] != "baseline") & table["space"].isin(spaces)]
    for ax, space in zip(axes, spaces):
        for (variant, fixed), rows in models[models["space"] == space].groupby(["variant", "fixed"]):
            mean = rows.groupby("factor")["cv_f1_macro"].mean()
            ax.plot(mean.index, mean.to_numpy(), color=colors[variant], linewidth=2,
                    linestyle="--" if fixed else "-", marker="o", markersize=5,
                    label=f"{space.upper()}{' + sabit' if fixed else ''}, {names[variant]}")
        for variant, rows in table[table["model"] == "baseline"].groupby("variant"):
            b = rows.sort_values("factor")
            ax.plot(b["factor"], b["cv_f1_macro"], color=colors[variant], linestyle=":",
                    linewidth=1.5, label=f"baseline, {names[variant]}")
        ax.set_title(space.upper(), fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel("parlaklık katsayısı k", fontsize=8, color=TEXT_COLOR)
        _style(ax)
        ax.legend(frameon=False, fontsize=6, loc="lower center")
    axes[0].set_ylabel("F1-macro (4 modelin ortalaması)", fontsize=9, color=TEXT_COLOR)
    fig.suptitle("Zemine göre parlaklık normalizasyonu — aydınlatma dayanıklılığı (train, 3-kat "
                 "gruplu CV)", fontsize=10, color=TEXT_COLOR)
    _save(fig, path)


def run_groups(train: pd.DataFrame, models: dict, shifted: dict | None, group_column: str,
               metrics: Path, figures: Path) -> None:
    """1–4: ekleyerek, birini çıkararak, aydınlatma ve öznitelik önemi."""
    design = ablation_design()
    sets = {fs: feature_columns(list(train.columns), fs) for fs in design["feature_set"].unique()}
    print(f"{len(sets)} öznitelik seti × {len(models)} model")
    scores, fitted = compare_feature_sets(train, sets, models, group_column)
    base = scores[scores["model"] == "baseline"].assign(design="baseline", feature_set="baseline")
    table = design.merge(scores.rename(columns={"experiment": "feature_set"}), on="feature_set")
    table = pd.concat([table, base.drop(columns="experiment")], ignore_index=True)
    table["step"] = table["step"].astype("Int64")            # baseline satırında boş
    table.to_csv(metrics / "ablation.csv", index=False)
    plot_cumulative(table, figures / "ablation_cumulative.png")
    delta = leave_one_out_delta(table)
    plot_leave_one_out(delta, figures / "ablation_leave_one_out.png")
    print("\nEkleyerek, F1:")
    print(table[table["design"] == "ekle"].pivot_table(index=["space", "step", "group"],
                                                       columns="model", values="cv_f1_macro")
          .round(3).to_string())
    print("\nBirini çıkararak, ΔF1 = F1(tümü) − F1(tümü − grup):")
    print(delta.pivot_table(index=["space", "group"], columns="model", values="delta_f1",
                            sort=False).round(3).to_string())

    if "rf" in models:
        full = {s: "+".join((s, *config.ABLATION_GROUPS)) for s in config.ABLATION_SPACES}
        importance = pd.concat([group_importance(fitted[(fs, "rf")].estimator, sets[fs])
                                .assign(space=s) for s, fs in full.items()], ignore_index=True)
        importance.to_csv(metrics / "feature_importance.csv", index=False)
        plot_importance(importance, figures / "feature_importance.png")
        print("\nRF önemi (toplam / öznitelik başına):")
        print(importance.pivot(index="group", columns="space",
                               values=["importance", "importance_per_feature"])
              .reindex(importance["group"].unique()).round(3).to_string())

    if shifted:
        robust = robustness(train, sets, fitted, shifted, group_column)
        robust.to_csv(metrics / "ablation_robustness.csv", index=False)
        plot_robustness(robust, table, figures / "ablation_robustness.png")
        view = cumulative_robustness(robust, table)
        for factor in (min(config.BRIGHTNESS_FACTORS), max(config.BRIGHTNESS_FACTORS)):
            print(f"\nAydınlatma k = {factor:g} (ekleyerek), F1; sütun = adım:")
            print(view[np.isclose(view["factor"], factor)]
                  .pivot_table(index=["space", "model"], columns="step", values="cv_f1_macro")
                  .round(3).to_string())


def run_luminance(train: pd.DataFrame, models: dict, shifted: dict | None, group_column: str,
                  metrics: Path, figures: Path) -> None:
    """5: parlaklık kanalı deneyi."""
    table = luminance_table(train, models, shifted, group_column)
    table.to_csv(metrics / "ablation_luminance.csv", index=False)
    print("\nParlaklık kanalı, F1 (4 modelin ortalaması); sütun = k:")
    print(table.pivot_table(index="experiment", columns="factor", values="cv_f1_macro",
                            sort=False).round(3).to_string())
    print("\nParlaklık kanalı, F1 model bazında, k = 1 ve en düşük k:")
    lowest = min(table["factor"])
    print(table[np.isclose(table["factor"], 1.0) | np.isclose(table["factor"], lowest)]
          .pivot_table(index=["experiment", "model"], columns="factor", values="cv_f1_macro",
                       sort=False).round(3).to_string())
    if shifted:
        base = robustness(train, {}, {}, shifted, group_column)
        plot_luminance(table, base[base["model"] == "baseline"], figures / "ablation_luminance.png")


def run_exposure(train: pd.DataFrame, train_norm: pd.DataFrame, models: dict,
                 shifted: dict | None, shifted_norm: dict | None, group_column: str,
                 metrics: Path, figures: Path) -> None:
    """6: zemine göre parlaklık normalizasyonu."""
    table = exposure_table(train, train_norm, models, shifted, shifted_norm, group_column)
    table.to_csv(metrics / "ablation_exposure.csv", index=False)
    print("\nParlaklık normalizasyonu, F1 (4 modelin ortalaması); sütun = k:")
    print(table[table["model"] != "baseline"]
          .pivot_table(index=["experiment", "variant"], columns="factor", values="cv_f1_macro",
                       sort=False).round(3).to_string())
    print("\nModel bazında (baseline dahil):")
    print(table.pivot_table(index=["experiment", "model", "variant"], columns="factor",
                            values="cv_f1_macro", sort=False).round(3).to_string())
    if shifted:
        plot_exposure(table, figures / "ablation_exposure.png")


def main(argv: list[str] | None = None) -> None:
    """Ablation ölçümlerini (1–5, ya da ``--exposure-only`` ile 6) yapar; tablo ve figür yazar."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=config.FEATURES_CSV)
    parser.add_argument("--features-expnorm", type=Path, default=config.FEATURES_EXPNORM_CSV,
                        help="zemine göre parlaklık normalizasyonuyla çıkarılmış tablo (6)")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR,
                        help="sonuç kök klasörü (metrics/ ve figures/ altına yazar)")
    parser.add_argument("--groups", default="group_id", choices=["group_id", "group_s2"])
    parser.add_argument("--models", default=",".join(config.MODEL_PARAM_GRIDS))
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--luminance-only", action="store_true",
                        help="yalnız parlaklık kanalı deneyi (5)")
    parser.add_argument("--exposure-only", action="store_true",
                        help="yalnız zemine göre parlaklık normalizasyonu deneyi (6)")
    args = parser.parse_args(argv)

    train = load_train(args.features)
    models = {k: v for k, v in make_models().items() if k in args.models.split(",")}
    metrics, figures = args.out / "metrics", args.out / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    print(f"Train {len(train)} görüntü, {config.CV_FOLDS} katlı gruplu CV ({args.groups})")
    shifted = None
    if not args.skip_robustness:
        shifted = {key: t for key, t in load_shifted(train, config.BRIGHTNESS_FACTORS).items()
                   if not key[1]}                       # yalnız maske değişmiş görüntüden
    if args.exposure_only:
        train_norm = load_train(args.features_expnorm)
        train_norm = train_norm.set_index("path").loc[train["path"]].reset_index()
        shifted_norm = None
        if not args.skip_robustness:
            shifted_norm = load_shifted(train_norm, config.BRIGHTNESS_FACTORS, mask_options=(False,),
                                        exposure_norm=True)
        run_exposure(train, train_norm, models, shifted, shifted_norm, args.groups, metrics,
                     figures)
    else:
        if not args.luminance_only:
            run_groups(train, models, shifted, args.groups, metrics, figures)
        run_luminance(train, models, shifted, args.groups, metrics, figures)
    print(f"Yazıldı: {metrics}/, {figures}/")


if __name__ == "__main__":
    main()
