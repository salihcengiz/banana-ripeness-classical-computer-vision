"""Proje genelindeki tüm sabitler.

Eşikler, kernel boyutları, bin sayıları, yollar ve seed yalnızca burada tutulur;
diğer modüller bu değerleri buradan okur (kod içine sayı gömülmez).

Notlar:
- OpenCV görüntüleri BGR okur; içeride BGR kullanılır.
- OpenCV'de Hue 0–179 aralığındadır; tüm hue eşikleri bu ölçektedir.
- OpenCV 8-bit Lab: L 0–255'e ölçeklenir, a* ve b* 128 merkezlidir.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FEATURES_DIR: Path = DATA_DIR / "features"
FEATURES_CSV: Path = FEATURES_DIR / "features.csv"
# Zemine göre parlaklık normalizasyonuyla çıkarılmış öznitelikler (deney, USE_EXPOSURE_NORM)
FEATURES_EXPNORM_CSV: Path = FEATURES_DIR / "features_expnorm.csv"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
MASKS_DIR: Path = RESULTS_DIR / "masks"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
TEST_DIR: Path = RESULTS_DIR / "test"            # son test çıktıları (evaluate.py, bir kez)
# Sabit train/test ayrımı. data/ git'e girmediği için ayrı klasörde ve git'te tutulur: herkes aynı
# test setini kullanır, scikit-learn sürümü değişse de ayrım değişmez (history [27]).
SPLIT_CSV: Path = ROOT_DIR / "splits" / "split.csv"
SESSIONS_CSV: Path = ROOT_DIR / "splits" / "sessions.csv"   # elle işaretlenmiş çekim aralıkları

# Karşılaştırma küçük harfle yapılır (veri setinde .jpg, .JPG ve .jpeg karışık)
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")

# ---------------------------------------------------------------------------
# Tekrarlanabilirlik
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Sınıflar
# ---------------------------------------------------------------------------
# Olgunluk sırasıyla (confusion matrix ve grafiklerde bu sıra kullanılır)
CLASSES: tuple[str, ...] = ("unripe", "semi_ripe", "ripe", "overripe")

# data/raw altındaki klasör adı (veri setindeki orijinal ad) → proje sınıfı.
# None = sınıfı veri setinden çıkar.
CLASS_MAP: dict[str, str | None] = {
    "Green": "unripe",
    "Semi-ripe": "semi_ripe",
    "Ripe": "ripe",
    "Overripe": "overripe",
}

# ---------------------------------------------------------------------------
# Veri temizliği
# ---------------------------------------------------------------------------
# Bayt bayt aynı görüntü iki farklı sınıfta: doğru etiket bilinmediği için ikisi de çıkarılır.
EXCLUDED_FILES: frozenset[str] = frozenset({
    "Semi-ripe/Semi_ripe_81.jpg",
    "Ripe/Ripe_6.jpg",
})

# Zemini beyaz yerine açık mavi kâğıt olan 11 kare (hepsi unripe, hepsi test'te). Beyaz
# dengesinin referansı yok, eğitimde bu zemin hiç görülmüyor. Veri setinden çıkarılmaz; test
# skorları hem tüm test hem de bu kareler hariç olarak raporlanır (history [42], karar test
# sonuçları görülmeden verildi).
BLUE_BACKGROUND_FILES: frozenset[str] = frozenset(
    f"Green/Green_{n}.jpg" for n in range(176, 187))

# Yakın kopyalar (neredeyse piksel piksel aynı kareler; dup_group). Ölçü: küçültülmüş BGR
# görüntüler arası RMSE (0–255). Yalnız bilgi ve kontrol içindir: sızıntıyı önlemeye yetmiyor,
# ayrım çekim gruplarıyla yapılır (aşağıda, history [38]).
NEAR_DUP_THUMB_SIZE: int = 32
NEAR_DUP_RMSE_MAX: float = 10.0      # 12'den itibaren farklı muzlar da birleşiyor

# Çekim grupları (splits/sessions.csv, gözle işaretlendi, history [38]):
# - set: aynı muzun aynı gün 4–6 yönden çekilmiş kareleri (düzenli bölümler)
# - run: aynı zemin/ışıkta birkaç muzun dönüşümlü çekildiği bölüm; muzlar ayrılamadığı için
#   bölümün tamamı tek grup
# S1 (group_id): her set ve her run bir grup. S2 (group_s2): aynı sınıfta art arda gelen
# S2_MERGE_SETS set birleştirilir (aynı muzun ertesi günleri de sızmasın diye; daha temkinli).
S2_MERGE_SETS: int = 3

# ---------------------------------------------------------------------------
# Aşama 1 — Ön işleme
# ---------------------------------------------------------------------------
RESIZE_LONG_SIDE: int = 256          # uzun kenar (px); veri setinin kendi çözünürlüğü
MEDIAN_KSIZE: int = 3                # median blur kernel (tek sayı)
CLAHE_CLIP_LIMIT: float = 2.0        # yalnızca Lab L kanalına uygulanır
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)
USE_GRAY_WORLD: bool = True
# Gray-world kazancı yalnızca zemin piksellerinden (S < WB_BG_S_MAX: beyaz kâğıt) hesaplanır.
# Tüm görüntüden hesaplanınca muzun sarı/yeşil pikselleri zemini maviye boyuyordu (history [16]).
WB_BG_S_MAX: int = 40
WB_BG_MIN_RATIO: float = 0.05        # zemin bundan azsa beyaz dengesi uygulanmaz
# CLAHE kapalı: gölgeleri koyulaştırıp V < DARK_V_MAX koşuluyla maskeye sokuyordu
# (V<60'ta gölge sızan ripe görüntü 2 → 13). Segmentasyona katkısı görülmedi (history [18]).
USE_CLAHE: bool = False
# Zemine göre parlaklık normalizasyonu: beyaz dengesinden sonra görüntü, zeminin (S < WB_BG_S_MAX)
# medyan V'si EXPOSURE_TARGET_V olacak şekilde ölçeklenir. Yalnız deney (ablation 6): ana
# pipeline'da kapalı, çünkü normal ışıkta skoru biraz düşürüyor (history [50]). Hedef, train
# görüntülerinde zeminin medyan V'si (beyaz dengesinden sonra; aralık 155–245). Veri setinde
# zemin hiç 255'e kırpılmıyor; k = 1,4 ile çarpılınca görüntülerin %87'sinde kırpılıyor.
USE_EXPOSURE_NORM: bool = False
EXPOSURE_TARGET_V: int = 196

# ---------------------------------------------------------------------------
# Aşama 2 — Segmentasyon (her deneyde HSV'de, aynı parametrelerle)
# ---------------------------------------------------------------------------
# Muzun yeşil–sarı–kahverengi hue aralığı (OpenCV 0–179)
BANANA_HUE_RANGE: tuple[int, int] = (5, 90)
USE_HUE_RANGE: bool = True
# S için Otsu eşiğinin tabanı. Otsu her zaman iki grup varsayar: muz yoksa düz kâğıdı ikiye
# bölüp zemini muz sayar. Veri setinde en düşük Otsu eşiği 28, beyaz zeminin S medyanı en
# fazla 13; 20 hiçbir görüntünün maskesini değiştirmez (history [18], notebook 02).
SEG_S_MIN: int = 20
# V bunun altındaysa piksel doygunluğa bakılmadan muz sayılır: siyahlaşmış muzlarda S
# düşüktür ve Otsu onları kaçırır. Yükseltilirse (ör. 80) gölgeler maskeye girer.
DARK_V_MAX: int = 60
MORPH_OPEN_KSIZE: int = 3
MORPH_CLOSE_KSIZE: int = 7           # open'dan büyük: kahverengi lekeler maskeden düşmesin
MIN_COMPONENT_AREA_RATIO: float = 0.01  # salkım modu için alt alan eşiği

# ---------------------------------------------------------------------------
# Aşama 3 — Öznitelikler
# ---------------------------------------------------------------------------
COLOR_SPACES: tuple[str, ...] = ("rgb", "hsv", "lab")
HIST_BINS: int = 16                  # kanal başına; 3 × (3 istatistik + 16) = 57
# Histogram aralıkları, kanalın teorik aralığı yerine muz piksellerinin train setinde aldığı
# değerlerden: HIST_RANGE_PERCENTILES yüzdelikleri, genişlik HIST_BINS'in katına yuvarlanmış
# (her bin aynı sayıda tam sayı değeri kapsar). Aralık dışı değerler uç bine kırpılır.
# Neden: 0–255'e yayılan histogramda Lab a*/b* binlerinin yalnız 3–5'i doluyordu (history [28]).
# Hesap: color_spaces.hist_range, notebooks/03 bölüm 10. Uzay başına üç kanal, [alt, üst).
# Çekim gruplarına göre yeni train ile yeniden hesaplandı (history [40]); eski train'e göre
# V, L ve a* 1 birim kaydı.
HIST_RANGE_PERCENTILES: tuple[float, float] = (1.0, 99.0)
HIST_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "rgb": ((0, 240), (0, 208), (0, 96)),
    "hsv": ((5, 85), (16, 256), (0, 240)),
    "lab": ((3, 211), (97, 145), (127, 207)),
}
# H döngüseldir: bu değer ve üstündeki tonlar (kırmızı uç, siyahlaşmış bölgelerde görülür)
# histogramdan önce 180 çıkarılarak 0'ın altına, fiziksel komşuları olan kırmızı/kahve tarafına
# taşınır. Muz tonları 0–90'da; 150–179 arası train piksellerinin binde 2'si.
HUE_WRAP: int = 150

# Kahverengi leke (HSV, OpenCV ölçeği) — notebook 03'te veriyle kontrol edilir
# Üst sınır 25: gerçek leke pikselleri çoğunlukla H 11–22, sağlıklı sarı kabuk 22–28. 30'da
# loş çekilmiş semi_ripe .jpeg grubunun sarı kabuğu leke sayılıyordu (medyan 0,50 → 0,15;
# train'de ölçüldü, history [25], [32]).
SPOT_HUE_RANGE: tuple[int, int] = (5, 25)
SPOT_V_MAX: int = 120                # düşük–orta parlaklık
# Gölge rengi değiştirmez, yalnızca V'yi düşürür: gölgedeki sarı kabuk S ≈ 230–240 kalır,
# kahverengi leke daha soluktur (S ≈ 140–160). Bu sınır olmadan muzun gölgeli tarafı leke
# sayılıyordu (history [23], notebook 03).
SPOT_S_MAX: int = 210
SPOT_DARK_V_MAX: int = 60            # çok koyu leke
# Koyu piksel, tonu yeşilse (H >= SPOT_DARK_GREEN_H_MIN) ve doygunsa gölgedeki yeşil kabuktur,
# leke değil. Siyahlaşmış bölgelerin doygunluğu düşüktür (V < 60'ta overripe S medyanı 78).
# Ton sınırı SPOT_HUE_RANGE'ten ayrıdır: 25'e bağlansaydı H 25–29 olan koyu zeytin-siyah
# lekeler de kaybolurdu (Overripe_128'de lekenin üçte biri; history [32]).
SPOT_DARK_GREEN_H_MIN: int = 30
SPOT_DARK_GREEN_S_MIN: int = 120
SPOT_MIN_AREA: int = 3               # px; bundan küçük bileşenler gürültü

# Renk oranları (HSV)
GREEN_HUE_RANGE: tuple[int, int] = (35, 85)
YELLOW_HUE_RANGE: tuple[int, int] = (20, 35)
COLOR_RATIO_S_MIN: int = 50          # düşük doygunluklu pikseller sayılmaz
# Çok koyu piksellerin tonu anlamsızdır: siyah muzlarda V ≈ 7–8 olan pikseller yeşil sayılıyordu
# (overripe'ta yeşil oranı > 0,2 olan 60 görüntü). 40 bunların hepsini eler; 60–80 gerçek koyu
# yeşili de kesmeye başlıyor (unripe yeşil oranı medyanı 0,88 → 0,78 / 0,59) (history [22]).
COLOR_RATIO_V_MIN: int = 40

# GLCM
GLCM_DISTANCES: tuple[int, ...] = (1, 3)
GLCM_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 135)
GLCM_LEVELS: int = 32
GLCM_PROPS: tuple[str, ...] = (
    "contrast", "homogeneity", "energy", "correlation", "dissimilarity",
)

# LBP (uniform, P=8, R=1 → P+2 = 10 bin)
LBP_P: int = 8
LBP_R: int = 1
LBP_METHOD: str = "uniform"

# ---------------------------------------------------------------------------
# Aşama 4 — Sınıflandırma
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.2
# Test seti sınıf başına bütün S2 gruplarından kurulur: toplamı sınıfın TEST_SIZE oranına
# ±TEST_TOLERANCE görüntü yakın, en az TEST_MIN_GROUPS gruptan oluşan kombinasyonlar arasından
# SEED ile rastgele biri (skora bakılmaz; history [38]). Arama rastgele sıralamaların
# önekleriyle yapılır (TEST_SEARCH_ITER sıralama).
TEST_TOLERANCE: int = 2
TEST_MIN_GROUPS: int = 2
TEST_SEARCH_ITER: int = 50_000
# 3 kat: train'de overripe yalnız 3 çekim bölümünden oluşuyor; 5 katta bazı katlarda hiç
# overripe kalmıyor ve F1 yapay olarak düşüyor (history [38]).
CV_FOLDS: int = 3
# features.csv'de özniteliklerden önce gelen, modele verilmeyen sütunlar
META_COLUMNS: tuple[str, ...] = ("path", "label", "group_id", "group_s2", "split")

# Kural tabanlı baseline: sırayla denenen (sınıf, öznitelik) kuralları; "öznitelik >= eşik"
# ise o sınıf. Hiçbir kural tutmazsa BASELINE_DEFAULT. Sıra ve yön fiziksel gerekçeyle sabit:
# aşırı olgunda ton güvenilmez (siyah bölgeler) ama leke belirgin, bu yüzden leke önce gelir;
# ham muzu yeşil oranı, yarı olgunu olgundan ton ayırır. Eşikler yalnız train'den seçilir.
BASELINE_RULES: tuple[tuple[str, str], ...] = (
    ("overripe", "spot_ratio"),
    ("unripe", "ratio_green"),
    ("semi_ripe", "hsv_h_mean"),
)
BASELINE_DEFAULT: str = "ripe"

# ML modelleri (StandardScaler + sınıflandırıcı). Hiperparametreler train içinde gruplu 3-kat
# CV'de, birleşik out-of-fold F1-macro ile seçilir (cross_val.search). Izgaralar küçük tutulur:
# 651 görüntüde büyük ızgara CV skorunu iyimser yapar (seçim yanlılığı). Anahtarlar Pipeline
# adımına göre "clf__" önekli.
# Düzenlileştirme (history [51]): eski ızgarada sık sık sınır değer seçiliyordu (SVM gamma 0,001
# ve C 100, LogReg C 0,01 ve 10, RF min_samples_leaf 3, kNN 3 ve 15 komşu). Her biri sınır
# yönünde bir-iki adım genişletildi. LogReg'de C yerine alpha = 1/C (scikit-learn 1.10'da C
# kullanımdan kalkıyor; sonuç aynı): alpha büyüdükçe düzenlileştirme güçlenir.
CV_SCORING: tuple[str, ...] = ("accuracy", "f1_macro")
CV_REFIT: str = "f1_macro"
MODEL_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "svm": {"clf__C": [0.1, 1, 10, 100, 1000], "clf__gamma": ["scale", 0.0001, 0.001, 0.01]},
    "knn": {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]},
    "rf": {"clf__max_depth": [None, 10], "clf__max_features": ["sqrt", 0.3],
           "clf__min_samples_leaf": [1, 3, 5, 10]},
    "logreg": {"clf__alpha": [0.01, 0.1, 1, 10, 100, 1000]},       # C = 100 … 0,001
}
RF_N_ESTIMATORS: int = 300
LOGREG_MAX_ITER: int = 5000
FEATURE_PREFIXES: dict[str, tuple[str, ...]] = {
    "rgb": ("rgb_",),
    "hsv": ("hsv_",),
    "lab": ("lab_",),
    "hsv+lab": ("hsv_", "lab_"),
    "fixed": ("spot_", "ratio_", "glcm_", "lbp_", "shape_"),
    # "fixed"in alt grupları (ablation)
    "spot": ("spot_",),
    "ratio": ("ratio_",),
    "texture": ("glcm_", "lbp_"),
    "shape": ("shape_",),
    # Parlaklık kanalı çıkarılmış renk (V ya da L yok; ablation, parlaklık kanalı deneyi)
    "hsv_hs": ("hsv_h_", "hsv_s_"),
    "lab_ab": ("lab_a_", "lab_b_"),
}

# ---------------------------------------------------------------------------
# Aşama 5 — Renk uzayı karşılaştırması ve aydınlatma dayanıklılığı testi
# ---------------------------------------------------------------------------
# Deney adı → öznitelik seti (train.feature_columns sözdizimi). E1–E4 yalnız renk öznitelikleri
# (her uzayda aynı şablon, 57 boyut); E5 her uzay + renk uzayından bağımsız sabit öznitelikler.
# "fixed" ve "all" karşılaştırma için referanstır.
COLOR_SPACE_EXPERIMENTS: dict[str, str] = {
    "E1": "rgb", "E2": "hsv", "E3": "lab", "E4": "hsv+lab",
    "E5-rgb": "rgb+fixed", "E5-hsv": "hsv+fixed", "E5-lab": "lab+fixed",
    "fixed": "fixed", "all": "all",
}
# Tek kanal analizi: her kanalın 19 özniteliği (ortalama, std, medyan, 16 bin) tek başına
SINGLE_CHANNELS: tuple[tuple[str, str], ...] = (
    ("rgb", "r"), ("rgb", "g"), ("rgb", "b"), ("hsv", "h"), ("hsv", "s"), ("hsv", "v"),
    ("lab", "l"), ("lab", "a"), ("lab", "b"),
)
# Okunan görüntü bu katsayılarla çarpılır (0–255'e kırpılır). Test kilitliyken dayanıklılık
# train içi CV'de ölçülür: model orijinal görüntülerle eğitilir, doğrulama katının
# parlaklığı değiştirilmiş görüntüleri tahmin edilir.
BRIGHTNESS_FACTORS: tuple[float, ...] = (0.6, 0.8, 1.2, 1.4)

# ---------------------------------------------------------------------------
# Ablation — sabit öznitelik gruplarının katkısı
# ---------------------------------------------------------------------------
# Her renk uzayında iki tasarım: (1) ekleyerek, gruplar bu sırayla tek tek eklenir (sıra
# CLAUDE.md Aşama 4: renk -> leke -> renk oranı -> doku -> şekil); (2) birini çıkararak,
# renk + bütün gruplar setinden her seferinde bir grup çıkarılır (ekleme sırasından bağımsız).
ABLATION_SPACES: tuple[str, ...] = ("rgb", "hsv", "lab")
ABLATION_GROUPS: tuple[str, ...] = ("spot", "ratio", "texture", "shape")
# Parlaklık kanalı deneyi: aydınlatma testinde renk modellerinin çökmesi V/L kanallarından mı
# geliyor? Işık şiddeti ölçeklenince H ve S değişmez (notebook 01); V ve L ölçekle kayar.
# Deney adı → öznitelik seti; her çift parlaklık kanalıyla / kanalsız.
LUMINANCE_EXPERIMENTS: dict[str, str] = {
    "hsv": "hsv", "hsv-V": "hsv_hs", "lab": "lab", "lab-L": "lab_ab",
    "hsv + sabit": "hsv+fixed", "hsv-V + sabit": "hsv_hs+fixed",
    "lab + sabit": "lab+fixed", "lab-L + sabit": "lab_ab+fixed",
}
# Zemine göre parlaklık normalizasyonu deneyi (ablation 6): aynı setler, mevcut ve normalize
# edilmiş öznitelik tablolarıyla (USE_EXPOSURE_NORM).
EXPOSURE_EXPERIMENTS: tuple[str, ...] = (
    "rgb", "hsv", "lab", "rgb+fixed", "hsv+fixed", "lab+fixed", "all",
)

# ---------------------------------------------------------------------------
# Son test (evaluate.py) — history [53] DONDURMA; test görülmeden sabitlendi, DEĞİŞTİRİLMEZ
# ---------------------------------------------------------------------------
# Her deneyin (COLOR_SPACE_EXPERIMENTS) train CV'deki en iyi modeli. evaluate.py aramayı train'de
# yeniden yapar; seçilen model bu listeyle uyuşmazsa test kullanılmadan durur (bir şey değişmiş).
TEST_BEST_MODELS: dict[str, str] = {
    "E1": "rf", "E2": "logreg", "E3": "knn", "E4": "logreg", "E5-rgb": "rf",
    "E5-hsv": "svm", "E5-lab": "rf", "fixed": "rf", "all": "rf",
}
# Ana model: train CV'de en yüksek birleşik F1 (predict.py bunu kullanır)
TEST_MAIN_MODEL: tuple[str, str] = ("all", "rf")
# McNemar (iki yönlü, kesin binom, tüm test; Holm düzeltmesi). Deney adı = o deneyin en iyi
# modeli; "main" = TEST_MAIN_MODEL, "baseline" = kural tabanlı model.
TEST_MCNEMAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("E3", "E1"), ("E3", "E2"), ("E2", "E1"), ("main", "baseline"),
)
# Test görüntülerinde aydınlatma (BRIGHTNESS_FACTORS, maske değişmiş görüntüden): bu deneylerin
# en iyi modelleri + baseline. Normalizasyonlu tablolarla ([50]): TEST_EXPOSURE_EXPERIMENTS'in en
# iyi modelleri + baseline, normalize train ile yeniden aranıp eğitilir.
TEST_ROBUSTNESS_EXPERIMENTS: tuple[str, ...] = ("E1", "E2", "E3", "E5-lab", "all")
TEST_EXPOSURE_EXPERIMENTS: tuple[str, ...] = ("E5-lab",)

# ---------------------------------------------------------------------------
# Rapor figürleri (visualize.py --report)
# ---------------------------------------------------------------------------
# results/ git'e girmediği için rapordaki şekiller report/figures/'a kopyalanır (git'te).
# visualize.py'nin kendi ürettikleri (pipeline_*.png, spot_maps.png) doğrudan oraya yazılır.
REPORT_FIGURES_DIR: Path = ROOT_DIR / "report" / "figures"
# Hata analizi figürü (misclassified_examples.png): dondurulmuş test tahminlerinden
# (results/test/test_predictions.csv) hata türü başına birkaç temsili örnek; ana model.
# (gerçek, tahmin, örnek sayısı); örnekler dosya numarası sırasında eşit aralıklı seçilir.
MISCLASSIFIED_EXAMPLE_TYPES: tuple[tuple[str, str, int], ...] = (
    ("overripe", "semi_ripe", 4), ("semi_ripe", "ripe", 2), ("ripe", "semi_ripe", 2),
)
REPORT_FIGURES: tuple[str, ...] = (
    "results/figures/channel_boxplots_rgb.png", "results/figures/channel_boxplots_hsv.png",
    "results/figures/channel_boxplots_lab.png", "results/figures/baseline_confusion_cv.png",
    "results/figures/color_space_bar.png", "results/figures/color_space_channels.png",
    "results/figures/color_space_robustness.png", "results/figures/ablation_cumulative.png",
    "results/figures/ablation_leave_one_out.png", "results/figures/ablation_robustness.png",
    "results/figures/feature_importance.png", "results/figures/ablation_luminance.png",
    "results/figures/ablation_exposure.png", "results/test/misclassified_main.png",
)
# Test figürleri (confusion_main/baseline.png, test_robustness.png) kopyalanmaz: visualize.py
# onları results/test/'teki kayıtlı CSV'lerden İngilizce olarak yeniden çizer (test çalışmaz).
