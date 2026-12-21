# CLAUDE.md — Banana Ripeness Classification (Classical Computer Vision)

Bu dosya, Claude Code'un bu projede nasıl çalışacağını tanımlar. Her oturumda önce bunu oku ve kurallara uy.

## 1. Proje Özeti

Muz görüntülerinden **olgunluk seviyesini** sınıflandıran bir sistem.

- **Sınıflar (4 sınıf, olgunluk sırasıyla):** `unripe` (ham/yeşil), `semi_ripe` (yarı olgun/sarı-yeşil), `ripe` (olgun/sarı), `overripe` (aşırı olgun/kahverengi-siyah). Sınıflar veri setinin dört etiketini birebir izler. Sınıf listesi ve klasör eşlemesi yalnızca `src/config.py` içindedir (`CLASSES`, `CLASS_MAP`).
- **Girdi:** Muz fotoğrafı (`.jpg`, `.jpeg`, `.png`). Veri kaynağı: *Banana Ripeness Detection Dataset* → bkz. Bölüm 1.1.
- **Çıktı:** Sınıf etiketi + güven skoru, ayrıca ara aşama görselleri (maske, leke haritası vb.).
- **Teslimatlar:** Çalışan kod, sonuç grafikleri ve metodolojiyi ayrıntılı anlatan **rapor**.

### Ödevin zorunlu içeriği
1. **HSV'de arka plan ayırma** (segmentasyon).
2. Öznitelikler: **ortalama ton (hue) değeri**, **renk histogramı**, **kahverengi leke oranı**.
3. AI kısmında bu özniteliklerle **sınıflandırma**.
4. **Derinlik deneyi (projenin ana katkısı):** **RGB, HSV ve Lab** renk uzaylarının sınıflandırma başarısına etkisinin karşılaştırılması → bkz. Bölüm 4, Aşama 5.

### 1.1 Veri Seti: Banana Ripeness Detection Dataset

**Kaynak:** BananaImageBD, sürüm 2 (Ferdaus vd., Mendeley Data, 2024), DOI [10.17632/ptfscwtnyz.2](https://doi.org/10.17632/ptfscwtnyz.2), lisans CC BY 4.0 (atıf zorunlu). Makale: *Data in Brief* 58 (2025; çevrimiçi 19.12.2024), 111239, DOI [10.1016/j.dib.2024.111239](https://doi.org/10.1016/j.dib.2024.111239). Yalnızca olgunluk bölümünün orijinal (artırılmamış) görüntüleri kullanılır.

| Klasör (`data/raw/`) | Proje sınıfı | Görüntü | Kullanılan |
|---|---|---|---|
| `Green` | `unripe` | 212 | 212 |
| `Semi-ripe` | `semi_ripe` | 204 | 203 |
| `Ripe` | `ripe` | 201 | 200 |
| `Overripe` | `overripe` | 203 | 203 |
| **Toplam** | | **820** | **818** |

- Adında "Detection" geçse de bu bir **sınıflandırma** veri setidir: etiket klasör adıdır, bounding box yoktur. Hazır train/test ayrımı da yoktur.
- Görüntüler 256×256 JPEG'dir (tek istisna: `Ripe_157.JPG`, 223×246). Uzantılar karışıktır (`.jpg`, `.JPG`, `.jpeg`).
- Her karede açık renkli, düz zemin üzerinde tek muz vardır. Bazı karelerde belirgin gölge bulunur.
- **Çelişkili etiket:** `Semi_ripe_81.jpg` ve `Ripe_6.jpg` bayt bayt aynıdır. Doğru etiket bilinmediği için ikisi de çıkarılır (`config.EXCLUDED_FILES`).
- **Yakın kopyalar:** Aynı muzun neredeyse aynı kareleri vardır (ör. `Overripe_184`/`185`). `Ripe` sınıfında lekeleri rötuşlanmış gibi görünen çiftler de vardır (ör. `Ripe_140`/`196`). Küçültülmüş görüntülerde RMSE < 10 ile 23 grup (48 görüntü) bulunur; bunlar `group_id` ile hep aynı tarafta tutulur.
- **Bu yöntemin yakalayamadığı:** Makaleye göre her muz dört yönden ve olgunlaşma boyunca her gün çekilmiştir. Yani aynı muzun kareleri farklı gruplarda, hatta farklı sınıflarda bulunabilir. Muz kimliği verilmediği için bu tam önlenemez; test skoru iyimser olabilir ve raporda kısıt olarak yazılır (ekip üyesinin gözle hazırladığı aynı-muz listesine göre test görüntülerinin %18'inin train'de aynı muzdan bir karesi var; history [42], [54]).
- **⚠️ Çekim yapısı ve sızıntı (history.txt [38], [40]):** Dosya sırasıyla tek tek incelendiğinde veri seti iki tür bölümden oluşuyor: aynı muzun aynı gün 4–6 yönden çekildiği *gün setleri* (`set`, ~%30) ve aynı zemin/ışıkta birkaç muzun dönüşümlü çekildiği *çekim bölümleri* (`run`, ~%70). Piksel düzeyindeki kopya gruplaması (`dup_group`) bunları yakalamıyordu; ML modellerinin CV skoru ~0,97 çıkıyordu. Bölümler `splits/sessions.csv`'de elle işaretlendi; **ayrım ve CV bu gruplarla yapılır**: `group_id` (S1: her set ve her run bir grup; yakın kopyayla bağlı gruplar birleştirilir, ör. `Ripe` 84–92 + 100–152 + 182–198 rötuşlu kopyalar yüzünden tek grup) ve `group_s2` (S2: art arda 3 set birleşik, duyarlılık analizi). Bu gruplarla train CV (3 kat, birleşik out-of-fold F1-macro) ML 0,83–0,94, baseline 0,94 (history [53]); tek test değerlendirmesinde ML 0,73–0,75, baseline 0,74 (history [55]). Alternatif veri setleri de incelendi, hiçbiri uygun değil (`report/dataset_report.md`).
- **⚠️ Testte görülen sınıf içi çeşitlilik (history [55]):** Test `overripe` görüntülerinin 29/40'ı tek bir çekim bölümünden (`Overripe_126`–`154`): sarı kabuk üzerinde büyük siyah lekeler. Train'deki üç `overripe` bölümü ise çoğunlukla tamamen kararmış muzlar. Test hatalarının çoğu buradan; train CV bunu göremedi (train ~0,94 → test ~0,74). Test sonuçları dondurulmuştur, bu bulgu yalnız raporlanır.
- **Etiketleme:** Etiketler uzman gözetiminde gözle verilmiştir, ölçüme dayalı bir ölçüt yoktur; komşu sınıfların sınırı özneldir.
- **Çekim yanlılığı:** Zemin, ışık ve kamera mesafesi sınıflara göre değişir (muzun görüntüdeki medyan alanı `unripe`/`semi_ripe`'ta ~%14, `ripe`/`overripe`'ta ~%8–9; açık mavi zeminli 11 karenin, `Green_176`–`186`, hepsi `unripe`). Bu yüzden arka plan pikselleri ve ham piksel alanı öznitelik **olamaz**.

## 2. KESİN KURAL — Yasak / Serbest Ayrımı

Proje iki aşamadan oluşur. Sınır, **görüntünün sayısal bir öznitelik vektörüne dönüştüğü andır.**

```
[Görüntü] → Ön işleme → Segmentasyon → Öznitelik çıkarma → [Öznitelik vektörü] → Sınıflandırıcı → [Etiket]
|<------------------- SADECE KLASİK GÖRÜNTÜ İŞLEME ------------------->|<------- ML/AI SERBEST ------->|
```

### Vektörden ÖNCE kesinlikle YASAK
- CNN, YOLO, U-Net, ResNet, VGG, ViT, SAM, Mask R-CNN veya **herhangi bir sinir ağı**.
- Önceden eğitilmiş modellerden embedding/feature çıkarmak (ör. ImageNet backbone ile feature extraction).
- `torch`, `tensorflow`, `keras`, `ultralytics`, `rembg`, `transformers`, `timm` gibi kütüphanelerin görüntü işleme aşamasında kullanılması.
- Öğrenilmiş arka plan silme araçları.
- **K-means, GMM, GrabCut** gibi veriden öğrenen/kümeleyen yöntemler: sinir ağı değildir ama makine öğrenmesi sayılabilir; görüntü işleme aşamasında AI yasak olduğu için kullanılmaz.

### Vektörden ÖNCE serbest (kullanılması beklenen) yöntemler
- Renk uzayı dönüşümleri: RGB → HSV, Lab, YCrCb, Grayscale.
- Filtreleme: Gaussian, Median, Bilateral blur; histogram eşitleme, **CLAHE**; gray-world beyaz dengesi.
- Eşikleme: sabit eşik, **Otsu**, adaptive threshold, renk aralığı (`cv2.inRange`).
- Bölge tabanlı segmentasyon: Watershed.
- Morfoloji: erosion, dilation, opening, closing, hole filling.
- Kenar/kontur: Canny, Sobel, `findContours`, connected components.
- Doku: **GLCM** (Haralick), **LBP**, Gabor filtreleri.
- Şekil: alan, çevre, solidity, eccentricity, Hu momentleri.

### Vektörden SONRA serbest
- scikit-learn sınıflandırıcıları: SVM, kNN, Random Forest, Logistic Regression, Gradient Boosting, MLP (sadece vektör üzerinde).
- Öznitelik ölçekleme, PCA, öznitelik seçimi, GridSearchCV, cross-validation.

> **Claude için talimat:** Bir öneri veya kod bu kuralı ihlal ediyorsa yazma; kullanıcıyı uyar. `requirements.txt` dosyasına derin öğrenme kütüphanesi ekleme. Emin olmadığın bir yöntem varsa önce sor.

## 3. Dosya Sistemi

```
banana-ripeness-classical-computer-vision/
├── CLAUDE.md                 # Bu dosya: proje kuralları ve rehberi
├── README.md                 # Kurulum, kullanım ve kısa sonuç özeti
├── requirements.txt          # Bağımlılıklar (DL kütüphanesi YOK)
├── .gitignore                # data/, results/ çıktıları, __pycache__, .venv vb.
│
├── data/                     # ⚠️ git'e eklenmez (sadece README/.gitkeep)
│   ├── raw/                  # Orijinal veri seti, klasör adları değiştirilmeden
│   │   ├── Green/            #   → unripe
│   │   ├── Semi-ripe/        #   → semi_ripe
│   │   ├── Ripe/             #   → ripe
│   │   └── Overripe/         #   → overripe
│   ├── processed/            # Ön işlenmiş görüntüler ve maskeler (opsiyonel önbellek)
│   └── features/
│       ├── features.csv      # Her satır = bir görüntü: META_COLUMNS (path, label, group_id, group_s2, split), TÜM öznitelikler
│       │                     #   Sütun önekleri: rgb_*, hsv_*, lab_*, spot_*, glcm_*, lbp_*, shape_*
│       ├── features_brightness_<k>[_origmask].csv  # Parlaklığı k ile çarpılmış görüntülerin öznitelikleri
│       │                     #   (dayanıklılık testi; _origmask: maske orijinal görüntüden)
│       └── features_expnorm[_brightness_<k>].csv   # Zemine göre parlaklık normalizasyonuyla (deney)
│
├── src/                      # Tüm kaynak kod
│   ├── __init__.py
│   ├── config.py             # Sabitler: sınıflar, görüntü boyutu, eşik değerleri, yollar, random seed
│   ├── io_utils.py           # Görüntü okuma/yazma, veri setini listeleme (CLASS_MAP, EXCLUDED_FILES),
│   │                         #   gruplar (dup_group, çekim grupları group_id / group_s2), ayrım (make_split, load_split)
│   ├── preprocess.py         # AŞAMA 1: resize, denoise (median/gaussian), beyaz dengesi, CLAHE,
│   │                         #   zemine göre parlaklık normalizasyonu (deney, kapalı)
│   ├── segment.py            # AŞAMA 2: muzu arka plandan ayırma → ikili maske
│   │                         #   HSV'de (S Otsu + hue aralığı) VEYA düşük V,
│   │                         #   morfoloji, en büyük kontur, delik doldurma
│   ├── color_spaces.py       # BGR → RGB / HSV / Lab dönüşümleri ve kanal aralıkları
│   │                         #   (her uzay için kanal adları, min-max değerleri, histogram aralığı)
│   ├── features.py           # AŞAMA 3: maske içinden öznitelik vektörü çıkarma
│   │                         #   color_features(img, mask, space) → seçilen uzayda kanal
│   │                         #     istatistikleri + kanal histogramları (rgb_/hsv_/lab_ önekli)
│   │                         #   spot_features → kahverengi leke oranı, sayısı, boyutu
│   │                         #   texture/shape → GLCM, LBP, şekil (ek öznitelikler)
│   ├── extract_features.py   # Tüm veri seti için 1→2→3'ü çalıştırır, features.csv üretir
│   │                         #   (3 renk uzayının öznitelikleri aynı CSV'de, önekle ayrılmış);
│   │                         #   --brightness k [--mask-from-original] ile parlaklık tabloları
│   ├── cross_val.py          # Train içi gruplu CV: out-of-fold tahmin, birleşik skor + kat std,
│   │                         #   aynı ölçütle hiperparametre araması (baseline, train, compare ortak)
│   ├── baseline.py           # AŞAMA 4.1: kural tabanlı baseline (leke → yeşil → ton eşikleri),
│   │                         #   eşikler yalnız train'den; train içinde gruplu 3-kat CV
│   ├── train.py              # AŞAMA 4: CSV'yi okur, birden çok sınıflandırıcıyı eğitir/karşılaştırır
│   │                         #   --feature-set rgb|hsv|lab|hsv+lab|all ile öznitelik grubu seçilir
│   ├── ablation.py           # AŞAMA 4.5: sabit öznitelik gruplarının (leke, renk oranı, doku,
│   │                         #   şekil) katkısı, 3 renk uzayında ekleyerek / birini çıkararak,
│   │                         #   aydınlatma dayanıklılığı + RF öznitelik önemi; hepsi train CV ile
│   ├── compare_color_spaces.py  # AŞAMA 5: RGB vs HSV vs Lab deneyi (ana derinlik deneyi)
│   │                         #   E1–E5, tek kanal, aydınlatma dayanıklılığı; hepsi train CV ile
│   │                         #   (test seti en sonda evaluate.py ile), tablo + figür üretir
│   ├── evaluate.py           # SON TEST (bir kez yapıldı, history [55]): dondurulmuş protokol (config.TEST_*),
│   │                         #   donma kontrolü, test skorları (tüm / mavi hariç), confusion matrix,
│   │                         #   classification report, yanlış örnekler, McNemar + Holm, test aydınlatması
│   │                         #   → results/test/ (git'te; --force olmadan yeniden çalışmaz)
│   ├── predict.py            # Tek görüntü için uçtan uca tahmin (CLI): ana model (models/all/
│   │                         #   best_model.joblib), etiket + güven + sınıf olasılıkları, uyarılar,
│   │                         #   --out figür, --json, --all-components (salkım modu)
│   ├── demo.py               # DEMO (sunum): tek görüntünün bütün görüntü işleme adımları + karar tek
│   │                         #   figürde (ön işleme, HSV, segmentasyon, leke/renk/LBP, kural yolu,
│   │                         #   olasılıklar); --steps her adım ayrı PNG, --json özet → results/demo/
│   └── visualize.py          # Rapor figürleri: --image (tek görüntünün ara aşamaları) ve --report
│                             #   (pipeline_*.png, spot_maps.png, dataset_examples.png, misclassified_examples.png; örnekler kuralla, yalnız train'den, hata örnekleri kayıtlı test tahminlerinden;
│                             #   config.REPORT_FIGURES'ı report/figures/'a kopyalar; test figürlerini results/test/ CSV'lerinden
│                             #   İngilizce yeniden çizer, test çalışmaz)
│
├── notebooks/                # Keşif ve deneme (rapora girecek grafikleri üretmek için)
│   ├── 01_color_space_exploration.ipynb   # Kanalların sınıfları ne kadar ayırdığı
│   ├── 02_segmentation_tuning.ipynb       # Eşik/morfoloji parametre denemeleri
│   ├── 03_feature_analysis.ipynb          # Öznitelik dağılımları, korelasyon, önem
│   └── 04_color_space_results.ipynb       # Aşama 5 sonuçlarının yorumu: eğitim CV ile test yan yana,
│                                          #   rapordaki sayılarla tutarlılık kontrolü (yalnız okur; history [60])
│
├── models/                   # Eğitilmiş model (.joblib) + scaler — git'e eklenmez
│
├── splits/
│   ├── sessions.csv          # Elle işaretlenmiş çekim aralıkları (label, start, end, kind: set/run) — git'te
│   └── split.csv             # Sabit train/test ayrımı (path, label, group_id, group_s2, split) — git'te
│
├── results/                  # Üretilen çıktılar
│   ├── figures/              # Pipeline görselleri, histogramlar, confusion matrix
│   ├── masks/                # Örnek segmentasyon maskeleri (kalite kontrolü için)
│   ├── metrics/              # Yalnız train CV: model_comparison_<set>.csv, baseline_*.csv,
│   │                         # color_space_{comparison,channels,robustness}.csv, ablation*.csv,
│   │                         # feature_importance.csv (git'e eklenmez, komutlarla yeniden üretilir)
│   └── test/                 # SON TEST (bir kez, history [55]; git'te): test_scores.csv, mcnemar.csv,
│                             # test_robustness.csv, confusion_*, classification_report.txt,
│                             # misclassified_*.png, run_info.json
│
├── report/                   # Akademik rapor
│   ├── report.md             # (veya report.tex / .docx) — ana rapor
│   ├── dataset_report.md     # İncelenen alternatif veri setleri ve neden kullanılamadıkları
│   └── figures/              # Rapordaki şekiller (git'te): visualize.py --report üretir/kopyalar
│
└── tests/                    # Basit birim testleri
    ├── test_config.py        # Sınıf/klasör eşlemesi ve eşik aralıkları tutarlı mı
    ├── test_dataset.py       # data/raw beklenen görüntü sayılarını içeriyor mu (veri yoksa atlanır)
    ├── test_io_utils.py      # Okuma, listeleme, yakın kopya grupları, train/test ayrımı
    ├── test_preprocess.py    # Boyutlandırma, beyaz dengesi, CLAHE, adım zinciri
    ├── test_segment.py       # Maske boş değil mi, doğru boyutta mı
    ├── test_features.py      # Vektör uzunluğu sabit mi, NaN yok mu
    ├── test_extract_features.py  # features.csv: sütun sırası, split.csv ile eşleşme, örnek maskeler
    ├── test_baseline.py      # Eşik seçimi, kural sırası, gruplu CV, yalnız train kullanımı
    ├── test_train.py         # Öznitelik seti seçimi, ortak CV katları, yalnız train kullanımı
    ├── test_cross_val.py     # Birleşik skor, out-of-fold tahmin, farklı doğrulama girdisi, arama
    ├── test_compare_color_spaces.py  # Kanal seçimi, deney tablosu, dayanıklılık ölçümü, figürler
    ├── test_ablation.py      # Deney listesi, grup eşlemesi, öznitelik önemi, ΔF1, uçtan uca
    ├── test_evaluate.py      # Son test (yalnız sentetik): McNemar, Holm, donma kontrolü, yalnız train
    ├── test_predict.py       # Tek görüntü tahmini: etiket/olasılık, uyarılar, salkım modu, CLI
    ├── test_visualize.py     # Rapor figürleri, örneklerin yalnız train'den seçilmesi, kopyalama
    └── test_demo.py          # Demo: ara adımların tutarlılığı, kural yolu, yalnız train eşikleri, CLI
```

### Veri akışı
```
data/raw/<klasör>/*.jpg
   └─(extract_features.py)─→ preprocess → segment → features
        └─→ data/features/features.csv  (+ results/masks/ örnekleri)
             ├─(train.py)─→ models/best_model.joblib + results/metrics/
             ├─(compare_color_spaces.py)─→ results/metrics/color_space_comparison.csv
             │                             + results/figures/color_space_*.png
             ├─(ablation.py)─→ results/metrics/ablation*.csv, feature_importance.csv
             │                 + results/figures/ablation_*.png, feature_importance.png
             ├─(evaluate.py)─→ results/test/ (son test, bir kez)
             └─(visualize.py --report)─→ report/figures/ (pipeline şekilleri + sonuç figürlerinin kopyası)
```

## 4. Pipeline Ayrıntıları (Varsayılan Tasarım)

### Aşama 1 — Ön İşleme (`preprocess.py`)
1. Sabit boyuta getirme (uzun kenar 256 px, en-boy oranı korunur). Veri seti zaten 256×256 olduğu için büyütme yapılmaz; büyütmek bilgi eklemez. Bu adım esas olarak `predict.py`'ye verilen dış görüntüler içindir.
2. Gürültü azaltma: Median blur (k=3; 256 px'te daha büyük kernel küçük lekeleri siler) — tuz-biber gürültüsünde kenarları korur.
3. Beyaz dengesi: **Zemin referanslı** gray-world — farklı ışık koşullarındaki renk kaymasını azaltır. Kazanç yalnızca doygunluğu düşük zemin piksellerinden (`S < WB_BG_S_MAX`, beyaz kâğıt) hesaplanır. Tüm görüntüden hesaplanan klasik gray-world, muzun sarı/yeşil rengi yüzünden zemini maviye boyuyordu ve bu etki sınıfa göre değişiyordu (history.txt [16]).
4. Kontrast: Lab L kanalına CLAHE — kodda var ama **kapalı** (`USE_CLAHE = False`). Gölgeleri koyulaştırıp `V < DARK_V_MAX` koşuluyla maskeye sokuyordu (gölgesi sızan `Ripe` görüntü 2 → 13); segmentasyona katkısı görülmedi (history.txt [18]).
5. Zemine göre parlaklık normalizasyonu (`normalize_exposure`, beyaz dengesinden sonra): zeminin medyan V'si `EXPOSURE_TARGET_V`'ye (196, train medyanı) getirilir. **Yalnız deney, ana zincirde kapalı** (`USE_EXPOSURE_NORM = False`): karanlıktaki çöküşü gideriyor ama normal ışıkta skoru küçük ve tutarlı biçimde düşürüyor (en iyi model 0,941 → 0,926; history [50]). `extract_features --exposure-norm` ile ayrı tablolar üretilir.

### Aşama 2 — Segmentasyon (`segment.py`)
1. HSV'ye dönüştür; renkli muz piksellerinin doygunluğu (S) arka plandan yüksektir → S kanalına **Otsu** eşikleme, hue aralığı (yeşil–sarı–kahverengi) ile birlikte (VE). Otsu eşiğinin tabanı `SEG_S_MIN` (20): Otsu her zaman iki grup varsaydığı için muz olmayan düz zeminde kâğıdı muz sayıyordu. Hue aralığı mavi zeminli kareleri (`Green_176`–`186`) de dışarıda tutar.
2. **Koyu piksel koşulu (VEYA):** `V < DARK_V_MAX` (60). `Overripe` sınıfındaki siyahlaşmış muzların doygunluğu düşüktür; yalnız S kullanılırsa maske parçalanır.
3. Morfolojik **opening** (gürültü) + **closing** (boşluk) + delik doldurma (kahverengi lekeler maskeden düşmesin diye kritik).
4. Connected components → **en büyük bileşen** = muz.
5. Karşılaştırma (rapor için): yalnız S Otsu + hue kuralı ile koyu piksel koşulu eklenmiş kural yan yana gösterilir.

> **`DARK_V_MAX` neden 60?** Tüm veri setinde, yalnızca S + hue kuralına göre maskesi %20'den fazla büyüyen görüntü sayısı ölçüldü. 60'ta `Overripe`'ta 77 (siyah bölgeler geri kazanılıyor), `Ripe`'ta 2 (gölge sızıntısı). 80'de ise sırasıyla 88 ve 39, yani fazladan kazanç az, gölge sızıntısı çok. Tam ön işlemeyle (beyaz dengesi, CLAHE'siz) yeniden ölçüldü: 60'ta `Overripe` 60 / `Ripe` 2, 70'te `Ripe` 13; 60 korundu (history.txt [18]). Bütün ölçümler `notebooks/02_segmentation_tuning.ipynb`'de yeniden üretilir.
>
> **Bilinen kısıt:** Bazı `Overripe` muzlarda kenara denk gelen gri-beyaz küflü bölgeler ne renkli ne koyu olduğu için maskeden düşebilir (ör. `Overripe_203`).

> Segmentasyon **her deneyde HSV'de ve aynı parametrelerle** yapılır. Böylece Aşama 5'teki renk uzayı karşılaştırmasında maskeler sabit kalır; fark yalnızca öznitelik çıkarılan renk uzayından gelir.

### Aşama 3 — Öznitelik Çıkarma (`features.py`) — SADECE maske içi pikseller

**A) Renk uzayına bağlı öznitelikler** — her uzay için **aynı şablonla** çıkarılır (adil karşılaştırma için):

| Öznitelik | RGB (`rgb_*`) | HSV (`hsv_*`) | Lab (`lab_*`) |
|---|---|---|---|
| Kanal ortalaması | R, G, B | H (**ortalama ton**), S, V | L, a*, b* |
| Kanal std + medyan | R, G, B | H, S, V | L, a*, b* |
| Kanal histogramı (normalize, kanal başı 16 bin, aralık train muz piksellerinin %1–%99'u: `config.HIST_RANGES`) | 3×16 | 3×16 | 3×16 |

Her uzayda vektör boyutu eşittir (3 kanal × (3 istatistik + 16 bin) = **57**). Böylece başarı farkı boyuttan değil, renk temsilinden kaynaklanır.

Dikkat: Hue döngüsel bir değişkendir (0 ve 179 komşudur). Ortalama ton için **dairesel ortalama** kullan (`atan2(mean(sin h), mean(cos h))`). Muzda kırmızıya yakın ton nadir olduğu için fark küçük olabilir ama raporda belirtilmeli. Siyahlaşmış muzlarda S ve V çok düşük olduğundan hue güvenilmezdir; bu örnekleri V/L ve leke öznitelikleri ayırır.

**B) Renk uzayından bağımsız (sabit) öznitelikler:**

| Grup | Öznitelikler | Neden |
|---|---|---|
| **Kahverengi leke analizi** | Leke alanı oranı (leke pikseli / muz pikseli), leke sayısı, ortalama leke boyutu (muz alanına oranlı) | Olgun vs aşırı olgun ayrımının en güçlü göstergesi |
| Renk oranları | Yeşil piksel oranı, sarı piksel oranı | Ham vs yarı olgun vs olgun için yorumlanabilir gösterge |
| Doku (GLCM) | Contrast, homogeneity, energy, correlation, dissimilarity | Kabuk yüzeyindeki bozulma |
| Doku (LBP) | Uniform LBP histogramı (P=8, R=1 → 10 bin) | Yerel doku desenleri |
| Şekil | Solidity, eccentricity, extent (maske alanı / sınırlayıcı kutu alanı) | Deformasyon. Ham alan kullanılmaz: kamera mesafesi sınıfa göre değişiyor (Bölüm 1.1) |

Kahverengi leke tanımı (HSV, OpenCV ölçeği): H ∈ [5, 25), düşük–orta V (V < 120) ve soluk (S < 210) **veya** çok düşük V (V < 60) ama koyu doygun yeşil değil (H ≥ 30 ve S ≥ 120 değil; `SPOT_DARK_GREEN_H_MIN`, ton aralığından ayrı). Üst sınır 30'dan 25'e indirildi: loş çekilmiş `semi_ripe` `.jpeg` grubunda sarı kabuk (H 22–28) leke sayılıyordu (history [25], [32]). Doygunluk koşulları gölgeyi dışlar: gölge V'yi düşürür, H ve S'yi korur (history [23]). Eşikler `config.py`'de tutulur ve notebook 03'te veriyle kontrol edilir.

**Veri setindeki gözlem** (yalnız train, çekim gruplarına göre ayrım, 651 görüntü; güncel ön işleme, maskeler ve `features.py` eşikleriyle sınıf medyanları; history.txt [32], [41]):

| Sınıf | Ortalama ton (H, 0–179, dairesel) | Leke oranı |
|---|---|---|
| `unripe` | 35,0 | 0,04 |
| `semi_ripe` | 26,7 | 0,09 |
| `ripe` | 22,2 | 0,12 |
| `overripe` | 18,8 | 0,89 |

Leke oranı `overripe`'ı net ayırır; `semi_ripe`–`ripe` ayrımında ton daha bilgilendirici görünüyor. Leke oranı ilk ölçümlerde olgunlukla düzenli artmıyordu (`semi_ripe` > `ripe`): gölge ([23]) ve loş `.jpeg` grubunun sarı kabuğu ([25]) leke sayılıyordu. İki düzeltmeden sonra sıra ham < yarı olgun < olgun < aşırı olgun. Sınırlar bu sıraya bakılarak seçilmedi ([32]).

> **Bilinen kısıtlar (bilinçli olarak çözülmedi, history [52]):**
> - **Gölgeli kenar şeridi leke sayılıyor** ([33]): bazı ham/yarı olgun muzlarda leke oranı yapay yükseliyor (train örnekleri: `Green_212` 0,20, `Green_150` 0,13, `Semi_ripe_178` 0,07). Baseline'ın aşırı olgun eşiğinin (0,44) çok altında. Raporda 3.4'te kısıt, bölüm 5'te hata analizi.
> - **GLCM'nin iki mesafesi (1 ve 3) neredeyse aynı** ([21], |r| > 0,97): fazlalık; öznitelik seçimi yapılmadı, ikisi de tutuldu. Doku grubunun katkısı zaten küçük (ablation [46]).
> - İkisi de test görülmeden bırakıldı; testten sonra da değiştirilmez.

Vektör uzunluğu **her görüntü için sabit** olmalı; NaN çıkmamalı (boş maske durumunu ele al).

### Aşama 4 — Sınıflandırma (`train.py`)
1. **Baseline:** Kural tabanlı sınıflandırıcı (ör. yeşil oranı, ortalama ton ve leke oranı eşikleri) — ML olmadan ne kadar gidilebildiğini gösterir.
2. **ML modelleri:** SVM (RBF), kNN, Random Forest, Logistic Regression.
3. `StandardScaler` + `Pipeline`, **çekim gruplarına göre** train/test ayrımı (~%80/%20; test her sınıfta bütün S2 gruplarından, en az 2 grup, ±2 görüntü, seed ile) ve **3-fold** `StratifiedGroupKFold` (train'de `overripe` yalnız 3 bölüm); hiperparametreler `cross_val.search` ile, birleşik out-of-fold F1-macro'ya göre ve `config.MODEL_PARAM_GRIDS` ızgarasında seçilir (sınır yönünde genişletilmiş, LogReg `alpha = 1/C`; history [51]). Grup = `group_id` (S1); `--groups group_s2` ile S2 duyarlılık analizi. Aynı muz veya aynı çekim ortamı train ve test'e dağılırsa başarı yapay olarak yükselir (history [38]). Tüm modeller ve eşik ayarları yalnızca train kısmında seçilir. Ayrım bir kez üretilip `splits/split.csv`'de sabitlenmiştir (git'te); kod onu `io_utils.load_split()` ile okur, yeniden hesaplamaz. Ön işleme, segmentasyon ve öznitelik eşikleri ayrımdan önce tüm veriyle (gözle, fiziksel gerekçeyle) seçildi; yalnız train ile tekrarlanan ölçümlerde aynı sonucu verdi (history [27]).
4. Random Forest ile **öznitelik önem analizi** → hangi öznitelik grubunun işe yaradığı rapora girer.
5. **Ablation (`ablation.py`):** sabit öznitelikler alt gruplara bölünür (`config.ABLATION_GROUPS`: leke, renk oranı, doku, şekil) ve üç renk uzayının her birinde iki tasarım koşulur: **ekleyerek** (renk → + leke → + renk oranı → + doku → + şekil) ve **birini çıkararak** (renk + bütün gruplardan biri eksik; ΔF1 = F1(tümü) − F1(tümü − grup), ekleme sırasından bağımsız). Her set için aydınlatma dayanıklılığı da ölçülür. Ayrıca **parlaklık kanalı deneyi** (`config.LUMINANCE_EXPERIMENTS`): HSV'den V, Lab'dan L çıkarılınca aydınlatma dayanıklılığı (history [48]); **zemine göre parlaklık normalizasyonu deneyi** (`--exposure-only`, `config.EXPOSURE_EXPERIMENTS`): aynı setler mevcut ve normalize edilmiş tablolarla (history [50]). Ölçüt ve CV, Aşama 5 ile aynıdır (yalnız train).

### Aşama 5 — Renk Uzayı Karşılaştırma Deneyi (`compare_color_spaces.py`) — ANA DERİNLİK DENEYİ

**Soru:** Aynı segmentasyon, aynı öznitelik şablonu ve aynı sınıflandırıcılar kullanıldığında, öznitelikleri RGB, HSV veya Lab'dan çıkarmak sınıflandırma başarısını nasıl etkiler?

**Deney protokolü (adil karşılaştırma için hepsi sabit):**
- Aynı maskeler (HSV segmentasyonu), aynı gruplu train/test ayrımı, aynı `SEED`.
- Aynı öznitelik şablonu ve aynı vektör boyutu (Aşama 3-A).
- Aynı modeller: SVM (RBF), kNN, Random Forest, Logistic Regression; aynı hiperparametre ızgarası.
- Metrikler: accuracy, F1-macro; **3-fold stratified-group CV, birleşik out-of-fold skor** (her görüntü kendisini görmemiş modelle tahmin edilir, F1 tek seferde hesaplanır) + katlar arası std; ayrı test seti skoru **iki biçimde**: tüm test (167, ana sonuç) ve mavi zemin hariç (156, ek sonuç; `config.BLUE_BACKGROUND_FILES`). Karar test görülmeden verildi (history [42]).

**Deney konfigürasyonları:**

| # | Öznitelik seti | Amaç |
|---|---|---|
| E1 | Sadece `rgb_*` | Referans (ham renk temsili) |
| E2 | Sadece `hsv_*` | Ton/doygunluk/parlaklık ayrımının etkisi |
| E3 | Sadece `lab_*` | Algısal olarak düzgün uzayın etkisi |
| E4 | `hsv_*` + `lab_*` | Uzayların birleşmesi ek bilgi katıyor mu? |
| E5 | E1/E2/E3 + sabit öznitelikler (leke, doku, şekil) | Renk uzayı farkı, ek öznitelikler varken de sürüyor mu? |

**Ek analizler (raporu güçlendirir):**
1. **Aydınlatma dayanıklılığı testi:** Test görüntülerinin parlaklığı yapay olarak değiştirilir (V/L ölçekleme veya gamma: 0.6, 0.8, 1.2, 1.4). Model orijinal veride eğitilir, değiştirilmiş veride test edilir. Beklenti: RGB'de başarı daha fazla düşer, çünkü RGB'de renk ve parlaklık iç içedir; HSV'de H, Lab'da a*/b* parlaklıktan büyük ölçüde ayrıdır. (Notebook 01: ışık şiddeti ölçeklemesinde H ve S hiç değişmez; Lab'da yalnız ton açısı atan2(b*, a*) değişmez, a*/b* yaklaşık k^0,8 ile ölçeklenir — rapor 3.2.)
2. **Tek kanal analizi:** Her kanal (R, G, B, H, S, V, L, a*, b*) tek başına kullanılarak hangi kanalın en ayırt edici olduğu gösterilir.
3. **Sınıf ayrışma görselleştirmesi:** Her uzay için kanal ortalamalarının sınıflara göre kutu grafikleri (boxplot) ve 2B dağılım grafikleri (ör. H–S, a*–b*, R–G).
4. **İstatistiksel karşılaştırma:** 3 katlı CV yalnız 3 eşleştirilmiş skor verir, Wilcoxon p < 0,05'e ulaşamaz (rapor 3.7). Bu yüzden CV skorları betimsel verilir; anlamlılık test setinde kesin McNemar + Holm ile sınanır (`evaluate.py`, `config.TEST_MCNEMAR_PAIRS`).

**Çıktılar:**
- `results/metrics/color_space_comparison.csv` → satır = (deney, model), sütunlar = birleşik CV accuracy, F1-macro, F1'in katlar arası std'si, seçilen ayarlar (yalnız train).
- `results/metrics/color_space_channels.csv` (tek kanal), `color_space_robustness.csv` (parlaklık seviyesine göre, iki maske seçeneği).
- `results/figures/color_space_bar.png` (gruplu çubuk grafik, hata çubuklarıyla), `color_space_channels.png`, `color_space_robustness.png` (çizgi grafik), `channel_boxplots_*.png` (notebook 01).
- Test sonuçları ayrı: `results/test/` (`evaluate.py`; `test_scores.csv`, `mcnemar.csv`, `test_robustness.csv`, karışıklık matrisleri).

**Sonuç (history [53], [55]):** Train CV'de Lab 0,933 > HSV 0,900 > RGB 0,776 (en iyi modeller); testte HSV 0,721 > RGB 0,709 > Lab 0,684, hiçbir fark anlamlı değil (McNemar + Holm). Görüntü karartıldığında dayanıklılık sırası train'de ve testte RGB < HSV < Lab; çöküşün ana kaynağı V/L kanalı (history [48]).

> **Claude için talimat:** Sonucu önceden varsayma. Beklenti (HSV/Lab > RGB) bir hipotezdir; veri tersini gösterirse olduğu gibi raporla ve nedenini tartış (ör. kontrollü ışıkta çekilmiş veri setinde RGB de iyi sonuç verebilir).

## 5. Komutlar

```bash
# Kurulum
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Veri seti özeti + data/processed/dataset_index.csv (path, label, dup_group, group_id, group_s2)
python -m src.io_utils
# Train/test ayrımı: splits/split.csv zaten git'te; YENİDEN ÜRETME (--force gerekir)
# python -m src.io_utils --make-split

# Öznitelik çıkarma (tüm veri seti)
python -m src.extract_features --data data/raw --out data/features/features.csv --save-masks 20

# Kural tabanlı baseline (yalnız train, gruplu 3-kat CV; --groups group_s2 ile S2)
python -m src.baseline --features data/features/features.csv --out results/

# Eğitim + model karşılaştırma (öznitelik seti seçilebilir)
python -m src.train --features data/features/features.csv --feature-set all --out models/
#   → models/<set>/<model>.joblib + best_model.joblib, results/metrics/model_comparison_<set>.csv

# Renk uzayı karşılaştırma deneyi (E1–E5 + tek kanal + dayanıklılık testi; yalnız train CV)
# Önce parlaklık tabloları (k = 0.6, 0.8, 1.2, 1.4; her biri iki maske seçeneğiyle):
#   python -m src.extract_features --brightness 0.6
#   python -m src.extract_features --brightness 0.6 --mask-from-original
python -m src.compare_color_spaces --features data/features/features.csv --out results/

# Ablation + öznitelik önemi (yalnız train CV; parlaklık tabloları gerekir, --skip-robustness ile atlanır)
python -m src.ablation --features data/features/features.csv --out results/
#   --luminance-only: yalnız parlaklık kanalı deneyi (V/L çıkarılınca aydınlatma)
#   --exposure-only: yalnız zemine göre parlaklık normalizasyonu deneyi; önce tablolar:
#     python -m src.extract_features --exposure-norm
#     python -m src.extract_features --exposure-norm --brightness 0.6   # 0.8, 1.2, 1.4 için de

# Değerlendirme ve figürler
# Son test: YAPILDI (history [55]), sonuçlar results/test/. Yeniden ÇALIŞTIRMA (--force gerekir)
# python -m src.evaluate
python -m src.visualize --image data/raw/Ripe/Ripe_1.jpg --out results/figures/   # tek görüntü
python -m src.visualize --report       # rapor şekilleri → report/figures/ (önce diğer betikler)

# Tek görüntü tahmini (ana model: models/all/best_model.joblib)
python -m src.predict --image path/to/banana.jpg
#   --out results/predictions/x.png (ara aşama figürü), --json, --all-components (salkım)

# Demo (sunum): bütün görüntü işleme adımları + karar tek figürde → results/demo/
python -m src.demo --image data/raw/Ripe/Ripe_1.jpg
#   --steps (her adım ayrı PNG), --json (özet), --out <klasör>, --all-components

# Testler
pytest tests/
```

`requirements.txt` içeriği: `opencv-python`, `numpy`, `scipy`, `scikit-image`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `joblib`, `tqdm`, `pytest`, `jupyter`.

## 6. Kodlama Kuralları

- Python 3.10+, her fonksiyonda type hint ve kısa docstring (docstring'de **hangi yöntemin neden** kullanıldığı yazsın — rapor yazarken işe yarar).
- **Kod dili İngilizce** (`src/`, `tests/`): yorumlar, docstring'ler, terminal çıktıları, hata/uyarı mesajları ve figür yazıları (history [69]). İstisna: CSV'ye yazılan eski tanımlayıcı değerler (`ekle`/`çıkar`, `mevcut`/`normalize`, `değişmiş`/`orijinal`, `"… + sabit"`) — kodda sabit olarak tanımlıdır, ekranda İngilizce gösterilir. Notebook'lar Türkçe.
- Tüm sabit sayılar (eşikler, kernel boyutları, bin sayıları) `config.py` içinde; kod içine gömme.
- OpenCV görüntüleri BGR okur — dönüşümlerde buna dikkat et; içeride tutarlı olarak **BGR** kullan, sadece matplotlib ile gösterirken RGB'ye çevir.
- OpenCV'de Hue 0–179 aralığındadır (0–360 değil); eşikleri buna göre yaz.
- `random_state` / seed her yerde `config.SEED` ile sabit (tekrarlanabilirlik).
- Her aşama fonksiyonu saf (pure) olsun: görüntü al → sonuç döndür; dosya yazma işi `extract_features.py`/`visualize.py`'de.
- Büyük dosyaları (veri, model) git'e ekleme.

## 7. Rapor Gereksinimleri (ÖNEMLİ)

Raporda **metodoloji ayrıntılı** anlatılmalı. Her adım için: *ne yapıldı, neden bu yöntem seçildi, parametreler ne, alternatiflere göre etkisi ne.*

Önerilen bölümler:
1. **Giriş** — Problem, motivasyon, derin öğrenme yasağının çerçevesi.
2. **Veri Seti** — Kaynak, sınıf tanımları, sınıf dağılımı (tablo/bar grafik), örnek görüntüler, çıkarılan dosyalar, yakın kopyalar ve gruplu train/test ayrımı, çekim yanlılığı.
3. **Metodoloji**
   - 3.1 Ön işleme — her adımın öncesi/sonrası görseli.
   - 3.2 Renk uzayları — RGB, HSV ve Lab'ın tanımı, dönüşüm formülleri, her birinin renk ve parlaklığı nasıl temsil ettiği; OpenCV değer aralıkları (H: 0–179, Lab 8-bit ölçekleme).
   - 3.3 Segmentasyon — neden HSV'de yapıldığı, Otsu eşiği, siyah muzlar için V koşulu, morfoloji adımları, başarılı ve başarısız maske örnekleri.
   - 3.4 Öznitelik çıkarma — ortalama ton (dairesel ortalama), renk histogramı, kahverengi leke oranı ve ek özniteliklerin formülü/tanımı ve gerekçesi (GLCM ve LBP'nin matematiksel tanımı dahil).
   - 3.5 Öznitelik vektörü — her uzay için aynı şablon, toplam boyut, normalizasyon.
   - 3.6 Sınıflandırma — kullanılan modeller, hiperparametre arama, cross-validation.
   - 3.7 Renk uzayı karşılaştırma deney tasarımı — sabit tutulanlar, E1–E5 konfigürasyonları, dayanıklılık testi.
4. **Deneyler ve Sonuçlar**
   - 4.1 Model karşılaştırma tablosu, confusion matrix, öznitelik önem grafiği.
   - 4.2 **Renk uzayı karşılaştırması** — sonuç tablosu, gruplu çubuk grafik, kanal bazlı boxplot'lar, tek kanal analizi.
   - 4.3 **Aydınlatma dayanıklılığı** — parlaklık değişimine göre başarı grafiği.
   - 4.4 Ablation sonuçları.
   - 4.5 **Test seti (tek değerlendirme)** — test skorları (tüm / mavi hariç), karışıklık matrisleri, McNemar, test aydınlatması (history [55]).
   - 4.6 **Tartışma** — hangi uzay neden daha iyi/kötü; renk–parlaklık ayrımının rolü; bulguların renk uzayı teorisiyle tutarlılığı; train CV ile test arasındaki fark.
5. **Hata Analizi** — Yanlış sınıflanan örnekler ve nedenleri (ışık, gölge, `semi_ripe`–`ripe` sınır belirsizliği).
6. **Sonuç ve Gelecek Çalışmalar.**
7. **Kaynaklar** — veri seti (Ferdaus vd., Mendeley Data, 2024) ve makalesi (Ferdaus vd., *Data in Brief*, 2025), Otsu (1979), Haralick (1973) GLCM, Ojala (2002) LBP, Zuiderveld (1994) CLAHE vb.

> **Claude için talimat:** Yeni bir aşama veya parametre eklediğinde, raporun ilgili metodoloji bölümüne girecek 2–4 cümlelik gerekçeyi de öner ve gerekiyorsa `visualize.py` ile ilgili figürü üret.

## 8. Önerilen Çalışma Sırası

1. [x] Repo iskeleti, `requirements.txt`, `.gitignore`, `config.py`
2. [x] Veri setini `data/raw/` altına yerleştir, sınıf dağılımını ve kopyaları kontrol et
   - [x] `io_utils.py` — görüntü okuma, listeleme, `group_id`
   - [x] Sabit train/test ayrımı (`splits/split.csv`), çekim gruplarına göre (`splits/sessions.csv`)
3. [x] `notebooks/01` — renk uzayı keşfi
4. [x] `preprocess.py` + `segment.py` → 20–30 görüntüde maskeleri gözle kontrol et
5. [x] `features.py` + `extract_features.py` → `features.csv`
6. [x] Kural tabanlı baseline (`baseline.py`; train CV 0,936, test 0,736 — history [55])
7. [x] `train.py` + `evaluate.py` → model karşılaştırması; son test bir kez yapıldı (history [55]: test F1 ana model 0,750, baseline 0,736; train CV ~0,94). Sonuçlar değiştirilmez.
8. [x] `compare_color_spaces.py` → RGB vs HSV vs Lab (E1–E5) + aydınlatma dayanıklılığı testi (train CV; test sonucu `evaluate.py` ile, history [55])
9. [x] Ablation + öznitelik önemi (`ablation.py`; 3 renk uzayı, ekleyerek / birini çıkararak + aydınlatma, train CV)
10. [x] `visualize.py` ile rapor figürleri (17 şekil, `report/figures/`) ve `predict.py` (history [58])
11. [ ] Rapor yazımı — `report/report.md` tamam (metin [56], şekiller [58]); kalan: IEEE taslağı (`report/ieee_report*.tex`: Sonuçlar / Sonuç boş, ızgara tablosu eski)

## 9. Sık Karşılaşılan Sorunlar

- **Kahverengi lekeler maskeden düşüyor** → closing kernel'ını büyüt + `fill holes` uygula; leke analizini maske içinde yap.
- **Siyah muzun maskesi parçalı veya boş** → `V < DARK_V_MAX` koşulu çalışıyor mu kontrol et. Düşük V + düşük S piksellerini gölge diye **dışlama**: bu veri setinde onlar siyah muzdur.
- **Gölge maskeye giriyor** (özellikle `Ripe`) → `DARK_V_MAX`'ı düşür; gölgelerin V'si çoğunlukla siyah muzdan yüksektir.
- **Beyaz/gri arka plan sarı muzla karışıyor** → S kanalı eşiği yetmezse Lab b* kanalını da kullan.
- **Başarı şüpheli derecede yüksek** → ayrımın ve CV'nin çekim gruplarıyla (`group_id`) yapıldığını ve öznitelikleri yalnızca maske içinden aldığını doğrula. Kontrol: train'deki her görüntünün öznitelik uzayındaki en yakın komşusu aynı sınıfta ve dosya numarası yakın mı (history [38]).
- **Lab değerleri beklenenden farklı** → OpenCV 8-bit Lab'da L 0–255'e ölçeklenir, a* ve b* 128 merkezlidir; raporda gerçek aralıklara çevirerek anlat.
- **Dış görüntüde birden fazla muz (salkım)** → veri setinde yok, yalnızca `predict.py` için geçerli: `--all-components` en büyük bileşen yerine alanı `MIN_COMPONENT_AREA_RATIO`'nun üstündeki tüm bileşenleri birleştirir (`segment.large_components`; varsayılan davranış ve `features.csv` değişmez).
