# Banana Ripeness Classification — Classical Computer Vision

Muz fotoğraflarından olgunluk seviyesini (`unripe` / `semi_ripe` / `ripe` / `overripe`) sınıflandıran sistem.
Öznitelik vektörüne kadar **yalnızca klasik görüntü işleme** (HSV segmentasyonu, renk histogramları,
kahverengi leke analizi, GLCM, LBP) kullanılır; sınıflandırma scikit-learn ile yapılır.
Ana deney: RGB, HSV ve Lab renk uzaylarının sınıflandırma başarısına etkisi.

## Veri Seti

*Banana Ripeness Detection Dataset*: açık renkli düz zeminde tek muz içeren, 256×256 boyutunda
820 görüntü, 4 dengeli sınıf. Aynı görüntünün iki farklı sınıfta yer aldığı bir çift çıkarıldığı
için 818 görüntü kullanılır.

Veri setinde aynı muzun aynı gün birkaç yönden çekildiği setler ve birkaç muzun aynı ortamda
dönüşümlü çekildiği bölümler vardır. Train/test ayrımı ve çapraz doğrulama bu çekim gruplarına
göre yapılır (`splits/sessions.csv`, `splits/split.csv`); aksi hâlde aynı muz iki tarafa da düşer
ve başarı yapay olarak yükselir.

| Klasör | Sınıf | Görüntü |
|---|---|---|
| `Green` | `unripe` | 212 |
| `Semi-ripe` | `semi_ripe` | 204 |
| `Ripe` | `ripe` | 201 |
| `Overripe` | `overripe` | 203 |

Kaynak: BananaImageBD v2, Ferdaus vd. (2024), Mendeley Data, [10.17632/ptfscwtnyz.2](https://doi.org/10.17632/ptfscwtnyz.2), CC BY 4.0.

Veri git'e eklenmez. Çalıştırmadan önce zip'teki dört klasörü `data/raw/` altına kopyalayın
(ayrıntı: [data/README.md](data/README.md)).

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

> Şu an çalışanlar: veri okuma (`src.io_utils`), ön işleme (`src.preprocess`), segmentasyon (`src.segment`), öznitelik çıkarma (`src.features`, `src.extract_features`), kural tabanlı baseline (`src.baseline`), ML eğitimi (`src.train`), renk uzayı karşılaştırması (`src.compare_color_spaces`), ablation ve öznitelik önemi (`src.ablation`) ve testler. Diğer modüller henüz iskelet
> hâlindedir; komutları hedeflenen arayüzü gösterir.

```bash
python -m src.io_utils          # veri seti özeti, data/processed/dataset_index.csv
python -m src.extract_features --data data/raw --out data/features/features.csv --save-masks 20
python -m src.baseline --features data/features/features.csv --out results/
python -m src.train --features data/features/features.csv --feature-set all --out models/
for k in 0.6 0.8 1.2 1.4; do                 # aydınlatma testi için parlaklık tabloları
  python -m src.extract_features --brightness $k
  python -m src.extract_features --brightness $k --mask-from-original
done
python -m src.compare_color_spaces --features data/features/features.csv --out results/
python -m src.ablation --features data/features/features.csv --out results/
python -m src.extract_features --exposure-norm  # deney: zemine göre parlaklık normalizasyonu
for k in 0.6 0.8 1.2 1.4; do python -m src.extract_features --exposure-norm --brightness $k; done
python -m src.ablation --exposure-only
python -m src.evaluate --model models/all/best_model.joblib --features data/features/features.csv
python -m src.predict --image path/to/banana.jpg
pytest tests/
```

## Proje Yapısı

- `src/` — pipeline kodu (ön işleme → segmentasyon → öznitelik → sınıflandırma)
- `data/` — veri seti, öznitelik CSV'leri (git'e eklenmez)
- `splits/split.csv` — sabit train/test ayrımı (gruplu, stratified; herkes aynı test setini kullanır)
- `notebooks/` — keşif ve parametre ayarlama
- `results/` — figürler, örnek maskeler, metrikler
- `report/` — akademik rapor

## Sonuçlar

_Deneyler tamamlandığında eklenecek._
