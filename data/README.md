# data/

Veri dosyaları git'e eklenmez; yalnızca klasör yapısı tutulur.

Kaynak: BananaImageBD v2, Ferdaus vd. (2024), Mendeley Data, [10.17632/ptfscwtnyz.2](https://doi.org/10.17632/ptfscwtnyz.2), CC BY 4.0.

## Veri setini yerleştirme

`Banana Ripeness Detection Dataset.zip` dosyasını açıp içindeki dört sınıf klasörünü, **adlarını
değiştirmeden**, `data/raw/` altına kopyalayın. Ardından `pytest tests/test_dataset.py` ile
görüntü sayılarını doğrulayın.

| Klasör (`data/raw/`) | Proje sınıfı | Görüntü | Kullanılan |
|---|---|---|---|
| `Green` | `unripe` | 212 | 212 |
| `Semi-ripe` | `semi_ripe` | 204 | 203 |
| `Ripe` | `ripe` | 201 | 200 |
| `Overripe` | `overripe` | 203 | 203 |
| **Toplam** | | **820** | **818** |

`Semi-ripe/Semi_ripe_81.jpg` ile `Ripe/Ripe_6.jpg` aynı görüntünün iki farklı etiketle
kaydedilmiş hâlidir; silinmez, kod tarafından atlanır (`EXCLUDED_FILES`). Klasör → sınıf
eşlemesi `src/config.py` içindeki `CLASS_MAP`'tedir.

## Klasörler

- `raw/` — orijinal görüntüler (değiştirilmez).
- `processed/` — `dataset_index.csv` (kullanılan görüntüler, etiket, yakın kopya grubu `dup_group`,
  çekim grupları `group_id` / `group_s2`) ve opsiyonel
  ön işleme/maske önbelleği.
- `features/` — `features.csv`, parlaklık testi kopyaları (`features_brightness_*.csv`) ve zemine
  göre parlaklık normalizasyonu deneyinin tabloları (`features_expnorm*.csv`). Hepsi
  `python -m src.extract_features` ile yeniden üretilir (komutlar: `README.md`).
