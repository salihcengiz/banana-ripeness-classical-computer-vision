# Alternatif Veri Seti İncelemesi

Bu belge, projenin mevcut veri seti (BananaImageBD) yerine kullanılabilecek veri setlerinin
incelenmesini ve neden kullanılamadıklarını kaydeder. Yeni bir veri seti incelendikçe sonuna
eklenir.

## Neden alternatif arandı?

BananaImageBD'nin görüntüleri ayrıntılı incelendiğinde, aynı muzun aynı gün farklı yönlerden
çekilmiş 4–6 karesinin ve aynı çekim ortamında (zemin, ışık, kamera) dönüşümlü çekilmiş
muzların ardışık dosya numaralarıyla sıralandığı görüldü. Piksel düzeyinde yakın kopya
gruplaması (`group_id`) bunları yakalamıyordu. Bu kareler train ve test'e dağıldığı için ML
modellerinin başarısı yapay olarak yüksek çıkıyordu:

| Gruplama | Baseline (3 kural) | SVM | Random Forest | LogReg |
|---|---|---|---|---|
| Piksel düzeyinde yakın kopya (eski `group_id`, şimdi `dup_group`) | 0,89 | 0,97 | 0,96 | 0,97 |
| Gün setleri + çekim bölümleri (S1) | 0,92 | 0,79 | 0,91 | 0,82 |

*F1-macro, train içinde gruplu çapraz doğrulama, katların ortalaması (ilk satır eski ayrım, 5
kat; S1 satırı yeni ayrım, 3 kat). O zamanki ölçümlerdir; ayrıntı: history.txt [37], [38], [41].*

Projenin son ölçütüyle (birleşik out-of-fold F1-macro, genişletilmiş ızgara; history [53]) S1
ayrımında train CV: baseline 0,936, SVM 0,826, Random Forest 0,943, LogReg 0,853. Aynı modellerin
tek test değerlendirmesi: 0,736 / 0,733 / 0,750 / 0,734 (history [55]). Testteki düşüşün nedeni
sızıntı değil, eğitimde görülmemiş bir `overripe` çekim bölümüdür (`report/report.md` bölüm 5).

Amaç, muz kimliği bilinen ya da sızıntısız ayrımı hazır olan bir veri seti bulmaktı.

## Değerlendirme ölçütleri

Bir veri setinin bu projede kullanılabilmesi için:

1. **Klasik segmentasyona uygun olmalı:** düz, muzdan renkçe ayrışan bir zemin ve karede tek
   muz. Proje kuralı gereği muz, derin öğrenme olmadan (HSV eşikleme, morfoloji) ayrılır.
2. **Olgunluk etiketleri olmalı:** tercihen dört sınıf (ham, yarı olgun, olgun, aşırı olgun).
   Ödevin zorunlu öznitelikleri (ortalama ton, kahverengi leke oranı) bu aralıkta anlamlıdır.
3. **Sızıntısız ayrım mümkün olmalı:** ya muz kimliği verilmiş olmalı ya da ayrım muz
   kimliğine göre yapılmış olmalı. Rastgele ayrım ve artırılmış (augmented) kopyalar sızıntı
   yaratır.
4. **Veri temiz olmalı:** kopya dosya oranı düşük, etiket ve meta veri tutarlı.
5. **Açık lisans.**

## İncelenen veri setleri

### 1. banana_ripening_dataset_day0_to_day7

- **Kaynak:** Mendeley Data, DOI [10.17632/d5tczj7fs7.2](https://doi.org/10.17632/d5tczj7fs7.2), sürüm 2 (Nisan 2026), CC BY 4.0.
- **Nasıl incelendi:** İndirilen dosyalar tek tek açıldı. Bütün muzlar gün gün yan yana dizildi,
  dosyalar arasında kopya tarandı (MD5 ve küçültülmüş görüntülerde RMSE).
- **İçerik:** 36 klasör (`Banana_ID_001` … `036`), her birinde `Day_0.jpg` … `Day_7.jpg`,
  toplam 288 fotoğraf, 4624×3468 piksel, telefon kamerası.
- **Sonuç: Kullanılamaz.**

| Ölçüt | Durum |
|---|---|
| Etiket | **Yok.** Klasörlerde yalnızca gün numarası var; etiket ya da meta veri dosyası verilmemiş. Sayfanın önerisi etiketi günden türetmek (gün 0–2 ham, 3–5 yarı olgun, 6–7 olgun). |
| Sınıf aralığı | **Yalnızca olgun → aşırı olgun.** Bütün muzlar 0. günde zaten sarı. Hiç yeşil ya da sarı-yeşil muz yok, yani günden türetilen "ham" etiketi görüntüyle çelişir. Muzlar farklı hızlarda kararıyor, aynı gün farklı olgunlukta muzlar var. |
| Kopyalar | **288 dosyanın 188'i bayt bayt kopya (66 küme); gerçekte 166 farklı fotoğraf var.** Örnekler: `004` ile `035` sekiz günün hepsinde aynı dosyalar; tek bir fotoğraf yedi farklı muzun (001, 002, 003, 007, 008, 010, 031) `Day_7`'si; aynı fotoğraf hem 0. hem 1. gün (027, 029, 034). |
| Muz kimliği / gün | **Güvenilmez.** Veri setinin tek avantajı olan kimlik ve gün bilgisi kopyalar yüzünden geçersiz. |
| Zemin | Parlak, yansımalı beyaz masa. Kenarlarda başka nesneler (eşyalar, kablolar), açılar ve uzaklık günden güne değişiyor. |
| Dosya adı | Bir dosya standart dışı adlandırılmış (`Banana_ID_009/IMG20260123112616.jpg`, `Day_7.jpg` yerine). |

### 2. data_banana (Ripe Unripe Banana Dataset)

- **Kaynak:** İçerik (1.340 görüntü, YOLO etiketleri, %65/20/15 train/test/val) Mendeley Data'daki
  *Ripe Unripe Banana Dataset* ile ([10.17632/y3649cmgg6.1](https://doi.org/10.17632/y3649cmgg6.1),
  CC BY 4.0) örtüşüyor.
- **Nasıl incelendi:** İndirilen klasör açıldı. Dosya adları ayrıştırıldı, her muzun hangi
  ayrıma düştüğü sayıldı, etiket dosyaları okundu, kopya tarandı, her ayrımdan örnekler
  görüntülendi.
- **İçerik:** `train/` (872), `val/` (195), `test/` (273), her birinde `images/` ve YOLO
  `labels/`. Görüntüler 640×480, webcam ile sürekli çekilmiş.
- **Sonuç: Kullanılamaz.**

| Ölçüt | Durum |
|---|---|
| Zemin | **Desenli ahşap masa.** Ahşabın sarı-kahverengi tonu olgun muzun ve kahverengi lekenin renk aralığıyla çakışıyor; HSV eşiklemeyle muz zeminden ayrılamaz. Bazı karelerde el görünüyor. |
| Karede muz | 1.340 görüntünün 272'sinde 2–3 muz var (tespit veri seti). |
| Sınıflar | **Yalnızca 2:** Raw ve Ripe. Yarı olgun ve aşırı olgun yok; kahverengi leke oranının ayıracağı bir sınıf da yok. |
| Artırma | **Test ve val görüntüleri artırılmış kopyalar:** döndürülmüş ve kenarları aynalanmış (kenarlardaki tekrarlanan ahşap deseni açıkça görülüyor). |
| Ayrım ve sızıntı | İki farklı ad deseni var. Train'in 852 görüntüsü UUID adlı ve muz kimliği yok. Test ve val'in 488 görüntüsü `Raw_Banana5_0_455` gibi muz ve kare numaralı. Bazı muzlar test ile val arasında bölünmüş (`Ripe_Banana4`: 36 test / 16 val, `Raw_Banana7`: 7 test / 24 val). Webcam kareleri birbirine çok yakın; train'deki muzların test'te de olup olmadığı bilinemiyor. |
| Etiket tutarlılığı | 1.340 görüntüye karşılık 1.343 etiket dosyası var. 6 etiket satırında sınıf numarası yerine sınıf adı yazılmış (`Raw_Banana`, `Ripe_Banana`). Bayt bayt kopya yok. |

### 3. Sayfa açıklamasına göre elenenler (indirilmedi)

Aşağıdakiler veri seti sayfaları okunarak elendi. Açıklamalarına göre temel ölçütleri baştan
karşılamıyorlar.

| Veri seti | Neden elendi |
|---|---|
| Annotated Banana Ripeness Stage Dataset ([10.17632/56c75hvm7r.2](https://doi.org/10.17632/56c75hvm7r.2)) | Tespit (YOLO) veri seti: her muz için kutu çiziliyor, yani karede birden çok muz olabilir. Farklı ışık ve zeminler öneriliyor. Ayrım karıştırılarak (rastgele) yapılmış; oranlar sayfada çelişkili (75/15/15 ve 80/10/10). 3 sınıf. |
| Ripen banana dataset – karbit tespiti ([10.17632/j9sp322drp.1](https://doi.org/10.17632/j9sp322drp.1), makale [10.1016/j.dib.2025.111659](https://doi.org/10.1016/j.dib.2025.111659)) | Sınıflar olgunluk değil, karbit / karbitsiz. Orijinal görüntüler rastgele 80/10/10 bölünmüş; 6.410 artırılmış kopya var. |
| Bath Üniversitesi – Low-Cost Multi-Sensor Banana Ripeness ([researchdata.bath.ac.uk/1459](https://researchdata.bath.ac.uk/1459/)) | Fotoğraf yok; yalnızca sıcaklık, nem, gaz (VOC) ve spektral sensör verisi. |
| Roboflow Universe "Banana Ripeness Classification" projeleri | Tespit odaklı, karışık zeminli ve çoğunlukla rastgele ya da artırılmış ayrımlı; ayrımın nasıl yapıldığı belirtilmiyor. |

### 4. BananaID (Endonezya)

- **Kaynak:** Mendeley Data, [h6n5srjjyw sürüm 1](https://data.mendeley.com/datasets/h6n5srjjyw/1), CC BY 4.0.
- **Sayfadaki bilgi:** 1.960 orijinal görüntü, 4 olgunluk sınıfı (ham 408, yarı olgun 488,
  olgun 616, aşırı olgun 448) ve 5 çeşit; DSLR, 384×256 JPG. Artırılmış kopyalar ayrıca
  verilmiş (olgunluk için 7.000). Muz kimliği, zemin ve ayrım bilgisi sayfada yok.
- **Nasıl incelendi:** Ekipten Salih Cengiz tarafından indirilip denendi (bu belgedeki
  karşılaştırmalı ölçümler bu veri seti için yapılmadı).
- **Sonuç: Denendi, kullanılamaz.**

| Ölçüt | Durum |
|---|---|
| Ayrım | Hazır train/val/test ayrımı yok. |
| Sızıntı | Yüksek: BananaImageBD'dekine benzer biçimde aynı muzun birden fazla karesi var ve muz kimliği verilmediği için sızıntısız ayrım kurulamıyor. |
| Sonuç | Mevcut veri setinin sorununu çözmüyor; ek olarak veri setini değiştirmenin maliyetini (eşiklerin yeniden ayarlanması, raporun yeniden yazılması) getiriyor. |

## Mevcut veri setiyle karşılaştırma

| | BananaImageBD (mevcut) | day0_to_day7 | data_banana | BananaID |
|---|---|---|---|---|
| Sınıf | 4, uzman gözetiminde etiket | etiket yok, hepsi olgun | 2 | 4 |
| Zemin | düz beyaz kâğıt (11 karede açık mavi) | parlak masa, karışık | desenli ahşap | belirtilmemiş |
| Karede muz | 1 | 1 | 1–3 | belirtilmemiş |
| Kopya / artırma | 1 çelişkili kopya çifti (çıkarıldı) | %65 kopya | test/val artırılmış | artırılmış kopyalar ayrı verilmiş |
| Sızıntısız ayrım | S1 gruplamasıyla kuruldu (gözle doğrulanmış) | kimlikler güvenilmez | mümkün değil | hazır ayrım yok, sızıntı yüksek |

## Sonuç

İncelenen alternatiflerin hiçbiri kullanılabilir değil. Ya mevcut veri setinin sızıntı sorununu
taşıyorlar (BananaID) ya da daha ağır bir sorunları var: etiket yok, kopya oranı yüksek, test
seti artırılmış ya da zemin klasik segmentasyona uygun değil.

Karar: BananaImageBD ile ve sızıntıyı kapatan S1 gruplamasıyla devam edildi (history [39],
[41]). Proje bu veri setiyle tamamlandı; başka veri seti incelenmedi.
