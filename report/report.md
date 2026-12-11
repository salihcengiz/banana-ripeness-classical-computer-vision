# Muz Olgunluk Sınıflandırması — Klasik Görüntü İşleme

## 1. Giriş
## 2. Veri Seti

Çalışmada BananaImageBD veri setinin [1, 2] olgunluk aşamalarına ait orijinal görüntüleri kullanılmıştır
(sürüm 2, CC BY 4.0). Muzlar beyaz kâğıt üzerinde telefon kamerasıyla çekilmiş, etiketler uzman gözetiminde
gözle verilmiştir [2].
Veri seti, açık renkli düz bir zemin üzerinde tek bir muz içeren 820 JPEG görüntüden oluşur. Bir
görüntü dışında tümü 256×256 pikseldir. Etiketler klasör adlarıyla verilmiştir; hazır bir eğitim/test
ayrımı yoktur.

| Orijinal etiket | Sınıf | Görüntü | Kullanılan |
|---|---|---|---|
| Green | `unripe` | 212 | 212 |
| Semi-ripe | `semi_ripe` | 204 | 203 |
| Ripe | `ripe` | 201 | 200 |
| Overripe | `overripe` | 203 | 203 |
| **Toplam** | | **820** | **818** |

**Sınıf tanımı.** Ödevde üç sınıf (ham, olgun, aşırı olgun) istenmektedir. Veri seti bunlara ek olarak
yarı olgun sınıfını içerdiğinden problem dört sınıflı olarak ele alınmıştır. Sınıflar neredeyse
dengelidir.

**Veri temizliği.** `Semi_ripe_81.jpg` ve `Ripe_6.jpg` dosyaları birebir aynı görüntüdür, ancak farklı
sınıflarda yer almaktadır. Doğru etiket belirlenemediği için ikisi de çıkarılmıştır.

**Yakın kopyalar ve veri ayrımı.** Veri setinde aynı muzun neredeyse aynı kareleri bulunmaktadır.
Bunların hem eğitim hem test kümesine düşmesi başarıyı yapay olarak yükseltir. Bu nedenle görüntüler
32×32 piksele küçültülmüş, aralarındaki RMSE değeri 10'un (0–255 ölçeğinde) altında kalanlar aynı gruba
alınmıştır. Böylece 48 görüntüyü kapsayan 23 grup elde edilmiştir. Eğitim/test ayrımında ve çapraz
doğrulamada gruplar bölünmez.

**Kısıtlar.** Her muz dört yönden ve olgunlaşma süresince her gün görüntülenmiştir [2]. Muz kimliği
verilmediğinden, aynı muzun kareleri farklı kümelere düşmüş olabilir; test başarısı bu nedenle iyimser olabilir. Ayrıca zemin, aydınlatma ve kamera mesafesi sınıflar arasında farklılık gösterir. Bu
yanlılığın etkisini azaltmak için öznitelikler yalnızca muz maskesinin içinden çıkarılır ve muzun
görüntüdeki alanı öznitelik olarak kullanılmaz.

## 3. Metodoloji
### 3.1 Ön İşleme
### 3.2 Renk Uzayları
### 3.3 Segmentasyon
### 3.4 Öznitelik Çıkarma
### 3.5 Öznitelik Vektörü
### 3.6 Sınıflandırma
### 3.7 Renk Uzayı Karşılaştırma Deney Tasarımı
## 4. Deneyler ve Sonuçlar
### 4.1 Model Karşılaştırması
### 4.2 Renk Uzayı Karşılaştırması
### 4.3 Aydınlatma Dayanıklılığı
### 4.4 Ablation
### 4.5 Tartışma
## 5. Hata Analizi
## 6. Sonuç ve Gelecek Çalışmalar
## 7. Kaynaklar

[1] M. H. Ferdaus vd., "BananaImageBD: A Comprehensive Image Dataset of Common Banana Varieties with
Different Ripeness Stages in Bangladesh," Mendeley Data, V2, 2024. doi: 10.17632/ptfscwtnyz.2

[2] M. H. Ferdaus vd., "BananaImageBD: A comprehensive banana image dataset for classification of banana
varieties and detection of ripeness stages in Bangladesh," Data in Brief, vol. 58, 111239, 2024.
doi: 10.1016/j.dib.2024.111239
