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

**Sınıf tanımı.** Veri setinde dört olgunluk sınıfı vardır: ham (`unripe`), yarı olgun (`semi_ripe`),
olgun (`ripe`) ve aşırı olgun (`overripe`). Sınıflar neredeyse dengelidir.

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

Segmentasyondan önce her görüntüye dört adımlı bir ön işleme uygulanır. Bütün parametreler
`src/config.py` dosyasında tutulur.

**Boyutlandırma.** Görüntünün uzun kenarı 256 piksele indirilir, en-boy oranı korunur.
Görüntüler büyütülmez, çünkü enterpolasyon yeni bilgi eklemez. Veri setindeki görüntüler
zaten 256×256 olduğundan bu adım esas olarak dışarıdan verilen daha büyük görüntüler
içindir. Küçültmede pikselleri ortalayan alan enterpolasyonu (`INTER_AREA`) kullanılır,
böylece örtüşme (aliasing) oluşmaz.

**Gürültü azaltma.** 3×3 median filtre uygulanır. Median filtre, Gaussian filtrenin aksine
kenarları bulanıklaştırmaz ve tekil aykırı pikselleri (tuz-biber gürültüsü, JPEG kalıntıları)
tamamen giderir. 256 piksellik görüntülerde daha büyük bir çekirdek küçük kahverengi lekeleri
de sileceği için en küçük çekirdek seçilmiştir.

**Beyaz dengesi.** Işık kaynağının renk kayması gray-world yöntemiyle giderilir. Yöntem
sahnenin ortalamasının gri olduğunu varsayar ve her renk kanalını, üç kanalın ortak
ortalamasına eşitleyen bir kazançla ölçekler. Klasik gray-world bu ortalamayı tüm
görüntüden hesaplar. Bu veri setinde bu yaklaşım sorunludur: muzun sarı veya yeşil
pikselleri ortalamayı çeker ve yöntem bunu dengelemek için görüntüye mavi ekler. Ölçümlerde
zeminin kanallar arası renk farkı (en büyük ve en küçük kanal ortalamasının farkı) beyaz
dengesi uygulanmadan 4–5 düzeyindeyken, klasik gray-world sonrasında `unripe`, `semi_ripe`
ve `ripe` sınıflarında 11–15'e çıkmıştır. Neredeyse siyah olan `overripe` muzlarda ise etki
görülmemiştir. Sınıfa göre değişen bu renk kayması özellikle renk uzaylarının
karşılaştırıldığı bir çalışmada yanıltıcı olur. Bu nedenle kazançlar yalnızca doygunluğu
düşük zemin piksellerinden (S < 40, yani beyaz kâğıt) hesaplanmıştır. Bu zemin referanslı
yaklaşımla zeminin renk farkı tüm sınıflarda 0,3–0,5'e inmiştir.

**Kontrast dengeleme.** Görüntü Lab uzayına çevrilir ve yalnızca L (açıklık) kanalına CLAHE
uygulanır (kırpma sınırı 2,0, 8×8 bölge) [3]. CLAHE kontrastı görüntünün
bölgelerinde ayrı ayrı dengeler; kırpma sınırı gürültünün aşırı güçlenmesini önler. a* ve b*
kanallarına dokunulmadığı için renk bilgisi korunur. CLAHE gölgeleri de koyulaştırdığından
segmentasyondaki koyu piksel koşulunu etkileyebilir. Bu adımın kullanılıp kullanılmayacağı
segmentasyon parametreleriyle birlikte değerlendirilir (bkz. 3.3).

<!-- Şekil: ön işleme adımları (orijinal → median → beyaz dengesi → CLAHE); visualize.py ile üretilecek. -->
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

[3] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV,
P. S. Heckbert, Ed. San Diego: Academic Press, 1994, pp. 474–485.
