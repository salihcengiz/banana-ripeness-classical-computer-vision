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
verilmediğinden, aynı muzun kareleri farklı kümelere düşmüş olabilir; test başarısı bu nedenle iyimser olabilir. Ayrıca zemin, aydınlatma ve kamera mesafesi sınıflar arasında farklılık gösterir; örneğin
zemini açık mavi kâğıt olan 11 görüntünün tamamı `unripe` sınıfındadır. Bu
yanlılığın etkisini azaltmak için öznitelikler yalnızca muz maskesinin içinden çıkarılır ve muzun
görüntüdeki alanı öznitelik olarak kullanılmaz.

## 3. Metodoloji
### 3.1 Ön İşleme

Segmentasyondan önce her görüntüye boyutlandırma, gürültü azaltma ve beyaz dengesinden oluşan
bir ön işleme uygulanır. Denenen dördüncü adım (CLAHE) gerekçesiyle birlikte aşağıda
anlatılmış, ancak son zincirden çıkarılmıştır. Bütün parametreler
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
yaklaşımla zeminin renk farkı tüm sınıflarda 0,3–0,4'e inmiştir.

**Kontrast dengeleme.** Görüntü Lab uzayına çevrilir ve yalnızca L (açıklık) kanalına CLAHE
uygulanır (kırpma sınırı 2,0, 8×8 bölge) [3]. CLAHE kontrastı görüntünün
bölgelerinde ayrı ayrı dengeler; kırpma sınırı gürültünün aşırı güçlenmesini önler. a* ve b*
kanallarına dokunulmadığı için renk bilgisi korunur. Ancak CLAHE muzun yanındaki gölgeleri de
koyulaştırır. Segmentasyondaki koyu piksel koşulu (bkz. 3.3) bu gölgeleri muz sayar: CLAHE
uygulandığında gölgesi maskeye sızan `ripe` görüntü sayısı 2'den 13'e çıkmış, gözle
incelenen 13 görüntünün tamamında sızan bölgenin gölge olduğu görülmüştür. Siyahlaşmış
muzların maskelerine ise belirgin bir katkısı olmamıştır. Bu nedenle CLAHE son ön işleme
zincirinden çıkarılmıştır; ön işleme median filtre ve beyaz dengesinden oluşur.

<!-- Şekil: ön işleme adımları (orijinal → median → beyaz dengesi) ve CLAHE'nin gölgeye etkisi; visualize.py ile üretilecek. -->
### 3.2 Renk Uzayları
### 3.3 Segmentasyon

Muz, ön işlenmiş görüntüde HSV uzayında arka plandan ayrılır. HSV, rengin tonunu (H),
canlılığını (S) ve parlaklığını (V) ayrı kanallarda tuttuğu için bu iş için uygundur: beyaz
kâğıt zeminin doygunluğu düşük, renkli muzunki yüksektir. Bütün deneylerde aynı maske
kullanılır; böylece renk uzayı karşılaştırmasındaki farklar maskeden değil, özniteliklerin
çıkarıldığı uzaydan kaynaklanır. Bütün adımlar sabit kurallardır; veriden öğrenen bir yöntem
(K-means, GrabCut vb.) kullanılmamıştır.

**Renk koşulu.** S kanalına Otsu eşikleme uygulanır [4]. Otsu, gri düzey histogramını iki
sınıf arasındaki varyansı en büyük yapacak şekilde ikiye ayıran eşiği her görüntü için ayrı
hesaplar; böylece zemin ve ışık farklarına rağmen elle eşik seçmek gerekmez. Otsu her zaman
iki grup bulunduğunu varsaydığından, muz içermeyen düz bir zeminde kâğıdın kendi küçük
doygunluk farklarını ikiye böler. Bunu önlemek için eşik 20'nin altına inemez; veri setinde
en düşük Otsu eşiği 28 olduğundan bu sınır hiçbir görüntünün maskesini değiştirmez. Doygunluk
koşuluna ek olarak pikselin tonunun muzun renk aralığında (yeşil–sarı–kahverengi, OpenCV
ölçeğinde H ∈ [5, 90]) olması istenir (VE). Bu koşul özellikle zemini açık mavi kâğıt olan
11 karede (`Green_176`–`186`) gereklidir: mavi kâğıdın doygunluğu yüksek olsa da tonu aralığın
dışında kalır. Bu karelerde zemin doygunluğu yüksek olduğundan beyaz dengesi için yeterli
referans bulunamaz ve görüntü olduğu gibi bırakılır (bkz. 3.1).

**Koyu piksel koşulu.** Siyahlaşmış `overripe` muzların doygunluğu düşüktür ve yalnız renk
koşulu bu muzların maskesini parçalar. Bu nedenle parlaklığı V < 60 olan pikseller,
doygunluklarına bakılmaksızın muz sayılır (VEYA). Eşik, iki yönlü bir hatayı dengeler: düşük
eşik siyah bölgeleri kaçırır, yüksek eşik gölgeleri maskeye sokar. Tüm veri setinde, yalnız
renk koşuluna göre maskesi %20'den fazla büyüyen görüntüler sayılmıştır. V < 60'ta
`overripe` sınıfında 60 görüntünün siyah bölgeleri geri kazanılırken gölge sızıntısı
yalnızca 2 `ripe` görüntüde görülmüştür; eşik 70'e çıkarıldığında sızıntı 13 görüntüye
yükselmektedir.

**Morfoloji ve son maske.** İki koşulun birleşimine önce 3×3 eliptik çekirdekle açma
(opening) uygulanarak tekil gürültü pikselleri, ardından 7×7 çekirdekle kapama (closing)
uygulanarak muzun içindeki küçük boşluklar giderilir. Her karede tek muz bulunduğundan en
büyük bağlı bileşen muz olarak seçilir; zemindeki kırıntılar ve küçük gölge parçaları atılır.
Son olarak bileşenin içinde kalan delikler doldurulur. Bu adım, renk koşulunu sağlamayan
soluk leke ve parlamaların maskeden düşmesini önler; leke analizi maske içinde yapılacağı
için önemlidir.

**Sınırlılıklar.** Sınıf başına rastgele seçilen görüntüler ve zor durumlar gözle
incelendiğinde maskelerin muzun sınırını izlediği, sapları kapsadığı ve gölgeleri dışarıda
bıraktığı görülmüştür. Bazı `overripe` muzlarda ise muzun kenarına denk gelen gri-beyaz küflü
bölgeler, ne renkli ne de koyu olduklarından maskeden düşebilmektedir.

<!-- Şekil: segmentasyon adımları ve yalnız renk koşulu / koyu piksel koşulu eklenmiş kural karşılaştırması; visualize.py ile üretilecek. -->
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

[4] N. Otsu, "A threshold selection method from gray-level histograms," IEEE Transactions on
Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, 1979. doi: 10.1109/TSMC.1979.4310076
