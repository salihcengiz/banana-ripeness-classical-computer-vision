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
bölgeler, ne renkli ne de koyu olduklarından maskeden düşebilmektedir. Bu durum seyrektir
(gözle bulunan örnekler: `Overripe_202`, `Overripe_203`; `Overripe_179`'da benzer şekilde soluk
koyu-gri bir kabuk şeridi). Öznitelikler üzerindeki etkisi de küçüktür: düşen bölgeler maskeye
eklendiğinde leke oranı en fazla 0,011 değişir. Kuralı bu bölgeleri kapsayacak şekilde
genişletmek önerilmez. Soluk ve orta parlaklıktaki pikseller HSV'de muzun yanına düşen
gölgeyle aynı görünür. Muzun dışbükey zarfı içinde maskeden düşen bu tür alanların gözle
incelenen en büyük örneklerinin tamamı gölgedir.

<!-- Şekil: segmentasyon adımları ve yalnız renk koşulu / koyu piksel koşulu eklenmiş kural karşılaştırması; visualize.py ile üretilecek. -->
### 3.4 Öznitelik Çıkarma

Öznitelikler ön işlenmiş görüntüden ve yalnızca segmentasyon maskesinin içindeki
piksellerden hesaplanır. Zemin, ışık ve kamera mesafesi sınıfa göre değiştiğinden (bkz. 2)
arka plan pikselleri hiçbir özniteliğe katılmaz. Bütün eşikler `src/config.py` dosyasındadır.
Renk aralıkları yarı açık tanımlanır (`alt ≤ x < üst`), böylece bitişik aralıklarda bir piksel
iki kez sayılmaz.

**Renk uzayına bağlı öznitelikler.** RGB, HSV ve Lab uzaylarının her birinde aynı şablon
uygulanır. Her kanal için ortalama, standart sapma ve medyan hesaplanır. Ayrıca kanalın tüm
değer aralığını kaplayan 16 binlik bir histogram çıkarılır. Histogram muz piksel sayısına
bölünür (toplamı 1), böylece muzun görüntüde kapladığı alandan bağımsız olur. Ton (H)
döngüsel bir değişkendir: OpenCV ölçeğinde 0 ile 179 komşudur ve doğrusal ortalama
H = 2 ile H = 178 için 90 (yanlış renk) verir. Bu nedenle ortalama ton dairesel ortalama ile
hesaplanır. Her ton değeri birim çember üzerinde θ = 2πH/180 açısına çevrilir ve ortalama,
birim vektörlerin ortalamasının açısıdır:

  H̄ = (180 / 2π) · atan2( (1/N) Σ sin θᵢ , (1/N) Σ cos θᵢ )

Tonun standart sapması da ortalama vektörün uzunluğundan (R) dairesel standart sapma olarak
hesaplanır: s = (180 / 2π) · √(−2 ln R). Dairesel ortalamanın etkisi veride ölçülmüştür.
`unripe`, `semi_ripe` ve `ripe` sınıflarında iki ortalama arasındaki fark ihmal edilebilir
düzeydedir (sınıf medyanı ≤ 0,06). `overripe` sınıfında ise fark sınıf medyanında 2,1, en büyük
değerinde 30 birime çıkar. Örneğin `Overripe_194`'te doğrusal ortalama 40,4 (yeşil), dairesel
ortalama 10,6 (turuncu-kahverengi) çıkmaktadır. Nedeni, siyahlaşmış bölgelerde tonu kırmızı ucuna
(H ≥ 150) düşen piksellerdir. Bu pikseller muzun en fazla %10'unu oluşturur,
ancak doğrusal ortalamayı yeşile doğru çeker. Medyan bu az sayıdaki piksele duyarlı olmadığı
için doğrusal bırakılmıştır. Siyahlaşmış muzlarda S ve V çok düşük olduğundan ton zaten
güvenilir değildir: `overripe` sınıfında ortalama ton 10 ile 71 arasında dağılır. Bu örnekleri
V/L kanalları ve leke öznitelikleri ayırır.

**Kahverengi leke analizi.** İki tür leke pikseli tanımlanır:

- kahverengi leke: 5 ≤ H < 30, V < 120 ve S < 210;
- koyu leke: V < 60, ancak koyu ve doygun yeşil olmayan (H ≥ 30 ve S ≥ 120 olan koyu
  pikseller leke sayılmaz).

İlk kural yalnızca ton ve parlaklığa bakıyordu (5 ≤ H < 30 ve V < 120, ya da V < 60). Bu
kural muzun gölgede kalan tarafını da leke sayıyordu. Gölgeli tarafın leke oranı 0,5–0,6'ya
çıkabiliyordu ve ham muzların bile leke oranı en fazla 0,63 çıkıyordu. Nedeni, sarı kabuğun
tonunun (H ≈ 22–28) kahverengi aralığın içinde kalmasıdır. Gölgede kalan sarı kabuk V < 120
koşulunu sağladığı için leke sayılıyordu. Gölgedeki yeşil kabuk da V < 60 koşuluna
takılıyordu.

Doygunluk koşulları bu sorunu fiziksel bir gözleme dayanarak çözer. Gölge ışığı azaltır, ama
kabuğun rengini değiştirmez. Işık şiddeti üç kanalı aynı oranda ölçeklediğinde HSV'de H ve S
değişmez, yalnızca V düşer. Ölçümler de bunu doğrulamaktadır. Gölgedeki sarı kabuğun ton ve
doygunluğu muzun aydınlık kısmıyla neredeyse aynıdır (ör. H 27 / 28, S 236 / 240). Gerçek
kahverengi lekenin tonu ise biraz düşer ve doygunluğu belirgin azalır (S ≈ 140–160, aydınlık
kabukta ≈ 190). Gölgedeki yeşil kabuk koyu ama doygundur. Siyahlaşmış bölgelerin doygunluğu
düşüktür (V < 60 olan piksellerde `overripe` S medyanı 78).

Eşikler, bilinen gölgeli ve lekeli görüntüler üzerinde gözle karşılaştırılarak seçilmiştir.
Sınıflandırma başarısına göre ayarlanmamıştır. Yeni kural gölgeli örneklerde leke oranını
ortalama 0,51'den 0,08'e indirir. Gerçek lekeli örneklerde oran 0,46'dan 0,44'e iner, yani
lekelerin neredeyse tamamı korunur. Muzun kendi rengine göreli bir eşik ve yerel kontrast
(morfolojik black-hat) da denenmiştir. İki yöntem de tamamen kararmış muzlarda başarısız olmuş,
leke oranını 0,92'den 0,19–0,58'e düşürmüştür. Leke pikselleri 8-komşulukla bağlı bileşenlere
ayrılır ve 3 pikselden küçük bileşenler gürültü olarak atılır. Üç öznitelik çıkarılır:

- leke oranı: leke piksel sayısı / muz piksel sayısı,
- leke sayısı,
- ortalama leke boyutu: ortalama leke alanı / muz alanı.

Leke boyutu muz alanına bölünür, çünkü ham piksel alanı kamera mesafesine bağlıdır.

**Renk oranları.** Yeşil piksel oranı (35 ≤ H < 85) ve sarı piksel oranı (20 ≤ H < 35),
muz piksellerine oranla hesaplanır. Tonu güvenilir olmayan iki tür piksel iki orana da
sayılmaz: düşük doygunluklu pikseller (S < 50) ve çok koyu pikseller (V < 40). Parlaklık sınırı
ölçüm sonucunda eklenmiştir. Sınır yokken siyahlaşmış muzların neredeyse siyah pikselleri
(V ≈ 7–8) rastgele yeşil ton aralığına düşüyor ve 203 `overripe` görüntünün 60'ında yeşil
oranı 0,2'yi aşıyordu (en yüksek 0,67). V ≥ 40 sınırı bu görüntülerin hepsini düzeltir. Ham
muzların gerçek yeşil oranını ise az etkiler (sınıf medyanı 0,88 → 0,84). Daha yüksek sınırlar
(60, 80) gerçek koyu yeşil bölgeleri de kesmeye başlar. Bu iki oran ham → yarı olgun → olgun
geçişinin doğrudan yorumlanabilir bir göstergesidir.

**GLCM doku öznitelikleri.** Gri düzey eş-oluşum matrisi (GLCM), belirli bir mesafe ve
yöndeki piksel çiftlerinin gri düzeylerinin birlikte görülme sıklığını sayar [5]. Gri görüntü
32 düzeye nicemlenir. Mesafe d = 1 ve d = 3 piksel, yön 0°, 45°, 90° ve 135° alınır. Matristen
P(i, j) olasılıklarıyla beş özellik hesaplanır: kontrast Σ(i−j)²P(i,j), farklılık
(dissimilarity) Σ|i−j|P(i,j), homojenlik ΣP(i,j)/(1+(i−j)²), enerji √ΣP(i,j)² ve
korelasyon. Muz–zemin sınırındaki çiftlerin dokuya karışmaması için maske dışındaki
piksellere ayrı bir gri düzey verilir. Bu düzeyin satır ve sütunu matristen silinerek yalnızca
iki pikseli de muz üzerinde olan çiftler kullanılır. Yönden bağımsızlık için her mesafede dört
yönün ortalaması alınır. Sonuçta 5 özellik × 2 mesafe = 10 öznitelik elde edilir. İki mesafenin
farklı ölçekteki desenleri (ince benekler ve daha geniş lekeler) yakalaması beklenmişti. Ancak
veride aynı özelliğin iki mesafedeki değerleri neredeyse aynıdır (|r| > 0,97). Bu nedenle
mesafelerden birinin gereksiz olup olmadığı öznitelik seçimi adımında değerlendirilecektir.

**LBP doku öznitelikleri.** Yerel ikili örüntüde (LBP) her piksel, R = 1 yarıçaplı çember
üzerindeki P = 8 komşusuyla karşılaştırılır. Komşu merkezden parlak veya ona eşitse 1, değilse
0 yazılır ve sekiz bitlik bir desen oluşur [6]. Uniform LBP'de en fazla iki 0/1 geçişi olan
desenler (kenar, köşe, düz bölge gibi) dönmeden bağımsız olarak ayrı binlerde, geri kalanlar
tek bir binde toplanır. Böylece P + 2 = 10 binlik bir histogram elde edilir. Histogram, maskenin
bir piksel aşındırılmış halinden alınır. Sınırdaki piksellerin komşuları zemine düşer ve bu
pikseller muzun dokusunu değil kenarını kodlar.

**Şekil öznitelikleri.** Ölçekten bağımsız üç öznitelik kullanılır:

- solidity: alan / dışbükey zarf alanı,
- eccentricity: maskeyle aynı ikinci momentlere sahip elipsin dış merkezliği,
- extent: alan / sınırlayıcı kutu alanı.

Ham alan ve çevre kullanılmaz, çünkü muzun görüntüde kapladığı alan sınıfa göre değişir
(bkz. 2). Muzlar neredeyse hep yatay çekildiğinden eksene hizalı sınırlayıcı kutu yeterlidir.
Şekil öznitelikleri olgunluk yerine muzun sapını veya çekim biçimini öğrenebilir. Bu gruptan
gelen katkı ablation deneyinde ayrıca ölçülür (bkz. 4.4).

### 3.5 Öznitelik Vektörü

Her görüntü için tek bir vektör oluşturulur. Vektör iki kısımdan oluşur:

| Grup | Önek | Boyut |
|---|---|---|
| RGB kanal istatistikleri + histogram | `rgb_` | 57 |
| HSV kanal istatistikleri + histogram | `hsv_` | 57 |
| Lab kanal istatistikleri + histogram | `lab_` | 57 |
| Kahverengi leke | `spot_` | 3 |
| Renk oranları | `ratio_` | 2 |
| GLCM | `glcm_` | 10 |
| LBP | `lbp_` | 10 |
| Şekil | `shape_` | 3 |
| **Toplam** | | **199** |

Üç renk uzayının her birinde boyut eşittir: 3 kanal × (3 istatistik + 16 bin) = 57. Böylece
renk uzayı karşılaştırmasındaki başarı farkı vektör boyutundan değil, renk temsilinden
kaynaklanır. Sabit öznitelikler (leke, renk oranları, doku ve şekil, toplam 28) renk
uzayından bağımsızdır ve her deneyde aynıdır. Vektör uzunluğu her görüntüde sabittir. Maske
boş çıkarsa bütün değerler 0 olur, böylece NaN oluşmaz. Öznitelikler farklı ölçeklerde
olduğundan (ör. ton 0–179, oranlar 0–1) sınıflandırmadan önce `StandardScaler` ile
standartlaştırılır. Ölçekleyici yalnızca eğitim verisinde öğrenilir.
### 3.6 Sınıflandırma

**Eğitim/test ayrımı.** Veri seti bir kez, yaklaşık %80 eğitim ve %20 test olacak şekilde
ayrılmıştır (654 / 164 görüntü). Ayrım gruplu ve katmanlıdır (`StratifiedGroupKFold`, 5 kat,
sabit tohum; ilk kat test). Gruplu olması, yakın kopya gruplarının (bkz. 2) hep aynı tarafta
kalmasını sağlar. Katmanlı olması, her sınıfın test oranını %19,8–20,2 aralığında tutar.
Ayrım bir dosyada sabitlenmiştir ve bütün deneylerde aynı test seti kullanılır. Model seçimi,
hiperparametre araması ve çapraz doğrulama yalnızca eğitim kısmında yapılır. Test seti
yalnızca son değerlendirmede kullanılır.

Ön işleme, segmentasyon ve öznitelik eşikleri bu ayrımdan önce, tüm veri üzerinde seçilmiştir.
Bu seçimler sınıflandırma başarısına göre değil, görüntülerin gözle incelenmesine ve fiziksel
gerekçelere (ör. gölgenin tonu ve doygunluğu korurken yalnızca parlaklığı düşürmesi)
dayanır. Olası bir sızıntıyı kontrol etmek için eşik ölçümleri yalnızca eğitim kısmıyla
tekrarlanmış ve aynı eşikler elde edilmiştir.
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

[5] R. M. Haralick, K. Shanmugam ve I. Dinstein, "Textural features for image classification,"
IEEE Transactions on Systems, Man, and Cybernetics, vol. SMC-3, no. 6, pp. 610–621, 1973.

[6] T. Ojala, M. Pietikäinen ve T. Mäenpää, "Multiresolution gray-scale and rotation invariant
texture classification with local binary patterns," IEEE Transactions on Pattern Analysis and
Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002.
