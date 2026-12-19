# Muz Olgunluk Sınıflandırması — Klasik Görüntü İşleme

## 1. Giriş

Muzun olgunluğu en çok kabuğunun renginden anlaşılır. Ham muz yeşildir, olgunlaştıkça sararır.
Aşırı olgunlukta kabukta kahverengi lekeler belirir ve kabuk giderek kararır. Olgunluk
depolama, taşıma ve satış kararlarında kullanılır. Bu değerlendirme çoğunlukla gözle yapılır,
bu yüzden kişiden kişiye değişir ve büyük hacimde yavaştır. Olgunluğun görüntü analiziyle,
kabuğun renk, leke ve doku ölçümlerinden belirlenebileceği daha önce gösterilmiştir [7, 8].

Bu çalışmada muz fotoğraflarını dört olgunluk sınıfına (ham, yarı olgun, olgun, aşırı olgun)
ayıran bir sistem geliştirilmiştir. Çalışmanın temel kısıtı şudur: görüntü işleme aşamasında
derin öğrenme ve veriden öğrenen yöntemler kullanılmaz. Bunlara sinir ağları, önceden
eğitilmiş modellerden öznitelik çıkarma ve K-means, GrabCut gibi kümeleme tabanlı
segmentasyon dahildir. Görüntü yalnızca klasik görüntü işleme yöntemleriyle sabit uzunlukta
bir öznitelik vektörüne dönüştürülür. Bu yöntemler renk uzayı dönüşümleri, filtreleme,
eşikleme, morfoloji ve doku tanımlayıcılarıdır. Makine öğrenmesi yalnızca bu vektör üzerinde,
sınıflandırma aşamasında kullanılır. Böylece her adım açıklanabilir ve sınıflandırıcının hangi
ölçüme dayandığı izlenebilir.

Sistem dört aşamadan oluşur:

- ön işleme (3.1),
- HSV uzayında arka plan ayırma (3.3),
- maske içinden öznitelik çıkarma (3.4–3.5),
- sınıflandırma (3.6).

Öznitelikler ortalama ton, renk histogramı ve kahverengi leke oranıdır. Bunlara renk oranları,
doku ve şekil öznitelikleri eklenmiştir.

Çalışmanın ana deneyi, özniteliklerin çıkarıldığı renk uzayının etkisidir. RGB, HSV ve Lab aynı
rengi farklı biçimde temsil eder. RGB'de renk ve parlaklık üç kanala dağılmıştır. HSV ve Lab
ise parlaklığı ayrı bir kanalda tutar (3.2). Deneyde maske, öznitelik şablonu, eğitim/test
ayrımı ve sınıflandırıcılar sabit tutulur, yalnızca renk uzayı değiştirilir. Böylece hangi
temsilin olgunluğu daha iyi ayırdığı ve hangisinin ışık değişimine daha dayanıklı olduğu
ölçülür (3.7).

**Özet bulgular.** Veri setinde aynı muzun ve aynı çekim ortamının kareleri eğitim ve teste
dağıldığında skorlar şişmektedir. Bu yüzden ayrım çekim gruplarına göre yapılmıştır (bölüm 2).
Bu ayrımla, eğitim kısmındaki çapraz doğrulamada en iyi yöntemler F1-macro yaklaşık 0,94
almıştır. Ayrı test setinde ise bütün öznitelikleri kullanan Random Forest 0,750, üç eşikli
kural tabanlı temel model 0,736 almıştır; fark anlamlı değildir. Düşüşün ana nedeni, testteki
aşırı olgun muzların çoğunun eğitimde hiç görülmeyen bir görünümde olmasıdır: kabuk tamamen
kararmamış, sarı zemin üzerinde büyük lekeler vardır. Renk uzayı deneyinde görüntü
karartıldığında dayanıklılık sırası RGB < HSV < Lab'dır. Bu sıra hem eğitimde hem testte görülür
ve renk ile parlaklığın ayrılmasının beklenen etkisidir. Normal ışıkta eğitim CV'sinde görülen
Lab üstünlüğü ise testte doğrulanmamıştır.

Raporun 2. bölümü veri setini ve kısıtlarını, 3. bölümü yöntemin her adımını gerekçesiyle
anlatır. 4. bölümde deney sonuçları ve tartışma, 5. bölümde hata analizi, 6. bölümde sonuç ve
gelecek çalışmalar sunulur.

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

**Yakın kopyalar.** Veri setinde aynı muzun neredeyse aynı kareleri bulunmaktadır. Görüntüler
32×32 piksele küçültüldüğünde aralarındaki RMSE değeri 10'un (0–255 ölçeğinde) altında kalan 48
görüntü, 23 yakın kopya grubu oluşturur. `ripe` sınıfındaki bazı kopyalar ise lekeleri
rötuşlanmış biçimde başka bir çekim bölümünde tekrar kullanılmıştır (ör. `Ripe_140` ile
`Ripe_196`).

**Veri setinin çekim yapısı ve sızıntı.** Piksel düzeyindeki kopya gruplaması tek başına
sızıntıyı önlemeye yetmemektedir. Görüntüler her sınıfta dosya numarası sırasıyla tek tek
incelendiğinde iki tür bölüm görülmüştür:

- *Gün setleri* (verinin yaklaşık %30'u): aynı muz aynı gün 4–6 yönden çekilmiştir (çoğunlukla
  dört yatay ve iki dikey kare); set bitince sıradaki muza geçilmiştir.
- *Çekim bölümleri* (yaklaşık %70): aynı zemin ve ışıkta birkaç muz dönüşümlü olarak
  çekilmiştir; ardışık kareler aynı muz değildir ve bir muzun kareleri bölümün tamamına
  dağılmıştır.

Muz kimliği verilmediği ve farklı günlerde çekilmiş aynı muz ne gözle ne de klasik anahtar nokta
eşleştirmesiyle (SIFT ve RANSAC) güvenilir biçimde bulunabildiği için, gruplar bu yapıdan
kurulmuştur. Her gün seti ve her çekim bölümü bir gruptur; emin olunamayan sınırlarda gruplar
birleştirilmiştir, çünkü fazla birleştirme sızıntı yaratmaz, yalnızca grup sayısını azaltır.
Yakın kopyayla birbirine bağlı çekim grupları da birleştirilir; böylece `ripe` sınıfında üç
bölüm (84–92, 100–152 ve 182–198 numaralı dosyalar) tek grup olmuştur. Sonuçta 64 grup elde
edilmiştir (sınıf başına 6–26). Duyarlılık analizi için ayrıca art arda gelen üç gün setinin
birleştirildiği daha kaba bir gruplama (37 grup) kullanılmıştır. İşaretlemeler
`splits/sessions.csv` dosyasında tutulur.

Bu gruplamanın etkisi büyüktür. Eğitim kısmında çapraz doğrulamayla ölçülen F1-macro, yalnızca
piksel düzeyindeki kopyalar gruplandığında ML modellerinde 0,96–0,97 iken, çekim grupları
kullanıldığında 0,83–0,94'e düşer (bkz. 4.1). Ezber yapamayan üç eşikli temel model ise
etkilenmez (0,89 → 0,94). Yani ilk
skorların büyük kısmı, modelin aynı muzu ve aynı çekim ortamını tanımasından geliyordu.
Alternatif veri setleri de incelenmiş, hiçbiri bu sorunu çözmediği için bu veri setiyle devam
edilmiştir (bkz. `report/dataset_report.md`).

**Kısıtlar.** Her muz dört yönden ve olgunlaşma süresince her gün görüntülenmiştir [2]. Aynı muzun
farklı günlerdeki gün setleri farklı gruplarda kalabilir; daha kaba gruplamayla yapılan duyarlılık
analizi bu etkinin küçük olduğunu göstermiştir (F1 farkı en fazla 0,005). Aynı muz farklı
günlerde farklı sınıflarda da bulunabilir.

Bu kalan sızıntının büyüklüğü ayrıca tahmin edilmiştir. Ekip üyelerinden biri görüntüleri gözle
inceleyerek aynı olan ya da aynı olması mümkün muzların bir listesini hazırlamıştır (108 grup,
342 görüntü; ayrıca 209 olası çift). Kullanılan ayrımda bu grupların 13'ü eğitim ve test arasında
bölünmektedir. Test görüntülerinin 30'unun (%18) eğitimde aynı muzdan bir karesi vardır; olası
çiftler de sayılırsa 41'inin (%25). Gözle bakılan örneklerin çoğu gerçekten aynı muzdur; bazıları
farklı günlerde farklı sınıflardadır (ör. `Green_43` → `Semi_ripe_70` → `Ripe_2`). Bu liste
gruplamaya eklenmemiştir. Bağlar zincirlendiği için 64 grup 24'e iner ve düzenli bölümlerin
tamamı tek bir grup olur (`unripe` sınıfının %72'si). Bu durumda eğitimde bazı sınıflar yalnızca
iki gruptan oluşur ve çapraz doğrulama anlamını yitirir. Bu karar test sonuçları görülmeden
verilmiştir. Sonuç olarak test skoru, aynı muzun başka bir karesini görmüş modeller için
ölçülmüştür ve görülmemiş muzlardaki başarıyı bir miktar iyimser gösterebilir. Etkinin
büyüklüğü modele göre değişebilir: ezber yapamayan üç eşikli temel modelin bu sızıntıdan daha
az yararlanması beklenir (ayrıca ölçülmemiştir).

Gruplar büyük olduğundan bazı sınıflarda bağımsız grup sayısı azdır; skorların belirsizliği bu
yüzden büyüktür. Eğitim kısmında `overripe` sınıfı yalnızca üç çekim bölümünden oluşur. Test
değerlendirmesi bunun önemli bir sonucunu göstermiştir: aynı etiket, farklı çekim bölümlerinde
olgunlaşmanın farklı görünümlerini kapsar ve eğitimde temsil edilmeyen bir görünüm testte
başarıyı belirgin biçimde düşürür (bkz. 4.5 ve bölüm 5). Ayrıca zemin, aydınlatma ve kamera mesafesi sınıflar arasında farklılık gösterir; örneğin
zemini açık mavi kâğıt olan 11 görüntünün tamamı `unripe` sınıfındadır. Bu
yanlılığın etkisini azaltmak için öznitelikler yalnızca muz maskesinin içinden çıkarılır ve muzun
görüntüdeki alanı öznitelik olarak kullanılmaz (muzun görüntüdeki medyan alanı `unripe` ve
`semi_ripe`'ta yaklaşık %14, `ripe` ve `overripe`'ta %8–9'dur). Son olarak etiketler ölçüme
dayalı bir ölçütle değil gözle verildiğinden komşu sınıfların, özellikle `semi_ripe` ile
`ripe`'ın sınırı özneldir.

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
yaklaşımla zeminin renk farkı tüm sınıflarda 0,3–0,4'e inmiştir. Zemin piksellerinin oranı
%5'in altındaysa beyaz dengesi uygulanmaz ve görüntü olduğu gibi bırakılır. Veri setinde bu
yalnızca zemini açık mavi kâğıt olan 11 karede (`Green_176`–`186`) olur. Mavi kâğıdın
doygunluğu yüksek olduğundan bu karelerde zemin referansı bulunamaz.

**Kontrast dengeleme.** Görüntü Lab uzayına çevrilir ve yalnızca L (açıklık) kanalına CLAHE
uygulanır (kırpma sınırı 2,0, 8×8 bölge) [3]. CLAHE kontrastı görüntünün
bölgelerinde ayrı ayrı dengeler; kırpma sınırı gürültünün aşırı güçlenmesini önler. a* ve b*
kanallarına dokunulmadığı için renk bilgisi korunur. Ancak CLAHE muzun yanındaki gölgeleri de
koyulaştırır. Segmentasyondaki koyu piksel koşulu (bkz. 3.3) bu gölgeleri muz sayar: CLAHE
uygulandığında gölgesi maskeye sızan `ripe` görüntü sayısı 2'den 13'e çıkmış, gözle
incelenen 13 görüntünün tamamında sızan bölgenin gölge olduğu görülmüştür. Siyahlaşmış
muzların maskelerine ise belirgin bir katkısı olmamıştır. Bu nedenle CLAHE son ön işleme
zincirinden çıkarılmıştır; ön işleme median filtre ve beyaz dengesinden oluşur.

**Zemine göre parlaklık normalizasyonu (deney).** Beyaz dengesinin kazançları kanal
ortalamalarının oranıdır; ışığın rengini düzeltir ama şiddetini düzeltmez. Aynı zemin
referansı parlaklık için de kullanılabilir: beyaz dengesinden sonra görüntünün üç kanalı aynı
katsayıyla çarpılır ve zeminin (S < 40) medyan V değeri sabit bir hedefe getirilir. Hedef 196,
eğitim görüntülerinde zeminin medyan V değeridir (aralık 155–245). Ton ve doygunluk değişmez.
Ortalama yerine medyan kullanılır; böylece zemindeki gölge ve maskeye girmeyen birkaç muz
pikseli referansı az etkiler. Bu adım ana zincirde kullanılmamış, yalnızca bir deney olarak
ölçülmüştür (bkz. 4.4).

![Ön işleme adımları ve CLAHE'nin gölgeye etkisi](figures/pipeline_preprocess.png)

*Şekil 1. Üst: orijinal → median → zemin referanslı beyaz dengesi; zeminin kanallar arası renk
farkı 16,2'den 0,2'ye iner. Alt: CLAHE uygulandığında koyulaşan gölge koyu piksel koşuluna
takılır ve maskeye girer (kırmızı, alan +%46). Örnekler kuralla ve yalnız eğitim
görüntülerinden seçilmiştir: üstte zemin renk kayması en büyük görüntü, altta CLAHE ile maskesi en
çok büyüyen `ripe` görüntü (`python -m src.visualize --report`).*

### 3.2 Renk Uzayları

Görüntüler OpenCV ile 8 bitlik BGR olarak okunur ve üç renk uzayına çevrilir. Dönüşümler
`src/color_spaces.py` dosyasındadır. Her uzay üç kanaldan oluşur, ama renk ile parlaklığı
farklı biçimde ayırır.

**RGB.** Kameranın kaydettiği kırmızı, yeşil ve mavi değerleridir (0–255). JPEG görüntüler
sRGB kodlamasıyla saklanır [11]. Bu kodlamada piksel değeri ışık şiddetiyle doğrusal değildir,
yaklaşık 1/2,2 kuvvetiyle artar. RGB'de renk ve parlaklık ayrı kanallarda değildir. Rengi aynı
kalan bir yüzey daha çok ışık aldığında üç kanalın değeri birlikte artar. Bu yüzden sarı
kabuğun gölgedeki kısmı ile kahverengi bir leke RGB'de birbirine yakın değerler alabilir.

**HSV.** HSV, RGB'nin silindirik bir yeniden düzenlemesidir [9]. R, G ve B 0–1 aralığına
ölçeklenir. Parlaklık ve doygunluk şöyle hesaplanır:

  V = max(R, G, B),  S = (V − min(R, G, B)) / V  (V = 0 ise S = 0)

Ton (H) en büyük kanala göre derece cinsinden hesaplanır:

  H = 60 · (G − B) / (V − min)          (V = R ise)
  H = 120 + 60 · (B − R) / (V − min)    (V = G ise)
  H = 240 + 60 · (R − G) / (V − min)    (V = B ise)

H negatif çıkarsa 360 eklenir. OpenCV 8 bitte H'yi 2'ye böler (0–179), S ve V'yi 255 ile
çarpar. V parlaklığı, S rengin canlılığını, H ise rengin kendisini (sarı, yeşil vb.) taşır.
H döngüseldir: 0 ile 179 komşudur, bu yüzden ortalaması dairesel alınır (bkz. 3.4). S veya V
sıfıra yaklaştığında H tanımsızlaşır, yani neredeyse gri ya da siyah bir pikselin tonu
gürültüden ibarettir. Bu durum siyahlaşmış `overripe` muzlarda belirgindir.

**Lab (CIE L\*a\*b\*).** Lab, insan algısına yakın olacak biçimde tasarlanmış bir uzaydır
[10]. İki renk arasındaki Öklid uzaklığı algılanan farka yaklaşık olarak karşılık gelir. Gıda
renginin ölçümünde sık kullanılır [8]. Dönüşüm üç adımda yapılır:

1. sRGB değerleri doğrusal ışık şiddetine çevrilir (gama açma).
2. Doğrusal RGB, 3×3 bir matrisle CIE XYZ uzayına dönüştürülür.
3. D65 beyaz noktasına (Xn, Yn, Zn) göre şu değerler hesaplanır:

  L\* = 116 · f(Y/Yn) − 16
  a\* = 500 · (f(X/Xn) − f(Y/Yn))
  b\* = 200 · (f(Y/Yn) − f(Z/Zn))

Burada f(t) = t^(1/3)'tür; çok küçük t değerlerinde yerine doğrusal bir parça kullanılır.
L\* açıklıktır (0–100). a\* yeşil (−) ile kırmızı (+), b\* mavi (−) ile sarı (+) arasındaki
eksendir. OpenCV 8 bitte L = L\*·255/100, a = a\* + 128, b = b\* + 128 olarak saklar. Bu
yüzden raporda verilen a ve b değerlerinde 128 nötr (gri) noktadır. Muzun olgunlaşması bu
eksenlerde doğrudan görülür. Yeşil kabukta a\* negatiftir, sararınca sıfıra yaklaşır.
b\* sarı kabukta en yüksektir, kabuk kahverengileşip karardıkça düşer.

| Uzay | Kanal | OpenCV 8 bit aralığı | Histogram aralığı (3.4) |
|---|---|---|---|
| RGB | R, G, B | 0–255 | 0–239, 0–207, 0–95 |
| HSV | H | 0–179 | 5–84 |
| HSV | S, V | 0–255 | 16–255, 0–239 |
| Lab | L | 0–255 (L\* × 255/100) | 3–210 |
| Lab | a, b | 0–255 (128 = nötr) | 97–144, 127–206 |

Son sütun, train muz piksellerinin %1–%99 yüzdeliklerine göre seçilen ve 16 bine hizalanan
aralıklardır. a ve b kanallarının dar olması, muz renklerinin Lab'da nötr noktaya yakın küçük
bir bölgede kaldığını gösterir.

**Parlaklık değişimine davranış.** Işık şiddeti k katına çıkarsa (gölge veya pozlama farkı)
kodlanmış R, G, B değerleri de yaklaşık k katına çıkar (255'te kırpılana kadar). Bu
ölçeklemede üç uzay farklı davranır:

- **RGB:** üç kanal da k ile değişir.
- **HSV:** V, k ile ölçeklenir. S ve H kanal oranlarından hesaplandığı için değişmez
  (yuvarlama ve kırpılma dışında).
- **Lab:** L\* değişir. a\* ve b\* de değişir: doğrusal ışık şiddeti yaklaşık k^2,4 ile
  ölçeklenir, küp kök bunu k^0,8'e indirir ve a\*, b\* birlikte bu oranda değişir. Değişmeyen
  yalnızca (a\*, b\*) düzlemindeki açıdır, yani ton açısı h = atan2(b\*, a\*). Rengin
  doygunluğu (kroma) parlaklıkla değişir. Bu yüzden Lab'da a\* ve b\* parlaklıktan yalnızca
  kısmen ayrıdır.

Davranış veride de ölçülmüştür (notebook 01, bölüm 5). Ön işlenmiş train görüntüleri k = 0,6
ile çarpılmış, maske sabit tutularak kanal ortalamaları yeniden hesaplanmıştır. Aşağıda kanal
ortalamalarının medyan kayması, kanalın sınıf içi standart sapmasının katı olarak verilmiştir:

| | R | G | B | H | S | V | L | a\* | b\* |
|---|---|---|---|---|---|---|---|---|---|
| k = 0,6 | 2,40 | 2,86 | 1,01 | 0,00 | 0,00 | 2,58 | 2,77 | 0,58 | 1,85 |

H ve S hiç kaymaz, b\* ise bir sınıf içi standart sapmadan fazla kayar. a\*'nın az kayması,
sarı ve kahverengi kabukta a\*'nın zaten nötre yakın olmasındandır. Tek bir sarı kabuk
pikselinde (BGR 40, 170, 210) k = 0,6 kromayı 67'den 44'e düşürür, ton açısını ise yalnızca
87°'den 89°'ye kaydırır. Aynı pikselin HSV'deki H ve S değerleri değişmez. Bu ölçüm, aydınlatma
dayanıklılığı testinde (3.7) HSV'nin H ve S kanallarının avantajlı olacağı, Lab'ın ise RGB ile
HSV arasında kalacağı hipotezini doğurur. Bu yalnızca bir hipotezdir. Sınıflandırıcı
özniteliklerin hepsini birlikte kullanır ve parlaklık kanallarına ne kadar dayandığı deneyle
ölçülür.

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
koyu-gri bir kabuk şeridi). Maskenin kenarındaki girintiler renk koşulu olmadan ölçüldüğünde,
maskeden düşebilecek alan `overripe` sınıfında medyan olarak muz alanının yaklaşık %0,5'i, en
kötü örneklerde ise %3,5–7'sidir (beyaz küf dahil; bu ölçüm girintideki gölgeyi de saydığı
için bir üst sınırdır). Öznitelikler üzerindeki etkisi de küçüktür: düşen koyu bölgeler maskeye
eklendiğinde leke oranı en fazla 0,011 değişir. Kuralı bu bölgeleri kapsayacak şekilde
genişletmek önerilmez. Soluk ve orta parlaklıktaki pikseller HSV'de muzun yanına düşen
gölgeyle aynı görünür. Muzun dışbükey zarfı içinde maskeden düşen bu tür alanların gözle
incelenen en büyük örneklerinin tamamı gölgedir.

![Segmentasyon adımları ve koyu piksel koşulunun etkisi](figures/pipeline_segmentation.png)

*Şekil 2. Üst: segmentasyon adımları (S'de Otsu, ton aralığı, ikisinin kesişimi, koyu piksel
koşulu, morfoloji, en büyük bileşen ve delik doldurma). Alt: siyahlaşmış bir `overripe` muzda
yalnız renk kuralı muzun küçük bir parçasını bulur; koyu piksel koşulu eklenince maske muzun
tamamını kapsar (kırmızı, alan +%180). Örnekler yalnız eğitim görüntülerinden, kuralla
seçilmiştir: üstte maske alanı sınıf medyanına en yakın `semi_ripe`, altta koyu koşulun maskeyi
en çok büyüttüğü `overripe` görüntü.*

### 3.4 Öznitelik Çıkarma

Öznitelikler ön işlenmiş görüntüden ve yalnızca segmentasyon maskesinin içindeki
piksellerden hesaplanır. Zemin, ışık ve kamera mesafesi sınıfa göre değiştiğinden (bkz. 2)
arka plan pikselleri hiçbir özniteliğe katılmaz. Bütün eşikler `src/config.py` dosyasındadır.
Renk aralıkları yarı açık tanımlanır (`alt ≤ x < üst`), böylece bitişik aralıklarda bir piksel
iki kez sayılmaz.

**Renk uzayına bağlı öznitelikler.** RGB, HSV ve Lab uzaylarının her birinde aynı şablon
uygulanır. Her kanal için ortalama, standart sapma ve medyan hesaplanır. Ayrıca her kanal için
16 binlik bir histogram çıkarılır. Histogram muz piksel sayısına bölünür (toplamı 1), böylece
muzun görüntüde kapladığı alandan bağımsız olur. Histogram aralığı kanalın teorik aralığı
(0–255, H'de 0–179) değildir. Muz pikselleri bazı kanallarda dar bir bölgede kalır: teorik
aralıkla train görüntülerinde Lab a* kanalının 16 bininden yalnız 3'ü, b* kanalının 5'i,
B ve H kanallarının 6'sı ortalamada %1'den fazla doluydu. Üç uzay aynı boyutta ama farklı
çözünürlükte ölçülüyor, karşılaştırma Lab'ın aleyhine bozuluyordu. Bu yüzden her kanalın
aralığı yalnız train görüntülerinin muz piksellerinden belirlenir: %1 ve %99 yüzdelikleri
alınır, genişlik 16'nın katına yuvarlanır (her bin aynı sayıda tam sayı değeri kapsar).
Aralık dışı değerler uç binlere kırpılır, böylece parlaklığı değiştirilmiş ya da dış
görüntülerde de toplam 1 kalır. H'de 150 ve üstü tonlar önce 180 çıkarılarak kırmızı/kahve
tarafına taşınır. Yeni aralıklarla hiçbir bin sütunu hep 0 değildir; ortalamada %1'den fazla
dolu bin sayısı a*'da 13, b*'de 16, B'de 15, H'de 12'dir.

Ton (H) döngüsel bir değişkendir: OpenCV ölçeğinde 0 ile 179 komşudur ve doğrusal ortalama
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

- kahverengi leke: 5 ≤ H < 25, V < 120 ve S < 210;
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
ayrılır ve 3 pikselden küçük bileşenler gürültü olarak atılır.

**Bilinen kısıt: gölgeli kenar şeridi.** Doygunluk koşulları gölgenin çoğunu eler, ama bazı
muzlarda gölgede kalan ince kenar şeridi hâlâ leke sayılır. Örneğin eğitim görüntülerinden
`Green_212`'de leke oranı 0,20, `Green_150`'de 0,13, `Semi_ripe_178`'de 0,07'dir; leke sayılan
piksellerin büyük kısmı gölgeli kenardadır. Bu
hata ham ve yarı olgun muzlarda leke oranını yapay olarak yükseltir ve `semi_ripe`–`ripe`
ayrımını etkileyebilir. Etkinin sınırlı olduğu düşünülmektedir: bu değerler temel modelin aşırı
olgun eşiğinin (0,44, bkz. 4.1) çok altındadır. Sorun bilinçli olarak çözülmeden bırakılmıştır;
hata analizinde (bölüm 5) bu tür örnekler ayrıca belirtilir.

![Sınıf başına leke haritası](figures/spot_maps.png)

*Şekil 3. Kahverengi leke haritası (macenta). Her sınıf için leke oranı sınıf medyanına en yakın
eğitim görüntüsü: 0,03 / 0,09 / 0,12 / 0,89. `semi_ripe` ve `ripe` örneklerinde muzun gölgeli
kenarındaki ince şerit de leke sayılmıştır (yukarıdaki kısıt).*

Kahverengi lekenin ton aralığının üst sınırı başta 30 idi ve sonradan 25'e indirilmiştir. Bu
karar ve ölçümleri yalnızca eğitim görüntüleriyle yapılmıştır. `semi_ripe` sınıfındaki 33
`.jpeg` görüntü (21'i eğitimde) ayrı ve daha loş bir çekim oturumundan gelir. Bu görüntülerde sarı kabuğun
kendisi V < 120 koşulunu sağlar; tonu (H ≈ 27–28) 30 sınırının altında, doygunluğu da 210'un
altında kaldığı için muzun neredeyse tamamı leke sayılıyordu (eğitim kümesinde grup medyanı
0,50). Gerçek leke pikselleri çoğunlukla H 11–22, sağlıklı sarı kabuk ise H 22–28 aralığındadır.
Üst sınır 25'e indirildiğinde grubun medyanı 0,20'ye, `overripe` dışında leke oranı 0,4'ü aşan
eğitim görüntüsü sayısı 19'dan 4'e iner. Bedeli, sarıya yakın tonlu lekelerin bir kısmının
kaybolmasıdır (ör. `Semi_ripe_203`'te 0,38'den 0,26'ya). Sınıf medyanları da değişir: `semi_ripe`
0,15'ten 0,09'a iner ve `ripe`'ın (0,12) altına düşer. Sınır bu sıralamaya bakılarak değil,
yukarıdaki fiziksel gerekçeyle seçilmiştir. Ancak `semi_ripe`–`ripe` ayrımını etkilediği için
sonuçlar yorumlanırken dikkate alınmalıdır. Koyu leke kuralındaki yeşil istisnasının ton sınırı
(30) bu değişiklikten ayrı tutulmuştur. 25'e bağlansaydı, tonu 25–29 olan koyu zeytin-siyah
lekeler de kaybolurdu: bazı `overripe` görüntülerinde leke oranı 0,1'e kadar düşüyordu.

Üç öznitelik çıkarılır:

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
veride aynı özelliğin iki mesafedeki değerleri neredeyse aynıdır (|r| > 0,97). Mesafelerden
biri büyük olasılıkla gereksizdir, ama ayrı bir öznitelik seçimi yapılmamış ve iki mesafe de
tutulmuştur. Ablation'da (4.4) doku grubunun bütününün katkısı zaten küçüktür. Bu yüzden
fazlalığın sonucu belirgin biçimde etkilemesi beklenmez.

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
Train görüntülerinin 53'ünde muz kadrajdan taşar ve maske görüntünün kenarına değer.
Bunların 50'si `unripe` veya `semi_ripe` sınıfındadır. Bu görüntülerde şekil öznitelikleri
muzun kesik halini ölçer; bu, sınıfa bağlı ikinci bir çekim yanlılığıdır.
Şekil öznitelikleri olgunluk yerine muzun sapını veya çekim biçimini öğrenebilir. Bu gruptan
gelen katkı ablation deneyinde ayrıca ölçülmüştür (bkz. 4.4): şekil grubu hiçbir uzayda ve
hiçbir modelde başarıyı artırmaz, Random Forest'taki payı da 0,004'ün altındadır. Yani modeller
bu yanlılıktan yararlanmamaktadır; grup değiştirilmeden bırakılmıştır.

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

Vektörler bütün veri seti için bir kez çıkarılır ve tek bir tabloda saklanır
(`src/extract_features.py`). Görüntü listesi, etiketler, yakın kopya grupları ve eğitim/test
ayrımı sabitlenmiş ayrım dosyasından okunur. Böylece bütün deneyler aynı görüntüleri ve aynı
ayrımı kullanır. Tabloda 818 görüntü ve 199 öznitelik bulunur. Hiçbir görüntüde maske boş
çıkmamış, hiçbir değer NaN olmamıştır. Histogram aralıkları eğitim verisine göre
belirlendikten sonra (bkz. 3.4) hiçbir öznitelik bütün görüntülerde aynı değeri taşımaz; yani
üç renk uzayının 57 boyutunun hepsi gerçekten bilgi taşır.

### 3.6 Sınıflandırma

**Eğitim/test ayrımı.** Veri seti bir kez, yaklaşık %80 eğitim ve %20 test olacak şekilde ve
çekim grupları (bkz. 2) bölünmeden ayrılmıştır (651 / 167 görüntü). Test seti her sınıf için
bütün gruplardan kurulur. Kaba gruplamanın grupları kullanılır, böylece iki gruplamanın hiçbir
grubu bölünmez. Kural şudur: toplamı sınıfın %20'sine ±2 görüntü yakın ve en az iki gruptan
oluşan grup kombinasyonları arasından, sabit tohumla rastgele biri seçilir. Kural yalnızca grup
boyutlarına bakar, hiçbir skora bakmaz. Düz `StratifiedGroupKFold` büyük gruplarda bir sınıfın
testini tek bir çekim bölümüne bırakıyordu; bu da testi temsil edici olmaktan çıkarıyordu. Her
sınıfın test oranı %19,7–21,0'dır ve testte sınıf başına 3–7 grup vardır. Zemini mavi olan 11
karenin tamamı test tarafına düşmüştür; bu kareler eğitimde hiç görülmez ve beyaz dengesinin
referansı olan beyaz kâğıt içermez. Bu yüzden, test sonuçları görülmeden önce, test skorlarının
iki biçimde verilmesine karar verilmiştir: tüm test (167 görüntü, ana sonuç) ve mavi zemin hariç
(156 görüntü, ek sonuç). İki skor yakınsa model zemin değişikliğine dayanıklıdır; belirgin
biçimde farklıysa fark, görülmemiş çekim ortamından kaynaklanır.

Ayrım bir dosyada sabitlenmiştir ve bütün deneylerde aynı test seti kullanılır. Model seçimi,
hiperparametre araması ve çapraz doğrulama yalnızca eğitim kısmında yapılır. Çapraz doğrulama 3
katlıdır, çünkü eğitimde `overripe` sınıfı yalnızca üç çekim bölümünden oluşur; 5 katta bazı
katlarda bu sınıftan hiç örnek kalmaz ve F1-macro yapay olarak düşer. Test seti yalnızca son
değerlendirmede kullanılır.

Ön işleme, segmentasyon ve öznitelik eşikleri bu ayrımdan önce, tüm veri üzerinde seçilmiştir.
Bu seçimler sınıflandırma başarısına göre değil, görüntülerin gözle incelenmesine ve fiziksel
gerekçelere (ör. gölgenin tonu ve doygunluğu korurken yalnızca parlaklığı düşürmesi)
dayanır. Olası bir sızıntıyı kontrol etmek için eşik ölçümleri yeni eğitim kısmıyla
tekrarlanmış ve aynı eşikler elde edilmiştir. Yalnızca eğitim verisinden hesaplanan histogram
aralıkları yeniden hesaplanmış; üç kanalda 1 birimlik kayma olmuştur.

**Modeller ve hiperparametre ızgaraları.** Dört model kullanılır: SVM (RBF çekirdekli), kNN,
Random Forest (300 ağaç) ve Logistic Regression. Her biri bir `Pipeline` içinde
`StandardScaler`'dan sonra gelir; ölçekleme her katta yalnızca o katın eğitim bölümünden
öğrenilir. Hiperparametreler küçük bir ızgarada aranır ve birleşik out-of-fold F1-macro ile
seçilir (bkz. 3.7); seçilen ayar bütün eğitim kısmıyla yeniden eğitilir.

| Model | Hiperparametre | Değerler | Düzenlileştirme güçlenir |
|---|---|---|---|
| SVM | C | 0,1; 1; 10; 100; 1000 | C küçüldükçe |
| SVM | γ | scale; 0,0001; 0,001; 0,01 | γ küçüldükçe (daha düzgün sınır) |
| kNN | komşu sayısı | 3; 5; 9; 15; 25 | komşu arttıkça |
| kNN | ağırlık | eşit; uzaklıkla | — |
| RF | max_depth | sınırsız; 10 | derinlik azaldıkça |
| RF | max_features | √p; 0,3p | — |
| RF | min_samples_leaf | 1; 3; 5; 10 | yaprak büyüdükçe |
| LogReg | α = 1/C | 0,01; 0,1; 1; 10; 100; 1000 | α büyüdükçe |

Izgaralar küçük tutulmuştur, çünkü 651 görüntüde geniş bir ızgara çapraz doğrulama skorunu
iyimser yapar: çok sayıda ayar arasından en iyisini seçmek, şansla iyi çıkan ayarı da seçebilir
(seçim yanlılığı). İlk ızgarada sınır değerler sık seçiliyordu (ör. SVM'de γ = 0,001 ve
C = 100, Logistic Regression'da C = 0,01). Bu, düzenlileştirmenin ızgaranın dışında kalan bir
değerde daha iyi olabileceğini gösterir. Bu yüzden her hiperparametre sınır yönünde bir-iki
adım genişletilmiştir (yukarıdaki tablo). Genişletmenin etkisi eğitim kısmında ölçülmüştür. 9
öznitelik setinin 6'sında en iyi skor değişmemiş, üçünde 0,01'den az artmıştır. En büyük
artış, dar ızgarada sıkışan SVM'dedir (Lab + sabit öznitelikler: 0,823'ten 0,894'e). Yeni ızgara
eskisini kapsadığı için skor düşemez; küçük artışların bir kısmı seçim yanlılığından gelir.
Renk uzaylarının sıralaması değişmemiştir.

**Kural tabanlı temel model (baseline).** Makine öğrenmesi kullanmadan ne kadar başarı elde
edilebildiğini göstermek için, ödevin zorunlu özniteliklerinden üçüyle bir karar listesi
kurulmuştur. Kurallar sırayla denenir ve ilk sağlanan kural sınıfı belirler:

1. kahverengi leke oranı ≥ t₁ ise `overripe`,
2. değilse yeşil piksel oranı ≥ t₂ ise `unripe`,
3. değilse ortalama ton ≥ t₃ ise `semi_ripe`,
4. hiçbiri sağlanmazsa `ripe`.

Kuralların sırası, kullanılan öznitelikler ve yönleri veriden değil, fiziksel gerekçeden
gelir. Aşırı olgun muzda siyahlaşmış bölgelerin tonu güvenilmezdir, ama leke oranı çok
belirgindir; bu yüzden leke kuralı önce gelir. Ham muz yeşil oranıyla, yarı olgun muz ise
olgun muzdan daha yüksek tonuyla (sarı-yeşil tarafı) ayrılır. Veriden yalnızca üç eşik
seçilir. Her eşik, önceki kuralların yakalamadığı eğitim örnekleri üzerinde "bu sınıf / geri
kalanlar" ayrımının dengeli doğruluğunu (duyarlılık ve özgüllüğün ortalaması) en büyük yapacak
şekilde belirlenir. Dengeli doğruluk kullanılır, çünkü kalan örneklerde sınıflar dengesizdir.
Başarı, eğitim kısmı içinde 3 katlı gruplu ve katmanlı çapraz doğrulamayla ölçülür; eşikler
her katta yalnızca o katın eğitim bölümünden yeniden seçilir.

### 3.7 Renk Uzayı Karşılaştırma Deney Tasarımı

**Soru.** Maske, öznitelik şablonu ve sınıflandırıcılar aynı kaldığında, öznitelikleri RGB,
HSV veya Lab'dan çıkarmak sınıflandırma başarısını ve ışık değişimine dayanıklılığı nasıl
etkiler?

**Sabit tutulanlar.** Karşılaştırmanın adil olması için renk uzayı dışındaki her şey sabittir:

- **Maske:** her deneyde aynı HSV segmentasyonu kullanılır (3.3). Üç uzay da aynı piksellere
  bakar.
- **Öznitelik şablonu:** her uzayda kanal başına ortalama, std, medyan ve 16 binlik histogram
  çıkarılır, toplam 57 boyut (3.4–3.5). Histogram aralıkları her kanalda train muz
  piksellerinden aynı kuralla seçilir. Böylece bir uzayın kanalları diğerlerinden daha kaba
  ölçülmez.
- **Veri:** aynı sabit eğitim/test ayrımı (651 / 167, bkz. 3.6) ve aynı tohum kullanılır.
- **Modeller:** SVM (RBF), kNN, Random Forest ve Logistic Regression. Her model bir `Pipeline`
  içinde `StandardScaler` ile birlikte, her uzayda aynı hiperparametre ızgarasıyla eğitilir.
  Hiperparametreler eğitim kısmında 3 katlı `StratifiedGroupKFold` ile seçilir; çekim
  grupları (bkz. 2) katlar arasında bölünmez.
- **Metrikler:** accuracy ve F1-macro. Çapraz doğrulamada her görüntü, kendisini görmemiş bir
  modelle tahmin edilir ve skor bütün katların tahminleri üzerinden tek seferde hesaplanır
  (birleşik out-of-fold skor); yanında katlar arası standart sapma verilir. Katların boyutları
  ve sınıf dağılımları çok farklı olduğundan (ör. bir katta 13 `ripe` görüntü), kat
  ortalaması küçük katlardaki birkaç hataya fazla ağırlık verir. Test seti bütün
  konfigürasyonlar için tek bir değerlendirmede kullanılır ve iki biçimde raporlanır: tüm test
  ve mavi zemin hariç (bkz. 3.6 ve aşağıdaki test protokolü).

**Konfigürasyonlar.**

| # | Öznitelik seti | Boyut | Amaç |
|---|---|---|---|
| E1 | `rgb_*` | 57 | Referans: ham renk temsili |
| E2 | `hsv_*` | 57 | Ton, doygunluk ve parlaklığı ayırmanın etkisi |
| E3 | `lab_*` | 57 | Algısal olarak düzgün uzayın etkisi |
| E4 | `hsv_*` + `lab_*` | 114 | İki uzayın birleşimi ek bilgi katıyor mu? |
| E5 | E1, E2 veya E3 + sabit öznitelikler | 57 + 28 = 85 | Ek öznitelikler varken fark sürüyor mu? |

E1, E2 ve E3 aynı boyuttadır, bu yüzden aralarındaki fark doğrudan renk temsiline
bağlanabilir. E4'ün boyutu iki katıdır. E4, E2'den iyi çıkarsa farkın bir kısmı boyut
artışından gelebilir; sonuç bu not düşülerek yorumlanır. E5'te sabit öznitelikler (leke, renk
oranları, doku ve şekil) her uzayda aynıdır. Leke ve renk oranları HSV eşikleriyle
tanımlandığı için (3.4) E5, HSV'den gelen bilgiyi her uzaya taşır. Bu yüzden E5'te uzaylar
arasındaki farkın E1–E3'tekinden küçük çıkması beklenebilir.

**Aydınlatma dayanıklılığı testi.** Modeller orijinal görüntülerle eğitilir. Ardından tahmin
edilen görüntülerin parlaklığı yapay olarak değiştirilir ve başarı yeniden ölçülür. Geliştirme
sırasında bu, eğitim kısmında çapraz doğrulamayla yapılır: her katta model orijinal görüntülerle
eğitilir, doğrulama katının parlaklığı değiştirilir (4.3). Test seti kilitli kaldığı için bütün
yorumlar bu ölçüme dayanır. En sonda aynı ölçüm test görüntülerinde bir kez tekrarlanır (4.5).

- **Değişim:** okunan görüntünün üç kanalı k ∈ {0,6; 0,8; 1,2; 1,4} katsayısıyla çarpılır ve
  0–255'e kırpılır. Bu, renk değişmeden ışık şiddetinin değişmesine karşılık gelir ve HSV'de
  V'yi ölçeklemekle aynıdır.
- **Zincir:** değiştirilmiş görüntü ön işleme, segmentasyon ve öznitelik çıkarmanın tamamından
  geçer, yani gerçek bir pozlama farkı gibi işlenir. Beyaz dengesi kazançları ölçeklemeden
  etkilenmez, çünkü kazanç kanal ortalamalarının oranıdır.
- **Maske:** maske değişebilir. Segmentasyondaki V < 60 koşulu, karartılmış görüntüde daha çok
  pikseli muz sayar. Maske bütün uzaylarda aynı olduğu için bu etki karşılaştırmayı bozmaz,
  ama mutlak başarıyı düşürür. Bu yüzden maskenin orijinal görüntüden alınıp sabit tutulduğu
  ikinci bir ölçüm de raporlanır. Bu ölçüm yalnızca renk temsilinin etkisini gösterir.
- **Kurallar:** model her k için yeniden eğitilmez. Hiçbir eşik değiştirilmiş veriyle
  ayarlanmaz.

k = 1,4'te muz piksellerinin ortalama %13'ünde en az bir kanal 255'e kırpılır (notebook 01).
Bu düzeyde rengin kendisi de bozulur, sonuçlar bu not düşülerek yorumlanır.

**Tek kanal analizi.** Dokuz kanalın her biri tek başına kullanılır. Kanal başına 19
öznitelik vardır: ortalama, std, medyan ve 16 bin. Her kanal aynı modellerle eğitilir. Böylece
en ayırıcı kanal ve bir uzayın başarısının tek bir kanaldan gelip gelmediği görülür.

**İstatistiksel karşılaştırma.** 3 katlı çapraz doğrulama yalnızca 3 eşleştirilmiş skor verir.
İki yönlü Wilcoxon işaretli sıra testi bu kadar az eşleştirmeyle p < 0,05 düzeyine ulaşamaz (3
eşleştirmede en küçük p = 2/8 = 0,25). Ayrıca katlardaki skorlar birbirinden bağımsız değildir, çünkü eğitim
kümeleri örtüşür. Bu nedenle CV skorları betimsel olarak (birleşik out-of-fold skor ve katlar
arası standart sapma) verilir. İki uzayın
en iyi modelleri arasındaki fark, test setindeki tahminler üzerinde McNemar testiyle sınanır
[12]. Test seti 167 görüntü olduğu için birkaç görüntülük farklar anlamlı çıkmayabilir. Bu da
bir sonuç olarak raporlanır.

**Test protokolü (test görülmeden sabitlendi).** Bütün kararlar eğitim kısmında verildikten
sonra, test seti bir kez kullanılır. Neyin teste gireceği ve nasıl seçileceği önceden
yazılmıştır (proje kaydı `history.txt`, kayıt 53):

- **Modeller:** her öznitelik seti × model, eğitim kısmının tamamıyla ve çapraz doğrulamada
  seçilmiş ayarlarla bir kez eğitilir. Yorum, her setin eğitim CV'sinde en iyi olan modeline
  dayanır; diğer modellerin test skorları da tabloda verilir.
- **Ana model:** eğitim CV'sinde en yüksek birleşik F1-macro'yu veren set ve model (bütün
  öznitelikler, Random Forest, 0,943). Tek görüntü tahmini (`predict.py`) bu modeli kullanır.
- **Skorlar:** accuracy ve F1-macro; tüm test (167) ve mavi zemin hariç (156). Karışıklık
  matrisleri ve yanlış sınıflanan örnekler ana model ve temel model için verilir.
- **McNemar testleri** (iki yönlü, kesin binom [12]; tüm test üzerinde; dört karşılaştırma için
  Holm düzeltmesi [13]): Lab'ın en iyisi – RGB'nin en iyisi, Lab'ın en iyisi – HSV'nin en iyisi, HSV'nin en
  iyisi – RGB'nin en iyisi (E1–E3) ve ana model – temel model.
- **Aydınlatma:** test görüntülerinin parlaklığı k ∈ {0,6; 0,8; 1,2; 1,4} ile değiştirilir
  (maske değişmiş görüntüden). E1–E3'ün en iyi modelleri, Lab + sabit RF, ana model ve temel model
  ölçülür; Lab + sabit RF ve temel model ayrıca parlaklık normalizasyonlu tablolarla.
- Test sonucu ne çıkarsa çıksın öznitelikler, eşikler, ızgaralar ve model seçimi değiştirilmez.

Protokole uyulmuştur. Değerlendirme betiği (`src/evaluate.py`), hiperparametreleri eğitim
kısmında yeniden aradıktan sonra seçilen modellerin bu listeyle aynı olup olmadığını denetler;
farklıysa teste dokunmadan durur. Kontrol geçmiş, test bir kez değerlendirilmiştir (sonuçlar
4.5'te).

**Ön gözlemler (notebook 01).** Sınıflandırıcı eğitmeden, yalnızca train görüntülerinde kanal
ortalamalarının sınıfları nasıl ayırdığına bakılmıştır. Ölçüler Fisher oranı (sınıf
ortalamalarının varyansı / sınıf içi varyansların ortalaması) ve komşu iki sınıfı tek eşikle
ayırmanın AUC'sidir. Bu gözlemler deneyin hipotezleridir:

- **En ayırıcı kanal:** dört sınıfı tek başına en iyi ayıran kanal Lab a\*'dır (Fisher oranı
  7,5). Onu R, G, V ve L (3,8–4,0) izler. En zayıf kanal B'dir (0,03).
- **Komşu sınırlar:** her komşu sınırı farklı kanallar ayırır.
  - Ham–yarı olgun ve yarı olgun–olgun sınırlarını renk kanalları ayırır. Tek eşikle AUC:
    H 1,00 / 0,98; a\* 1,00 / 0,99; R 0,99 / 0,95.
  - Olgun–aşırı olgun sınırını parlaklık kanalları ayırır (V, L, R, G ve b\*'da AUC 1,00). H ve
    a\* bu sınırda neredeyse ayırt edemez (0,61 ve 0,58). Kararmış kabukta ton güvenilir değildir
    (3.2), a\* ise sarı ve kahverengi kabukta nötre yakındır.
- **Uzaylar arası fark:** her uzayın en iyi kanalı, her komşu sınırda benzer düzeydedir. En
  zor sınır olan yarı olgun–olgunda uzay başına en iyi AUC RGB'de 0,95, HSV'de 0,98, Lab'da
  0,99'dur. Tek kanal ölçülerinde uzaylar arasında büyük bir fark beklenmemelidir. Fark,
  kanalların birlikte taşıdığı bilgiden ve ışık değişimine dayanıklılıktan gelebilir.
- **Korelasyon:** kanal ortalamaları arasındaki uzay içi korelasyon (ortalama |r|) HSV'de 0,53,
  RGB'de 0,51, Lab'da 0,33'tür. Lab'ın üç kanalı birbirinden daha bağımsız
  bilgi taşır.

![RGB kanal ortalamaları](figures/channel_boxplots_rgb.png)
![HSV kanal ortalamaları](figures/channel_boxplots_hsv.png)
![Lab kanal ortalamaları](figures/channel_boxplots_lab.png)

*Şekil 4. Her renk uzayında kanal ortalamalarının sınıflara göre dağılımı (eğitim görüntüleri,
notebook 01).*

## 4. Deneyler ve Sonuçlar
### 4.1 Model Karşılaştırması

Bütün sonuçlar eğitim kısmında (651 görüntü), çekim gruplarına göre 3 katlı çapraz
doğrulamayla elde edilmiştir: her model 3 kez, eğitim kısmının üçte ikisiyle eğitilip kalan üçte
birde sınanır; son model bütün eğitim kısmıyla bir kez daha eğitilir. Bütün seçimler bu
sonuçlarla yapılmış, test seti en sonda bir kez kullanılmıştır (sonuçlar 4.5'te).

| Model | F1-macro (ana gruplama) | F1-macro (kaba gruplama) | Seçilen hiperparametreler |
|---|---|---|---|
| Kural tabanlı temel model | **0,936** (± 0,025) | 0,939 (± 0,029) | 3 eşik |
| Random Forest | **0,943** (± 0,036) | 0,945 (± 0,042) | 300 ağaç, max_features 0,3, min_samples_leaf 10 |
| kNN | 0,895 (± 0,028) | 0,894 (± 0,027) | 9 komşu, uzaklık ağırlıklı |
| Logistic Regression | 0,853 (± 0,078) | 0,856 (± 0,081) | α = 1000 (C = 0,001) |
| SVM (RBF) | 0,826 (± 0,138) | 0,831 (± 0,132) | C = 10, γ = 0,0001 |

*Bütün öznitelikler (199). Birleşik out-of-fold F1-macro; parantez içinde F1'in katlar arası
standart sapması. Kaba gruplamada art arda üç gün seti tek gruptur.*

199 öznitelikle eğitilen ML modellerinin hiçbiri, üç fiziksel öznitelik kullanan temel modeli
belirgin biçimde geçememektedir. En iyi ML modeli olan Random Forest temel modelin 0,007
üstündedir. Bu fark katlar arası standart sapmanın (0,036) çok altındadır, yani iki model aynı
düzeydedir. SVM ve Logistic Regression belirgin biçimde geride ve kararsızdır (katlar arası
standart sapma 0,08–0,14). Logistic Regression ızgaradaki en güçlü düzenlileştirmeyi (α = 1000),
SVM en düzgün çekirdeği (γ = 0,0001) seçmiştir (bkz. 3.6). Olası yorum: bu yüksek boyutlu
modeller ancak çok basit bir karar sınırıyla genelleşebilmektedir. Bu sonuç, yalnızca kopya
gruplamasıyla ölçülen ilk skorlarla (ML modellerinde
0,96–0,97, temel modelde 0,89) tam bir tezat oluşturur. Açıklaması şudur: eğitimde görülmemiş bir
çekim ortamı (zemin, ışık, kamera) doğrulama kısmına düştüğünde, mutlak renk istatistiklerine ve
histogramlara dayanan yüksek boyutlu modeller ortama özgü ipuçlarını ezberlemiş olduklarından
genelleşemez. Leke oranı, yeşil piksel oranı ve ortalama ton ise ortam değişse de anlamını korur.
İki gruplamanın sonuçları arasındaki fark en fazla 0,005'tir; aynı muzun art arda günlerinin ayrı
gruplarda kalması sonucu değiştirmemektedir. Katların oluşumundaki küçük farklar (ör. grup
numaralarının sırası) sonucu ±0,005 kadar oynatır; bu düzeydeki farklar anlamlı sayılmamalıdır.

**Kural tabanlı temel model.** Bütün eğitim kısmında seçilen eşikler: leke oranı ≥ 0,436 →
`overripe`, yeşil oranı ≥ 0,123 → `unripe`, ortalama ton ≥ 23,8 → `semi_ripe`, aksi hâlde
`ripe`. Ton eşiği katlar arasında kararlıdır (23,83–23,93). Leke (0,43–0,47) ve yeşil oranı
(0,114–0,139) eşikleri biraz daha değişir.

| Gerçek \ Tahmin | `unripe` | `semi_ripe` | `ripe` | `overripe` |
|---|---|---|---|---|
| `unripe` | **152** | 17 | 0 | 0 |
| `semi_ripe` | 6 | **144** | 11 | 0 |
| `ripe` | 0 | 5 | **151** | 2 |
| `overripe` | 0 | 0 | 1 | **162** |

*Kural tabanlı temel modelin eğitim kısmındaki çapraz doğrulama karışıklık matrisi (her örnek,
eşikleri kendisini görmeden seçilmiş bir modelle tahmin edilmiştir).*

Hataların neredeyse tamamı komşu sınıflar arasındadır: `unripe` → `semi_ripe` (17),
`semi_ripe` ↔ `ripe` (16). `overripe` sınıfı neredeyse hatasız ayrılır.

**Testte.** Bütün öznitelikleri kullanan modellerin test F1-macro'su: Random Forest 0,750,
Logistic Regression 0,734, SVM 0,733, kNN 0,725; temel model 0,736. Eğitim CV'sinde 0,83 ile 0,94
arasına yayılan modeller testte 0,03'lük bir aralığa toplanır ve hepsi temel modelle aynı
düzeydedir (ana model ile temel model arasında McNemar p = 1). Testte `overripe` sınıfı, eğitim
CV'sinin aksine, en çok hatanın yapıldığı sınıftır (bkz. 4.5 ve bölüm 5).

![Temel modelin eğitim CV karışıklık matrisi](figures/baseline_confusion_cv.png)

*Şekil 5. Kural tabanlı temel modelin eğitim kısmındaki çapraz doğrulama karışıklık matrisi
(satır normalize).*

### 4.2 Renk Uzayı Karşılaştırması

Bütün sonuçlar eğitim kısmında, 3 katlı gruplu çapraz doğrulamayla ve birleşik out-of-fold
F1-macro ile elde edilmiştir. Her öznitelik setinde dört model aynı ızgarayla aranmıştır. Test
sonuçları bölümün sonunda ve 4.5'tedir.

| Deney | Öznitelikler | Boyut | SVM | kNN | RF | LogReg | En iyi |
|---|---|---|---|---|---|---|---|
| E1 | RGB | 57 | 0,773 | 0,722 | 0,776 | 0,736 | 0,776 |
| E2 | HSV | 57 | 0,846 | 0,850 | 0,817 | 0,900 | 0,900 |
| E3 | Lab | 57 | 0,850 | **0,933** | 0,923 | 0,921 | **0,933** |
| E4 | HSV + Lab | 114 | 0,824 | 0,896 | 0,879 | 0,919 | 0,919 |
| E5 | RGB + sabit | 85 | 0,822 | 0,786 | 0,887 | 0,747 | 0,887 |
| E5 | HSV + sabit | 85 | 0,863 | 0,861 | 0,842 | 0,839 | 0,863 |
| E5 | Lab + sabit | 85 | 0,894 | 0,916 | **0,941** | 0,908 | **0,941** |
| — | yalnız sabit | 28 | 0,766 | 0,743 | 0,800 | 0,770 | 0,800 |
| — | hepsi | 199 | 0,826 | 0,895 | **0,943** | 0,853 | **0,943** |
| — | temel model | 3 | | | | | 0,936 |

*Sabit öznitelikler: leke, renk oranı, GLCM, LBP ve şekil (28). Katlar arası standart sapma
grafikte hata çubuğu olarak gösterilmiştir (`results/figures/color_space_bar.png`).*

**Renk uzayı sıralaması.** Aynı öznitelik şablonu ve aynı boyutta (57) renk uzayları belirgin
biçimde ayrışır: en iyi modellere göre Lab (0,933) > HSV (0,900) > RGB (0,776). Lab, dört modelin
dördünde de HSV'den ve RGB'den iyidir. Fark RGB'de en büyüktür; RGB'de bütün modeller
0,72–0,78 aralığında kalır. Bu sıralama hipotezle (HSV/Lab > RGB) uyumludur. HSV ile Lab'ı
birleştirmek (E4) Lab'ın tek başına verdiğinden fazlasını vermez; boyut iki katına çıkar ama ek
bilgi gelmez. Renk uzayından bağımsız sabit öznitelikler eklendiğinde (E5) Lab yine en iyisidir:
Lab + sabit en iyi sonucu verir (Random Forest 0,941) ve temel modelle aynı düzeye ulaşır. Ancak
sıralamanın geri kalanı değişir: RGB + sabit (0,887), HSV + sabit'ten (0,863) iyidir. Sabit
öznitelikler RGB'nin en büyük eksiğini (ton ve leke bilgisi) kapatır, HSV'ye ise az şey ekler,
çünkü HSV'nin ton kanalı bu bilginin bir kısmını zaten taşır. Yani uzaylar arası fark, tek başına
renk öznitelikleri kullanıldığında en belirgindir. Bütün öznitelikler (199) birlikte
kullanıldığında Random Forest 0,943 alır; bu, Lab + sabit setinden (0,941) ayırt edilemez.

**Tek kanal analizi.** Her kanalın 19 özniteliği (ortalama, standart sapma, medyan ve 16 binlik
histogram) tek başına kullanıldığında en ayırıcı kanal H'dir (kNN 0,883). Onu L (0,781), R (0,767)
ve V (0,762) izler. En zayıf kanallar B (0,351) ve S'dir (0,459). Eğitim kümesinde Fisher oranına
göre en ayırıcı görünen a\* (bkz. 3.7), dört sınıfı tek başına ayırmakta orta düzeydedir (0,729):
a\* ham–yarı olgun–olgun geçişini iyi ayırır, ama olgun–aşırı olgun sınırında neredeyse
bilgisizdir. Lab'ın birlikte başarısı, L'nin parlaklık bilgisi ile a\* ve b\*'nin renk bilgisinin
birbirini tamamlamasından gelir. Bu da ön gözlemlerdeki "uzaylar arası fark tek kanaldan değil,
kanalların birlikte taşıdığı bilgiden gelebilir" beklentisini destekler.

**Testte.** Her setin eğitim CV'sinde seçilen modeliyle test F1-macro: RGB 0,709, HSV 0,721, Lab
0,684; RGB + sabit 0,747, HSV + sabit 0,740, Lab + sabit 0,728. Eğitim CV'sindeki sıra (Lab > HSV >
RGB) testte korunmaz ve uzaylar arasındaki farklar birkaç görüntüye iner. McNemar testlerinin
hiçbiri anlamlı değildir (bkz. 4.5). Testte aynı uzayın farklı modelleri arasındaki fark
(örneğin Lab'da 0,684–0,753), uzaylar arasındaki farktan büyüktür. Yani testte renk uzayının
etkisi, model seçiminin ve görülmemiş çekim bölümünün etkisinin altında kalmıştır.

![Renk uzayı karşılaştırması](figures/color_space_bar.png)

*Şekil 6. Deney ve model başına eğitim CV F1-macro'su; hata çubukları katlar arası standart
sapma.*

![Tek kanal analizi](figures/color_space_channels.png)

*Şekil 7. Her kanalın 19 özniteliği tek başına kullanıldığında eğitim CV F1-macro'su.*

### 4.3 Aydınlatma Dayanıklılığı

Model her katta orijinal görüntülerle eğitilmiş, doğrulama katı ise parlaklığı k ile çarpılmış
görüntülerden tahmin edilmiştir (k = 0,6 / 0,8 / 1,2 / 1,4; görüntü bütün zincirden geçirilir).
Aynı ölçümün test görüntülerindeki sonucu bölümün sonunda ve 4.5'tedir.

| Öznitelik seti | Model | k = 0,6 | 0,8 | 1,0 | 1,2 | 1,4 |
|---|---|---|---|---|---|---|
| RGB (E1) | RF | 0,132 | 0,317 | 0,776 | 0,553 | 0,410 |
| HSV (E2) | LogReg | 0,330 | 0,600 | 0,900 | 0,791 | 0,586 |
| Lab (E3) | kNN | 0,434 | 0,764 | 0,933 | 0,852 | 0,679 |
| Lab (E3) | RF | 0,532 | 0,894 | 0,923 | 0,844 | 0,745 |
| Lab + sabit (E5) | RF | 0,569 | **0,901** | 0,941 | 0,866 | 0,765 |
| hepsi | RF | 0,554 | 0,900 | **0,943** | 0,901 | 0,794 |
| temel model | — | **0,796** | 0,893 | 0,936 | **0,918** | **0,798** |

*F1-macro, birleşik out-of-fold. Her uzayın en iyi modelleri gösterilmiştir; bütün modeller
`results/metrics/color_space_robustness.csv` ve `results/figures/color_space_robustness.png`.*

Parlaklık değişimi bütün renk temsillerini etkiler, ama etkisi uzaya göre çok farklıdır. RGB en
kırılgan uzaydır: k = 0,6'da RGB modelleri dört sınıflı problemde şans düzeyinin (yaklaşık 0,25)
bile altına iner (0,13–0,21). HSV ve Lab
daha dayanıklıdır, Lab en dayanıklısıdır. Bu sıralama, renk ile parlaklığın RGB'de iç içe, HSV ve
Lab'da ise kısmen ayrı tutulmasıyla uyumludur. Ancak HSV ve Lab da beklenenden çok
etkilenmektedir. Nedeni, şablonun her uzaydan parlaklık kanalını da (V, L) ve kanal
histogramlarını içermesidir: H ve S parlaklıktan bağımsız olsa da V'nin ortalaması ve
histogramı k ile birlikte kayar. Ayrıca a\* ve b\* de Lab'da parlaklıkla ölçeklenir (bkz. 3.2).
Bu açıklama 4.4'teki parlaklık kanalı deneyiyle doğrulanmıştır: V çıkarılınca HSV'nin
k = 0,6'daki F1'i 0,363'ten 0,753'e çıkar.

En dayanıklı yöntem temel modeldir (k = 0,6'da 0,796, k = 1,4'te 0,798). Kullandığı ton (H) ve
yeşil oranı parlaklıktan büyük ölçüde bağımsızdır. Leke oranı ise mutlak parlaklık eşikleri
(V < 120, V < 60) içerdiği için temel modeldeki düşüşün olası kaynağıdır. 4.4'teki parlaklık
normalizasyonu deneyi bunu destekler: eşikler göreli olunca temel modelin k = 0,6'daki F1'i
0,796'dan 0,907'ye çıkar. Koyulaşma (k < 1), parlaklaşmadan (k > 1) daha zararlıdır. Olası açıklamalar:
koyulaşan sağlıklı kabuk mutlak eşiklerin altına iner ve leke ya da siyahlaşmış bölge gibi
görünür; parlaklaşmada ise piksellerin bir kısmı 255'e kırpılır (k = 1,4'te muz piksellerinin
%13'ünde, bkz. 3.7).

Maskenin değişen görüntüden mi yoksa orijinalden mi alındığı sonucu en fazla 0,05 değiştirir.
Yani düşüş segmentasyondan değil, özniteliklerin kendisinden gelir.

**Testte.** Test görüntülerinin parlaklığı aynı biçimde değiştirildiğinde sıra korunur: k = 0,6'da
RGB 0,124, HSV 0,384, Lab 0,497 (her uzayın seçilen modeli). Renk ve parlaklığın ayrı tutulduğu
uzayların daha dayanıklı olduğu sonucu testte de geçerlidir. Eğitim CV'sinde açık ara en
dayanıklı olan temel model, testte Lab + sabit RF ile aynı düzeydedir (k = 0,6'da 0,582'ye karşı
0,592; k = 1,4'te 0,612'ye karşı 0,657). Zemine göre parlaklık
normalizasyonu eğriyi testte de düzleştirir (bkz. 4.4 ve 4.5).

![Aydınlatma dayanıklılığı](figures/color_space_robustness.png)

*Şekil 8. Parlaklık katsayısına göre eğitim CV F1-macro'su (doğrulama katının parlaklığı
değiştirilmiş).*

### 4.4 Ablation

Renk uzayından bağımsız (sabit) öznitelikler dört gruba ayrılmıştır: leke (`spot_*`, 3
öznitelik), renk oranı (`ratio_*`, 2), doku (GLCM ve LBP, 20) ve şekil (`shape_*`, 3). Her renk
uzayında iki tasarım koşulmuştur:

- **Ekleyerek:** renk → + leke → + renk oranı → + doku → + şekil. Her adımdaki fark eklenen
  gruba bağlanır, ama bir grubun katkısı kendisinden önce eklenen gruplara bağlıdır.
- **Birini çıkararak:** renk + bütün gruplar setinden her seferinde bir grup çıkarılır;
  ΔF1 = F1(tümü) − F1(tümü − grup). Bu ölçüm ekleme sırasından bağımsızdır ve grubun
  bilgisinin diğer gruplarca karşılanamayan kısmını gösterir.

Modeller, ızgaralar, katlar ve ölçüt 4.2 ile aynıdır (yalnız train, birleşik out-of-fold
F1-macro; test seti kullanılmamıştır). F1'in katlar arası standart sapması çoğunlukla
0,02–0,13 arasındadır. Bütün setler aynı katlarla ölçüldüğü için farklar eşleştirilmiş olsa da 0,02'nin
altındaki farklar gürültü düzeyinde kabul edilmiştir.

**Ekleyerek (orijinal parlaklık).**

| Uzay | Model | renk | + leke | + renk oranı | + doku | + şekil |
|---|---|---|---|---|---|---|
| RGB | RF | 0,776 | 0,878 | 0,877 | **0,898** | 0,887 |
| RGB | 4 model ort. | 0,752 | 0,785 | 0,788 | 0,813 | 0,810 |
| HSV | LogReg | **0,900** | 0,897 | 0,900 | 0,857 | 0,839 |
| HSV | 4 model ort. | 0,853 | 0,859 | 0,864 | 0,860 | 0,851 |
| Lab | RF | 0,923 | 0,931 | 0,936 | 0,935 | **0,941** |
| Lab | 4 model ort. | 0,907 | 0,909 | 0,910 | 0,914 | 0,915 |

*Temel model: 0,936. Bütün modeller `results/metrics/ablation.csv` ve
`results/figures/ablation_cumulative.png`.*

Sabit grupların katkısı renk uzayına bağlıdır. RGB'de belirgindir: RF'de yalnız leke grubu
F1'i 0,776'dan 0,878'e çıkarır, doku kNN ve SVM'de 0,04–0,05 ekler. HSV'de ortalama değişmez;
LogReg'de doku eklenince F1 0,04 düşer. Lab'da ortalama 0,008 artar, yani değişmez; RF'deki
0,018'lik artış gürültü sınırındadır. Tek istisna SVM'dir (0,850 → 0,894), ama SVM Lab'da en
zayıf modeldir ve artıştan sonra da diğer modellerin altında kalır. Olası açıklama (ayrıca ölçülmedi): leke ve renk oranı
öznitelikleri HSV ton ve parlaklık eşiklerinden türetilir. RGB şablonunda ton bilgisi yoktur,
bu gruplar o eksiği kapatır. HSV'de ton zaten şablondadır. Lab'da ise a\*, b\* ve L
histogramları kahverengi, koyu ve yeşil bölgeleri doğrudan taşır.

**Birini çıkararak (orijinal parlaklık).** 48 ölçümün (3 uzay × 4 grup × 4 model) 41'inde
|ΔF1| ≤ 0,02'dir. Belirgin istisnalar: RGB'de doku çıkarılınca SVM ve kNN 0,06 kaybeder; HSV'de
LogReg, leke ya da doku çıkarılınca 0,05 kazanır; HSV'de RF, leke çıkarılınca 0,03 kaybeder.
Lab'da hiçbir grubun çıkarılması 0,02'den fazla değişiklik yaratmaz (en fazla 0,017); yani Lab renk öznitelikleri varken hiçbir sabit grup tek başına vazgeçilmez değildir
(`results/figures/ablation_leave_one_out.png`).

**Öznitelik önemi.** Renk + bütün gruplarla eğitilmiş RF'nin safsızlık öneminde renk
öznitelikleri toplamda baskındır (0,62–0,80). Ama renk grubunda 57 öznitelik vardır. Öznitelik
başına ortalamada leke (0,03–0,08) ve renk oranı (0,03–0,06), renk özniteliklerinin (0,011–0,014)
2–7 katıdır. Doku yalnız RGB'de dikkate değer bir pay alır (toplam 0,12). Şeklin payı her uzayda
0,004'ün altındadır. Safsızlık önemi ilişkili ve çok değerli özniteliklerde yanlı olduğundan
bu sonuç yalnız destekleyici gösterge olarak verilmiştir
(`results/figures/feature_importance.png`).

**Aydınlatma.** 4.3'teki ölçüm her ekleme adımı için tekrarlanmıştır. Tablo dört modelin
ortalamasını verir. Adım başına en iyi model alınsaydı model değişimi grubun etkisine
karışırdı: örneğin Lab'da yalnız renkle en iyi model kNN'dir (k = 0,6'da 0,434), oysa RF yalnız
renkle de 0,532 alır.

| Uzay | k | renk | + leke | + renk oranı | + doku | + şekil |
|---|---|---|---|---|---|---|
| RGB | 0,6 | 0,179 | 0,243 | 0,253 | 0,281 | 0,282 |
| RGB | 1,4 | 0,439 | 0,479 | 0,493 | 0,492 | 0,505 |
| HSV | 0,6 | 0,363 | 0,455 | 0,487 | 0,478 | 0,529 |
| HSV | 1,4 | 0,607 | 0,612 | 0,621 | 0,624 | 0,651 |
| Lab | 0,6 | 0,513 | 0,531 | 0,570 | **0,582** | 0,569 |
| Lab | 1,4 | 0,697 | 0,706 | 0,717 | 0,704 | 0,721 |

*F1-macro, dört modelin ortalaması; maske değişmiş görüntüden. Temel model: k = 0,6'da 0,796,
k = 1,4'te 0,798. Bütün modeller ve katsayılar `results/metrics/ablation_robustness.csv`.*

Orijinal parlaklıkta katkısı görünmeyen gruplar koyulaşmada fark yaratır. k = 0,6'da leke ve
renk oranı birlikte F1'i her uzayda artırır (RGB +0,07, HSV +0,12, Lab +0,06). Bu artış 12 uzay ×
model ölçümünün 11'inde aynı yöndedir; tek istisna Lab'da SVM'dir (−0,03). Doku ve şeklin etkisi
ise modelden modele işaret değiştirir. HSV'deki son adımdaki artış (+0,05) çoğunlukla tek
modelden (LogReg, 0,446 → 0,625) gelir. Parlaklaşmada (k = 1,4) etkiler daha küçüktür. Buna
rağmen en iyi set bile temel modelin çok altında kalır (Lab k = 0,6'da 0,582'ye karşı 0,796). Modelde baskın olan renk öznitelikleri
(önemin %62–80'i) parlaklıkla birlikte kayar; sabit gruplar bu kaymayı ancak kısmen
dengeleyebilir. Bu açıklama aşağıdaki parlaklık kanalı deneyiyle sınanmıştır.

**Parlaklık kanalı.** Kaymanın parlaklık kanalından gelip gelmediğini sınamak için HSV'den V'nin,
Lab'dan L'nin 19 özniteliği çıkarılmıştır (öznitelik çıkarma değişmez, yalnız sütun seçimi). Işık
şiddeti ölçeklenince H ve S değişmez, V ve L ise ölçekle kayar (bkz. 3.2).

| Öznitelik seti | k = 0,6 | 0,8 | 1,0 | 1,2 | 1,4 |
|---|---|---|---|---|---|
| HSV | 0,363 | 0,622 | 0,853 | 0,771 | 0,607 |
| HSV − V | 0,753 | 0,768 | 0,774 | 0,747 | 0,675 |
| HSV − V + sabit | 0,710 | 0,770 | 0,792 | 0,762 | 0,712 |
| Lab | 0,513 | 0,809 | 0,907 | 0,827 | 0,697 |
| Lab − L | 0,676 | 0,834 | 0,886 | 0,815 | 0,730 |
| Lab − L + sabit | 0,681 | 0,850 | 0,891 | 0,828 | 0,752 |
| temel model | 0,796 | 0,893 | 0,936 | 0,918 | 0,798 |

*F1-macro, dört modelin ortalaması; maske değişmiş görüntüden. Model bazında değerler
`results/metrics/ablation_luminance.csv`, figür `results/figures/ablation_luminance.png`.*

Parlaklık kanalı, aydınlatma çöküşünün ana kaynağıdır. V çıkarılınca HSV'nin k = 0,6'daki F1'i iki
katına çıkar (0,363 → 0,753) ve eğri neredeyse düzleşir (k = 0,6–1,2 arasında 0,75–0,77). Bu,
dört modelin hepsinde görülür (en az +0,28). Bedeli orijinal parlaklıktaki kayıptır: HSV'de
−0,08 (0,853 → 0,774). Olası nedeni (ayrıca ölçülmedi), V'nin siyahlaşmış muzları ayırmak gibi
gerçek bir bilgi de taşımasıdır. Lab'da
kazanç daha küçük (0,513 → 0,676), bedel de küçüktür (−0,02). Kalan düşüşün olası nedeni a\* ve
b\*'nin de parlaklıkla ölçeklenmesidir (bkz. 3.2). Parlaklaşmada (k = 1,4) kazanç sınırlıdır;
olası nedeni piksellerin 255'e kırpılmasıyla H ve S'nin de bozulmasıdır. Dört modelin ortalamasında
hiçbir set, hiçbir parlaklıkta temel modele ulaşmaz. Model bazında temel modeli 0,02'den fazla
geçen tek durum HSV − V ile LogReg'dir: k = 0,6'da temel modelin üstündedir (0,824'e karşı
0,796), ama orijinal parlaklıkta geride kalır (0,833'e karşı 0,936). Birkaç başka durumda (ör.
Lab − L + sabit, RF, k = 0,8'de 0,908'e karşı 0,893) fark 0,02'nin altındadır.

**Zemine göre parlaklık normalizasyonu.** Parlaklık kanalını atmak yerine parlaklığı göreli
yapmak da denenmiştir: ön işlemede zemin sabit bir parlaklığa getirilir (bkz. 3.1). Maske,
leke, renk oranı ve bütün renk öznitelikleri normalize edilmiş görüntüden çıkar. Eşiklerin
hiçbiri yeniden ayarlanmamıştır; hedef eğitim medyanı olduğu için tipik bir görüntü az
değişir. Setler, modeller, katlar ve aydınlatma testi yukarıdakilerle aynıdır.

| Öznitelik seti | Tablo | k = 0,6 | 0,8 | 1,0 | 1,2 | 1,4 |
|---|---|---|---|---|---|---|
| RGB | mevcut | 0,179 | 0,427 | 0,752 | 0,609 | 0,439 |
| RGB | normalize | 0,678 | 0,679 | 0,682 | 0,711 | 0,661 |
| HSV | mevcut | 0,363 | 0,622 | 0,853 | 0,771 | 0,607 |
| HSV | normalize | 0,812 | 0,817 | 0,813 | 0,821 | 0,807 |
| Lab | mevcut | 0,513 | 0,809 | **0,907** | 0,827 | 0,697 |
| Lab | normalize | **0,892** | **0,895** | 0,894 | 0,875 | 0,815 |
| Lab + sabit, RF | mevcut | 0,569 | 0,901 | **0,941** | 0,866 | 0,765 |
| Lab + sabit, RF | normalize | **0,925** | **0,926** | 0,926 | 0,864 | 0,766 |
| temel model | mevcut | 0,796 | 0,893 | **0,936** | **0,918** | 0,798 |
| temel model | normalize | **0,907** | **0,913** | 0,911 | 0,889 | 0,786 |

*F1-macro; model adı verilmeyen satırlar dört modelin ortalaması. Maske değişmiş görüntüden.
Bütün setler ve modeller `results/metrics/ablation_exposure.csv`, figür
`results/figures/ablation_exposure.png`.*

Normalizasyon koyulaşmaya karşı çöküşü ortadan kaldırır: k = 0,6–1,0 arasında eğriler
neredeyse düzdür. Temel model de k = 0,6'da 0,796'dan 0,907'ye çıkar, çünkü leke tanımındaki
mutlak parlaklık eşikleri (V < 120, V < 60) göreli hâle gelir. Parlaklaşmada kazanç daha
küçüktür. k = 1,4'te görüntülerin %87'sinde zemin 255'e kırpılır, referans kaybolur ve
katsayı ışık değişimini ancak kısmen geri alabilir. Lab + sabit RF'de ve temel modelde
k ≥ 1,2'de normalizasyonun kazancı kalmaz. Renk uzaylarının sırası normalizasyonla değişmez
(Lab > HSV > RGB); en büyük kazanç RGB'dedir, çünkü RGB'de parlaklık her kanala karışmıştır.

Bedeli orijinal parlaklıktaki kayıptır. Kayıp küçüktür (en iyi modelde 0,941'den 0,926'ya,
temel modelde 0,936'dan 0,911'e), ama tutarlıdır: k = 1'de 7 set × 4 modelin 27'sinde ve temel
modelde normalize edilmiş tablo daha düşüktür. Olası bir neden (kanıt sayılmaz) çekim
yanlılığıdır. Zeminin medyan parlaklığı tek başına kullanıldığında gruplu çapraz doğrulamada
F1-macro 0,36'dır (dört sınıfta şans 0,25); `ripe` çekimlerinde zemin daha parlaktır (medyan
209, diğer sınıflarda 193–195). Mutlak parlaklık bu ipucunu modele taşır, normalizasyon ise
siler. Diğer olası neden, zemin tahminindeki hatanın (gölge, kâğıdın kıvrımı) her görüntüye
yeni bir parlaklık hatası eklemesidir. İki neden ayrıca ayrıştırılmamıştır.

Bu deneyin bir sınırı da vardır. Yapay test görüntünün tamamını tek bir katsayıyla çarpar;
normalizasyon da tam olarak bu çarpımı geri alır. Bu yüzden koyulaşmadaki kazanç kısmen
deneyin tasarımından gelir. Gölge gibi bölgesel ışık değişimlerinde ya da zemini beyaz kâğıt
olmayan görüntülerde etkisi daha küçük olur. Bu nedenlerle ana zincir normalizasyonsuz
bırakılmış, normalizasyon dayanıklılığı artırmanın bir yolu olarak raporlanmıştır.

![Ablation, ekleyerek](figures/ablation_cumulative.png)

*Şekil 9. Ablation, ekleyerek: renk → + leke → + renk oranı → + doku → + şekil; kesikli çizgi
temel model.*

![Ablation, birini çıkararak](figures/ablation_leave_one_out.png)

*Şekil 10. Ablation, birini çıkararak: ΔF1 = F1(tümü) − F1(tümü − grup); pozitif değer, grup
çıkarılınca başarının düştüğünü gösterir.*

![Ablation ve aydınlatma](figures/ablation_robustness.png)

*Şekil 11. Her ekleme adımında aydınlatma dayanıklılığı (dört modelin ortalaması).*

![Öznitelik önemi](figures/feature_importance.png)

*Şekil 12. Random Forest safsızlık önemi, grup bazında: toplam ve öznitelik başına.*

![Parlaklık kanalı deneyi](figures/ablation_luminance.png)

*Şekil 13. V ve L çıkarılınca aydınlatma dayanıklılığı (dört modelin ortalaması).*

![Zemine göre parlaklık normalizasyonu](figures/ablation_exposure.png)

*Şekil 14. Zemine göre parlaklık normalizasyonuyla ve normalizasyonsuz aydınlatma dayanıklılığı.*
### 4.5 Test Seti (Tek Değerlendirme)

Test seti, 3.7'deki protokolle ve bütün kararlar verildikten sonra bir kez kullanılmıştır.
Hiperparametreler yeniden yalnızca eğitim kısmında aranmış; her deneyin seçilen modeli ve ana
model, önceden dondurulmuş listeyle aynı çıkmıştır. Test sonucu görüldükten sonra hiçbir
öznitelik, eşik, ızgara veya model değiştirilmemiştir; bundan sonrası yalnızca incelemedir.

| Deney | Model | F1 (eğitim CV) | F1 (tüm test, 167) | F1 (mavi hariç, 156) | Accuracy (test) |
|---|---|---|---|---|---|
| hepsi (ana model) | RF | 0,943 | **0,750** | **0,750** | 0,754 |
| E5 RGB + sabit | RF | 0,887 | 0,747 | 0,739 | 0,754 |
| E5 HSV + sabit | SVM | 0,863 | 0,740 | 0,740 | 0,743 |
| temel model | — | 0,936 | 0,736 | 0,736 | 0,754 |
| E5 Lab + sabit | RF | 0,941 | 0,728 | 0,728 | 0,737 |
| E2 HSV | LogReg | 0,900 | 0,721 | 0,720 | 0,731 |
| E4 HSV + Lab | LogReg | 0,919 | 0,717 | 0,717 | 0,725 |
| E1 RGB | RF | 0,776 | 0,709 | 0,705 | 0,725 |
| E3 Lab | kNN | 0,933 | 0,684 | 0,684 | 0,695 |
| yalnız sabit | RF | 0,800 | 0,679 | 0,679 | 0,689 |

*Her deneyin eğitim CV'sinde seçilen modeli. Bütün modeller `results/test/test_scores.csv`.*

**Eğitim ile test arasındaki fark.** Eğitim kısmındaki çapraz doğrulama yaklaşık 0,94 veren
yöntemler testte yaklaşık 0,74'e düşmüştür. Fark bütün yöntemlerde benzerdir, temel modelde de
vardır (0,936 → 0,736). Bu yüzden nedeni tek bir modelin aşırı uyumu değil, test setinin eğitim
kısmından farklı olmasıdır (bkz. bölüm 5). Mavi zeminli 11 kare çıkarıldığında skor en fazla
0,008 değişir; zemin değişikliği bir sorun yaratmamıştır.

**Karışıklık matrisleri.** Satırlar gerçek, sütunlar tahmin edilen sınıftır.

| Ana model (RF) | `unripe` | `semi_ripe` | `ripe` | `overripe` |
|---|---|---|---|---|
| `unripe` | **43** | 0 | 0 | 0 |
| `semi_ripe` | 0 | **33** | 8 | 1 |
| `ripe` | 0 | 11 | **31** | 0 |
| `overripe` | 0 | 16 | 5 | **19** |

| Temel model | `unripe` | `semi_ripe` | `ripe` | `overripe` |
|---|---|---|---|---|
| `unripe` | **43** | 0 | 0 | 0 |
| `semi_ripe` | 0 | **33** | 8 | 1 |
| `ripe` | 0 | 6 | **36** | 0 |
| `overripe` | 0 | 20 | 6 | **14** |

Hataların neredeyse hepsi `overripe` sınıfındadır: 40 test görüntüsünün ana modelde 16'sı,
temel modelde 20'si `semi_ripe` olarak tahmin edilmiştir. `overripe`'ın duyarlılığı (recall)
ana modelde 0,48, temel modelde 0,35'tir; oysa eğitim CV'sinde bu sınıf neredeyse hatasızdı
(temel modelde 163'te 162). `unripe` iki modelde de hatasızdır. Kalan hatalar komşu sınıflar
arasındadır (`semi_ripe` ↔ `ripe`).

**McNemar testleri** (tüm test, iki yönlü kesin binom, Holm düzeltmesi):

| Karşılaştırma | F1 | Yalnız birincinin doğru olduğu | Yalnız ikincinin doğru olduğu | p | p (Holm) |
|---|---|---|---|---|---|
| Lab (E3) – RGB (E1) | 0,684 – 0,709 | 3 | 8 | 0,227 | 0,680 |
| Lab (E3) – HSV (E2) | 0,684 – 0,721 | 3 | 9 | 0,146 | 0,584 |
| HSV (E2) – RGB (E1) | 0,721 – 0,709 | 8 | 7 | 1,000 | 1,000 |
| ana model – temel model | 0,750 – 0,736 | 6 | 6 | 1,000 | 1,000 |

Hiçbir fark anlamlı değildir. Testte renk uzaylarının sırası eğitim CV'sinden farklıdır (HSV >
RGB > Lab), ama farklar birkaç görüntüdür. Eğitim CV'sindeki Lab üstünlüğü testte
doğrulanmamıştır. Ana model ile üç eşikli temel model testte de aynı düzeydedir.

**Test görüntülerinde aydınlatma.** Modeller orijinal eğitim görüntüleriyle eğitilmiş, test
görüntülerinin parlaklığı k ile değiştirilmiştir (maske değişmiş görüntüden).

| Model | k = 0,6 | 0,8 | 1,0 | 1,2 | 1,4 |
|---|---|---|---|---|---|
| RGB (E1) RF | 0,124 | 0,423 | 0,709 | 0,592 | 0,457 |
| HSV (E2) LogReg | 0,384 | 0,712 | 0,721 | 0,678 | 0,574 |
| Lab (E3) kNN | 0,497 | 0,792 | 0,684 | 0,613 | 0,559 |
| Lab + sabit RF | 0,592 | 0,799 | 0,728 | 0,693 | 0,657 |
| ana model (hepsi, RF) | 0,532 | 0,750 | 0,750 | 0,708 | 0,609 |
| temel model | 0,582 | 0,789 | 0,736 | 0,694 | 0,612 |
| Lab + sabit RF, normalize | **0,751** | 0,730 | 0,741 | **0,737** | **0,666** |
| temel model, normalize | 0,718 | 0,723 | 0,723 | 0,723 | 0,650 |

*F1-macro, tüm test. `results/test/test_robustness.csv`, `results/test/test_robustness.png`.*

Koyulaşmadaki sıra eğitim CV'sindeki gibidir: RGB en kırılgan, Lab en dayanıklıdır. Zemine göre
parlaklık normalizasyonu testte de eğrileri düzleştirir (k = 0,6–1,2 arasında 0,73–0,75). Bazı
modellerde k = 0,8, k = 1'den daha iyi sonuç verir. Olası nedeni (ölçülmemiştir), karartmanın
bölüm 5'te anlatılan lekeli `overripe` muzlarında daha çok pikseli leke eşiğinin (V < 120) altına
itmesi ve leke oranını artırmasıdır.

![Ana modelin test karışıklık matrisi](figures/confusion_main.png)
![Temel modelin test karışıklık matrisi](figures/confusion_baseline.png)

*Şekil 15. Test seti karışıklık matrisleri: ana model (bütün öznitelikler, RF) ve temel model.*

![Test setinde aydınlatma](figures/test_robustness.png)

*Şekil 16. Test görüntülerinin parlaklığı değiştirildiğinde F1-macro (kesikli: zemine göre
parlaklık normalizasyonlu tablolar).*

### 4.6 Tartışma

**Renk uzayı hipotezi.** Çalışmanın hipotezi, HSV ve Lab'dan çıkarılan özniteliklerin RGB'den
daha iyi sınıflandırdığıydı. Sonuç iki parçaya ayrılır.

- *Aydınlatma dayanıklılığı:* hipotez hem eğitim CV'sinde hem testte desteklenir. Görüntü
  karartıldığında sıra her iki yerde de RGB < HSV < Lab'dır (parlaklaşmada, k = 1,4'te, testte
  HSV ile Lab yer değiştirir: 0,574 / 0,559). Bu sıra renk uzayı teorisiyle tutarlıdır. Işık şiddeti ölçeklendiğinde RGB'nin üç kanalı birlikte kayar. HSV'de H ve S
  değişmez; Lab'da a\* ve b\* kısmen değişir (bkz. 3.2). Parlaklık kanalı deneyi (4.4) bunu
  doğrudan gösterir: çöküşün ana kaynağı V ve L kanallarıdır. V çıkarılınca HSV neredeyse
  ışıktan bağımsız olur. L çıkarılınca Lab'da düşüş kalır, çünkü a\* ve b\* de parlaklıkla
  ölçeklenir.
- *Normal ışıkta başarı:* hipotez yalnız eğitim CV'sinde desteklenir (Lab 0,933 > HSV 0,900 > RGB
  0,776). Testte sıra değişir (HSV 0,721 > RGB 0,709 > Lab 0,684) ve hiçbir fark anlamlı değildir.
  Testteki asıl hata kaynağı görülmemiş bir `overripe` çekim bölümüdür (bölüm 5). Bu bölümün
  muzlarını hiçbir renk temsili doğru sınıflandıramamıştır. Bu yüzden testte renk uzayının
  etkisi, bu bölümün etkisinin altında kalmıştır. Eğitim CV'sindeki Lab üstünlüğünün yeni bir
  olgunluk görünümüne genelleşip genelleşmediği bu veriyle söylenemez.

Kontrollü ışıkta çekilmiş bir veri setinde RGB'nin de iyi sonuç verebileceği beklenmişti. Normal
ışıkta RGB eğitim CV'sinde açıkça geride kalmıştır, testte ise diğer uzaylarla aynı düzeydedir.
RGB'nin en büyük eksiği ton bilgisidir. HSV eşikleriyle tanımlanan leke ve renk oranı
öznitelikleri eklenince bu eksik büyük ölçüde kapanır (4.4).

**Basit fiziksel öznitelikler ve yüksek boyutlu modeller.** Üç öznitelik ve üç eşik kullanan
temel model; leke oranı, yeşil piksel oranı ve ortalama ton ile 199 öznitelikli modellerle hem
eğitim CV'sinde hem testte aynı düzeydedir. Eğitim CV'sinde aydınlatmaya en dayanıklı yöntem de
odur. Yüksek boyutlu modellerden SVM ve Logistic Regression, eğitim CV'sinde ızgaradaki en güçlü
düzenlileştirmeyi seçmiş ve yine de geride kalmıştır (0,826 ve 0,853). Testte bütün modeller
birbirine yaklaşmıştır (0,725–0,750). Olası yorum: bu veri setinde olgunluk bilgisinin büyük
kısmı birkaç fiziksel ölçüde toplanmıştır ve ek öznitelikler daha çok çekim ortamına özgü
ipuçları taşır. Bu yorum ayrıca sınanmamıştır.

**Doğrulama tasarımının sınırı.** Çekim gruplarına göre yapılan ayrım, yalnızca piksel düzeyindeki
kopyalara göre yapılan ayrımın şişirdiği skorları (0,96–0,97) düzeltmiştir (bölüm 2). Ama eğitim
CV'si testi yine yaklaşık 0,19 fazla tahmin etmiştir. Gruplu doğrulama, aynı muzun ve aynı çekim
ortamının sızıntısını önler; eğitimde hiç temsil edilmeyen bir alt türü ise ortaya çıkaramaz.
Eğitimde `overripe` sınıfı yalnızca üç çekim bölümünden oluşur ve üçü de kararmış muzlardan
oluşur. Doğrulama, ancak eğitimdeki grupların çeşitliliği kadar güvenilirdir. Test görüntülerinin
%18'inin eğitimde aynı muzdan bir karesi olmasına rağmen skor düşük çıkmıştır. Bu, kalan
sızıntının etkisinin görülmemiş çekim bölümünün etkisinden küçük olduğunu düşündürür.

**Parlaklık normalizasyonu.** Zemine göre parlaklık normalizasyonu, yapay ışık değişimine karşı
eğitim CV'sinde de testte de eğriyi düzleştirmiştir. Bedeli, normal ışıkta küçük ama tutarlı bir
kayıptır. Testte normal ışıkta Lab + sabit RF'yi biraz iyileştirmiş (0,728 → 0,741), temel modeli
biraz kötüleştirmiştir (0,736 → 0,723). Asıl test hatasını, yani görülmemiş `overripe` bölümünü
düzeltmemiştir; bu hata ışıktan değil, muzların görünüşünden kaynaklanır.

## 5. Hata Analizi

Bu bölümdeki incelemeler test sonucu görüldükten sonra yapılmıştır. Yalnızca hataları açıklamak
içindir; hiçbir şey değiştirilmemiş, buradaki sayılar sonuç olarak sunulmamıştır.

**Asıl neden: görülmemiş bir `overripe` çekim bölümü.** Testteki 40 `overripe` görüntünün 29'u
(%72) tek bir çekim bölümünden gelir (`Overripe_126`–`154`). Bu bölümdeki muzların kabuğu hâlâ
sarıdır ve üzerinde büyük siyah lekeler vardır. Eğitimdeki üç `overripe` bölümünün muzları ise
çoğunlukla tamamen kararmıştır. Öznitelikler bu farkı açıkça gösterir:

| | Leke oranı | Ortalama ton (H) |
|---|---|---|
| Eğitim `overripe` (3 bölüm, bölüm medyanları) | 0,76–0,93 | 18,8 (sınıf medyanı) |
| Test, `Overripe_126`–`154` | 0,14–0,76 (29'un 24'ü < 0,436) | 17–30 (29'un 25'i > 23,8) |

Bu muzlar eğitimdekilerden belirgin biçimde daha sarı ve daha az kararmıştır. 29 görüntünün
24'ünde leke oranı temel modelin `overripe` eşiğinin (0,436) altında, 25'inde ortalama ton
`semi_ripe` eşiğinin (23,8) üstündedir. Bu yüzden temel model onları `semi_ripe` sayar; ML modelleri de
benzer biçimde yanılır. Bu bölümde `overripe` duyarlılığı ana modelde 0,35, temel modelde
0,17'dir; diğer test `overripe` görüntülerinde ise iki modelde de 0,82'dir. Bu bölüm
çıkarıldığında F1-macro ana modelde 0,843, temel modelde 0,873 olur.

Model "lekeli ama hâlâ sarı" aşırı olgun muzu eğitimde hiç görmemiştir. Sorun bir sınıf içi
çeşitlilik sorunudur: veri setinde aynı etiket, farklı çekim bölümlerinde olgunlaşmanın farklı
aşamalarını kapsar.

![Ana modelin yanlış sınıfladığı test görüntüleri](figures/misclassified_main.png)

*Şekil 17. Ana modelin yanlış sınıfladığı 41 test görüntüsü (başlıkta gerçek → tahmin).
`Overripe_126`–`154` muzları sarı kabuk üzerinde büyük siyah lekeler taşır; eğitimdeki
`overripe` muzları ise çoğunlukla tamamen kararmıştır (Şekil 3).*

**Neden eğitim CV'si bunu göremedi?** Eğitimde `overripe` sınıfı yalnızca üç çekim bölümünden
oluşur ve üçü de kararmış muzlardan oluşur. Çekim gruplarına göre yapılan çapraz doğrulama bir
bölümü dışarıda bıraksa da, dışarıda kalan bölüm diğer ikisine benzer. Bu yüzden CV "lekeli ama
sarı" `overripe` muzla hiç karşılaşmamış ve başarıyı yaklaşık 0,19 fazla tahmin etmiştir. Gruplu
doğrulama aynı muzun ve aynı çekim ortamının sızıntısını önler. Ama eğitimde temsil edilmeyen bir
alt türü ortaya çıkaramaz.

**Sorun aydınlatma değildir.** Üç gözlem bunu destekler. (1) Görüntülerde bu muzlar gözle
açıkça sarı ve siyah lekelidir (`results/test/misclassified_main.png`). (2) Zemine göre parlaklık
normalizasyonu test skorunu düzeltmez: Lab + sabit RF 0,728'den 0,741'e, temel model 0,736'dan
0,723'e değişir. (3) Mavi zeminli kareler çıkarılınca skor değişmez. k = 0,8'deki küçük artış
(bkz. 4.5) ışık değişiminin sorunu çözdüğü anlamına gelmez; olası nedeni leke eşiğinin bu
muzlarda sınırda olmasıdır.

**Diğer hatalar.** Kalan hataların çoğu komşu sınıflar arasındadır:

- `Ripe_1`–`13` (bir gün seti) ve `Ripe_157`–`158`: açık sarı, yeşil saplı muzlar. Ana model
  bunların 11'ini `semi_ripe` sayar, temel model 6'sını.
- `Semi_ripe_146`–`147` ve `Semi_ripe_182`–`188`: küçük, düz sarı muzlar. İki model de bu
  sınıftan 8'er görüntüyü `ripe` sayar (görüntülerin çoğu aynı). `Semi_ripe_148` ise lekeleri yüzünden iki modelde de `overripe`'tır.

Bu sınıfların sınırı etiketlemede de özneldir (bkz. 2). Gölgeli kenar şeridinin leke sayılması
(bkz. 3.4) testte `unripe` hatasına yol açmamıştır: `unripe` sınıfı iki modelde de hatasızdır.

**Kalan sızıntının olası etkisi.** Test görüntülerinin %18'inin eğitimde aynı muzdan bir karesi
vardır (bkz. 2). Bu, test skorunu iyimser yapabilecek bir etkidir. Buna rağmen skor düşüktür; bu
da asıl belirleyicinin görülmemiş çekim bölümü olduğunu düşündürür.

## 6. Sonuç ve Gelecek Çalışmalar

Bu çalışmada muz fotoğraflarını dört olgunluk sınıfına ayıran, görüntü işleme aşamasında
yalnızca klasik yöntemler kullanan bir sistem geliştirilmiştir. Muz HSV'de eşikleme ve
morfolojiyle arka plandan ayrılır. Maske içinden renk, leke, doku ve şekil öznitelikleri
çıkarılır. Sınıflandırma kural tabanlı bir temel modelle ve dört ML modeliyle yapılır.

Başlıca sonuçlar:

1. **Sızıntı.** Veri setinde aynı muzun ve aynı çekim ortamının kareleri eğitim ve teste
   dağılıyordu. Bu, ML modellerinin skorunu 0,96–0,97'ye şişiriyordu. Çekim gruplarına göre ayrım
   bu sızıntıyı büyük ölçüde kapatmıştır.
2. **Test başarısı.** Ana model (bütün öznitelikler, Random Forest) testte F1-macro 0,750, üç
   eşikli temel model 0,736 almıştır; fark anlamlı değildir. Eğitim CV'si yaklaşık 0,94'tü.
3. **Düşüşün nedeni.** Hataların çoğu `overripe` sınıfındadır. Testteki `overripe` görüntülerinin
   %72'si, eğitimde temsil edilmeyen bir çekim bölümünden gelir: sarı kabuk üzerinde büyük siyah
   lekeler. Eğitimdeki `overripe` muzları ise çoğunlukla tamamen kararmıştır. Sorun aydınlatma
   değil, sınıf içi çeşitliliktir.
4. **Renk uzayı.** Görüntü karartıldığında dayanıklılık sırası hem eğitimde hem testte RGB < HSV
   < Lab'dır; bu, renk ile parlaklığın ayrılmasının beklenen etkisidir. Normal ışıkta Lab eğitim
   CV'sinde en iyisidir, ama bu üstünlük testte doğrulanmamıştır.
5. **Parlaklık kanalı.** Işık değişimindeki çöküşün ana kaynağı V ve L kanallarıdır. Parlaklığı
   zemine göre normalize etmek, yapay ve tekdüze ışık değişiminde çöküşü ortadan kaldırır, ama
   normal ışıkta küçük bir kayba yol açar.

**Gelecek çalışmalar.**

- **Veri çeşitliliği:** Her sınıf için daha çok ve daha çeşitli çekim bölümü gerekir. Özellikle
  `overripe` sınıfında lekeli ama sarı muzlar ile tamamen kararmış muzların ikisi de eğitimde
  bulunmalıdır. Muz kimliği verilen bir veri seti, sızıntısız ayrımı da kolaylaştırır.
- **Doğrulama:** Her çekim bölümünü sırayla dışarıda bırakan doğrulama ve sınıf başına bölüm
  sayısının raporlanması, eğitim CV'sinin iyimserliğini daha erken gösterebilir.
- **Öznitelikler:** Leke oranı tek bir eşikle değil, lekenin rengine ve kabuğun geri kalanına göre
  göreli tanımlanabilir. Gölgeli kenarın leke sayılması (3.4) ve GLCM'nin iki mesafesinin fazlalığı
  çözülmeden bırakılmıştır.
- **Sınıfların sırası:** Olgunluk sınıfları sıralıdır. Sıralı sınıflandırma ya da olgunluğun
  sürekli bir ölçek olarak tahmini, komşu sınıflar arasındaki öznel sınırların etkisini
  azaltabilir.
- **Aydınlatma:** Zemine göre parlaklık normalizasyonu yalnızca yapay ve tekdüze ışık
  değişimiyle sınanmıştır. Gölge gibi bölgesel değişimlerde ve farklı ışık kaynaklarında, gerçek
  çekimlerle sınanmalıdır.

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

[7] F. Mendoza ve J. M. Aguilera, "Application of image analysis for classification of ripening
bananas," Journal of Food Science, vol. 69, no. 9, pp. E471–E477, 2004.

[8] F. Mendoza, P. Dejmek ve J. M. Aguilera, "Calibrated color measurements of agricultural foods
using image analysis," Postharvest Biology and Technology, vol. 41, no. 3, pp. 285–295, 2006.

[9] A. R. Smith, "Color gamut transform pairs," Computer Graphics (Proc. SIGGRAPH '78), vol. 12,
no. 3, pp. 12–19, 1978.

[10] CIE, Colorimetry, 3rd ed., CIE 15:2004. Vienna: Commission Internationale de l'Éclairage,
2004.

[11] IEC 61966-2-1:1999, Multimedia systems and equipment — Colour measurement and management —
Part 2-1: Colour management — Default RGB colour space — sRGB.

[12] T. G. Dietterich, "Approximate statistical tests for comparing supervised classification
learning algorithms," Neural Computation, vol. 10, no. 7, pp. 1895–1923, 1998.

[13] S. Holm, "A simple sequentially rejective multiple test procedure," Scandinavian Journal
of Statistics, vol. 6, no. 2, pp. 65–70, 1979.
