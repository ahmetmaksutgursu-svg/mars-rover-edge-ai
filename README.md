# Mars Rover - Edge Computing Astrobiyolojik Sensör Yükü

TUA Astro Hackathon Şanlıurfa / Provision Takımı

Mars yüzeyindeki sensörlerden (sıcaklık, metan, organik madde) ve rover
kameralarından gelen veriyi Dünya'ya göndermeden önce rover üzerinde işleyip
bilimsel değerine göre önceliklendiren bir masaüstü prototipi.

Karar veren yapay zekâyı kendimiz yazdık. Hazır bir model, bulut servisi veya
makine öğrenmesi kütüphanesi kullanılmıyor; sistemin tamamı çevrimdışı çalışıyor.

## Problem

Mars ile Dünya arasındaki tek yön iletişim gecikmesi 3-22 dakika. Bir olay
gerçekleştiğinde komutun gidip cevabın dönmesi 6-45 dakika sürebiliyor. Kısıtlı
bant genişliğiyle birlikte bu, ham sensör ve kamera verisini doğrudan Dünya'ya
göndermeyi verimsiz hale getiriyor. İlk kararın rover üzerinde alınması gerekiyor.

## Çözüm

Rover veriyi Mars'tayken değerlendirip yalnızca anlamlı olanı öne alıyor.

Sensör verisinde her ölçüm, en son başarıyla iletilen değerle karşılaştırılıyor.
Eşiğin altındaki fark için paket üretilmiyor; eşiği aşan ya da sensörün kendi
geçmişine göre olağandışı olan değerler beş seviyeli bir öncelikle (Kritik,
Yüksek, Normal, Düşük, Gereksiz) kuyruğa alınıyor.

Kamera verisinde kendi eğittiğimiz sinir ağı karedeki aday bölgeleri bilimsel
sınıflara ayırıyor. Yalnızca ilgi çekici bölge, etrafında bağlam bırakılarak
kırpılıyor ve WebP ile sıkıştırılıp iletiliyor. HD orijinal rover belleğinde
kalıyor, yalnızca Dünya isterse gönderiliyor.

## PROVISION karar motoru

Karar veren her satır `provision_ai/` paketinde, sıfırdan yazıldı:

| Kullanılmayan | Bunun yerine bizim yazdığımız |
|---|---|
| TensorFlow / PyTorch / scikit-learn | `sinir_agi.py`, ileri besleme, geri yayılım, Adam |
| NumPy | `matris.py`, saf Python lineer cebir |
| OpenCV | `goruntu.py`, Gauss, Sobel, Otsu, bağlantılı bileşenler |
| Bulut görüntü modeli (API) | `model.json`, 20 KB'lık kendi eğittiğimiz model |
| Hazır veri seti | `sentetik.py`, kendi ürettiğimiz eğitim verisi |

Tek bağımlılık Pillow ve yalnızca dosya okuma/yazma ile WebP sıkıştırma için
kullanılıyor.

### Sinir ağı

| | |
|---|---|
| Mimari | 16 - 24 - 16 - 6 (ReLU, softmax) |
| Kayıp / eğitim | Çapraz entropi, mini-batch geri yayılım, Adam, L2 |
| Boyut | ~1.000 ağırlık, 20 KB; çıkarım ileri beslemeden ibaret |
| Test doğruluğu | %96,25 (2400 sentetik örnek, %80/%20 ayrım) |

Ağ ham piksel görmüyor; `ozellik.py` içinde çıkarılan 16 yorumlanabilir bilimsel
özelliği görüyor: yatay bantlılık, kenar yoğunluğu, doku entropisi, parlak leke
oranı, dikey parlaklık eğimi, mavi-kırmızı farkı ve diğerleri. Bu bilinçli bir
tercih. 12.288 girişli bir ağ yerine 16 girişli bir ağ rover CPU'sunda çok daha
az enerji harcıyor, ayrıca her özellik jeolojik olarak yorumlanabildiği için
model kara kutu değil.

Sınıfların öncelik eşlemesi:

| Sınıf | Öncelik |
|---|---|
| `bos_zemin`, `gokyuzu` | Gereksiz |
| `genel_jeoloji` | Normal |
| `katmanli_kayac`, `olagandisi_morfoloji`, `hidratli_mineral` | Yüksek |

Görsel bulgu tek başına asla Kritik olmuyor. Kritik yalnızca araç sağlığı veya
organik sinyal için ayrılmış durumda.

### Güven skorunun dürüst olması

Bir sinir ağı hiç görmediği bir görüntüde de kendinden emin görünür. Bu
prototipte iki ayrı düzeltme uygulanıyor.

Sıcaklık ölçekleme: model %98,8 ortalama güven bildiriyordu ama gerçek doğruluğu
%96,2 idi. T = 2,15 ile ortalama güven %96,2'ye indirildi; ağırlıklar değişmiyor,
doğruluk aynı kalıyor.

Dağılım dışı sönümleme: örneğin eğitim dağılımına uzaklığı ölçülüyor (özellik
başına ortalama z-skor karesi). Eşiğin dışındaysa olasılıklar düzgün dağılıma
çekiliyor. Bu olmadan model gerçek Mars fotoğraflarının tamamına %100 güven
veriyordu ve %70'lik güven eşiği hiçbir şeyi elemiyordu.

### İki ayrı iddianın ayrılması

Çift kare analizinde sistem iki farklı şeyi ayrı ayrı raporluyor. "Bu bölge
değişti" iddiası iki karenin pikselleri arasındaki ölçülmüş farktan geliyor ve
sağlam bir kanıt. "Bu bölge şudur" iddiası ise sınıflandırıcının yorumu ve
belirsiz olabilir.

Sınıflandırıcı emin değilse ölçülmüş değişim çöpe atılmıyor; bölge YENİ OLUŞUM
olarak, değişim kanıtının gücüyle birlikte iletiliyor. Sınıflandırıcının
kararsızlığı fiziksel değişimin gerçekleşmediği anlamına gelmiyor.

## Özellikler

| Modül | Ne yapar |
|---|---|
| Astrobiyoloji sensör paneli | Dış/iç sıcaklık, metan, organik madde; her biri için beş seviyeli öncelik, bilimsel gerekçe ve delta kodlanmış paket boyutu |
| PROVISION görüntü analizi | Tek karede aday bölge tespiti ve sınıflandırma; iki kare arasında ışık kayması telafili değişim tespiti |
| Topografik iz kanalı | Zemine basılmış iz (ayak/tekerlek izi, çökme) çevresiyle aynı renk ve dokuda olduğu için renk ve kenar kanallarına yakalanmaz. Gölge geometrisiyle tespit ediliyor; sınıflandırıcı adlandıramazsa bulgu atılmıyor, TANIMSIZ ANOMALİ olarak iletiliyor |
| İstatistiksel anomali | Sabit eşiği aşmayan ama sensörün kendi geçmişine göre olağandışı değerler (medyan ve MAD tabanlı dayanıklı z-skoru) |
| Astrobiyolojik füzyon | Organik sinyalle aynı pencerede görülen görsel bulgu Kritik'e yükseltiliyor; araç sağlığı uyarısı varsa bilim iletimi geciktiriliyor |
| Bant genişliği simülasyonu | ROI kırpma, bağlam koruma, WebP/JPEG sıkıştırma, önizleme; HD orijinal yalnızca talep üzerine |
| Devre kesici | Sinir ağı üst üste hata verirse geometrik kipe düşülüyor; sistem çökmüyor, kilitlenmiyor |
| DSN İletişim Terminali | Tüm kararların (gönderildi, atlandı, neden) renk kodlu ve gerçek zamanlı loglanması |

## Mimari

```
provision_ai/            KARAR VEREN YAPAY ZEKA (bağımsız, saf Python)
├── matris.py            NumPy yerine kendi lineer cebirimiz
├── sinir_agi.py         MLP: ileri besleme, geri yayılım, Adam, kalibrasyon
├── ozellik.py           16 bilimsel özelliğin çıkarımı
├── goruntu.py           OpenCV yerine Gauss / Sobel / Otsu / bağlantılı bileşenler
├── cokuntu.py           Topografik iz kanalı, gölge geometrisiyle çöküntü tespiti
├── sensor_motoru.py     Delta, eşik ve istatistiksel anomali kuralları
├── gorsel_motor.py      ROI tespiti, sınıflandırma, iletim kararı
├── fuzyon.py            Astrobiyolojik veri füzyonu
├── sentetik.py          Eğitim verisi ve test sahnesi üreteci
├── cekirdek.py          Karar şeması ve öncelik seviyeleri
└── model.json           Eğitilmiş ağırlıklar (20 KB)

app/                     UYGULAMA
├── config.py            Tema, sensör eşikleri, model ayarları
├── domain.py            Mars referans aralıkları
├── sensor_logic.py      Sensör kararlarını PROVISION motoruna bağlar
├── local_vision.py      Görüntü kararlarını PROVISION motoruna bağlar
├── detection.py         Detection tipi ve güven eşiği filtresi
├── resilience.py        Devre kesici
├── image_pipeline.py    Kırpma, dolgu, küçültme, sıkıştırma
├── telemetry_db.py      SQLite telemetri ve CSV dışa aktarım
├── gui.py               Tkinter arayüzü, thread'li analiz
└── main.py              Giriş noktası
```

Öne çıkan tasarım kararları:

- Karar motoru arayüzden bağımsız. `provision_ai` hiçbir Tkinter veya uygulama
  koduna bağlı değil, başka bir arayüze (web, CLI) olduğu gibi taşınabilir.
- Delta referansı bastırılan ölçümle kaymıyor; karşılaştırma her zaman en son
  başarıyla iletilen değere göre yapılıyor. Aksi hâlde 2 °C'lik adımlarla
  ilerleyen bir sürüklenme, hiçbir zaman eşiği aşmadan 20 °C'lik gerçek bir
  değişimi gizlerdi.
- Analiz artık bir ağ isteği değil yerel CPU işi (~0,3 sn), ama arayüzün her
  koşulda akıcı kalması için arka planda çalışıyor.
- Model yüklenemezse veya çıkarım hata verirse sistem geometrik tespit kipine
  düşüyor, çökmüyor.

## Proje yapısı

```
.
├── provision_ai/           Yapay zeka paketi
├── app/                    Uygulama kaynak kodu
├── tests/                  Testler
├── egitim_ornekleri/       Modelin neyle eğitildiğini gösteren örnek dokular
├── egit.py                 Modeli sıfırdan eğitir (~40 sn)
├── mars_rover.py           Giriş betiği
├── requirements.txt
└── README.md
```

## Kurulum ve çalıştırma

```bash
git clone git@github.com:farukhv/astrohackathonurfa.git
cd astrohackathonurfa
pip install -r requirements.txt

python mars_rover.py
```

Modeli sıfırdan yeniden üretmek zorunlu değil, `model.json` depoda hazır geliyor.
Yine de üretmek isterseniz:

```bash
python egit.py
```

`egit.py` yaklaşık 40 saniye sürüyor ve eğitim/test doğruluğunu, sınıf başına
kesinlik, duyarlılık ve F1 değerlerini, karışıklık matrisini ve iki kalibrasyon
adımını raporluyor.

## Testler

```bash
pip install pytest
python -m pytest tests -q
```

68 test iki katmanı ayrı ayrı doğruluyor:

| Dosya | Ne doğrular |
|---|---|
| `test_provision_engine.py` | Yapay zekanın kendisi: geri yayılımın sayısal türevle karşılaştırılması, öğrenme yeteneği, kalibrasyon, özelliklerin ayırt ediciliği, sensör kuralları, füzyon |
| `test_cokuntu.py` | Topografik iz kanalı, gölge geometrisi ve çöküntü tespiti |
| `test_sensor_logic.py` | Beş öncelik seviyesi, delta referansı sürüklenmesi, "yaşam bulundu" iddiası içermeme |
| `test_local_vision.py` | Model yükleme, sınıflandırma, dağılım dışı sönümleme, değişim tespiti |
| `test_circuit_breaker.py` | CLOSED, OPEN ve HALF_OPEN durum geçişleri |
| `test_image_pipeline.py` | Kırpma, bağlam payı, WebP/JPEG sıkıştırma |
| `test_telemetry_db.py` | SQLite kayıt ve CSV dışa aktarım |

Ölçülen hız: tek kare analizi 0,3-0,4 saniye (1600x872, masaüstü CPU).

## Sınırlar

Çalışan ile hedeflenen ayrılmalı:

- Model sentetik Mars benzeri dokularla eğitildi; elimizde etiketlenmiş gerçek
  bir Mars veri seti yok. %96,25 gerçek görev performansı değil. Uçuş öncesi
  gerçek MSL / Mars 2020 görüntüleriyle yeniden eğitilmeli.
- En zayıf halka `olagandisi_morfoloji`. Duyarlılığı %86,7, yani olağandışı
  yapıların yaklaşık %13'ü kaçırılıyor. Uç bilişimde asıl maliyetli hata bu:
  değerli bir hedefi hiç göndermemek. Yanlış negatif analizi yapılmadan
  sıkıştırma oranı daha da artırılmamalı.
- Eşikler (3 °C, 5 ppb, %0, -10...+10 °C) görev sahasına, sensör belirsizliğine
  ve yanlış negatif maliyetine göre yeniden kalibre edilmeli.
- Donanım-içinde-döngü testi yapılmadı; gerçek rover CPU'sunda enerji ve bellek
  profili çıkarılmalı.
- Öncelik kuyruğu mevcut, ancak röle zamanlayıcısı ve Dünya'nın HD orijinali geri
  çağırması yol haritasının sonraki adımı.

Sistem hiçbir yerde yaşam tespiti iddia etmiyor. Organik sinyal için ürettiği
gerekçe birebir şu: "Bu kesin bir yaşam kanıtı değildir; Dünya'da doğrulama
gerektiren astrobiyolojik aday sinyaldir."

## Güvenlik

- Uygulama hiçbir ağ çağrısı yapmıyor ve hiçbir API anahtarı içermiyor. Karar
  katmanı tamamen rover üzerinde çalışıyor.
- Depo geçmişinde eski Gemini API anahtarları bulunuyor. Bulut bağımlılığı
  kaldırıldığı için anahtarlar çalışan koddan silindi, ancak git geçmişinden
  silinmiş olmadıkları için Google AI Studio üzerinden iptal edilmeleri gerekiyor.
  Koddan kaldırmak tek başına yeterli değil.
- Bu depo private; public yapmayın veya fork'lamayın.

## Takım

Provision Takımı

- Yunus Emre Aluç, takım lideri
- Murat Korkmaz
- Muhammed Faruk Menek
- Ahmet Maksut Gürsu
- Kerem Akdoğan
- Mehmet Fatih Bozkurt
