# LUPUS – Görüntü İşleme: ArUco, Mors ve Batarya Okuma

ARC'27 Otonom Görevi (Ay sahası, 30 dk) için üç bağımsız modül.

| Dosya | Görev | Puan |
|---|---|---|
| `aruco_reader.py` | Hava kilidine dönüş (Adım 6), lav tüpü A/B/C seçimi (Adım 9), mikro roverin tüpe girişi (Adım 10) | 15 + 15 + 15 |
| `morse_reader.py` | Zirveden ışık işaretçisini okuma (Adım 5) + bonus kerteriz | 20 + 10 |
| `battery_reader.py` | Mikro roverin lav tüpündeki batarya ekranından yüzdeyi okuması (Adım 11) | 20 |
| `test_vision.py` | Kamerasız sentetik testler (`python test_vision.py`) | – |
| `markers/` | ARC'26 işaretlerinin PNG'leri (M1 = 297, M2 = 269). Basmak için `saha_kiti.py` PDF'lerini kullanın | – |
| `saha_kiti.py`, `kalibrasyon.py` | Basılabilir işaret PDF'leri ve kamera kalibrasyonu (bkz. [saha kiti](../docs/saha_kiti/README.md)) | – |
| `simulasyon/` | Rover kamerası simülasyonu ve ArUco saha testi | – |

Kurulum: `pip install -r requirements.txt` (OpenCV ≥ 4.7, `opencv-contrib` gerekmez).

---

## 1. Şartnameden çıkanlar

### ArUco
- **ARC'26 §8.14**: Tüm işaretler **20×20 cm**. M1 hava kilidinin sağ ve sol tarafında, M2 lav tüpü giriş/çıkışının sağ ve sol tarafında.
- ARC'26 kılavuzundaki görselleri OpenCV ile çözdüm: **sözlük `DICT_ARUCO_ORIGINAL` (5×5)**, **M1 = ID 297**, **M2 = ID 269**. Kod bu değerlerle başlıyor.
- **ARC'27**: işaretler henüz paylaşılmadı. Lav tüpü sahasında **A, B, C** girişleri ArUco ile etiketli olacak (yeni ID'ler gelecek).
  → Yayınlanınca: görseli kaydedin, `python aruco_reader.py --image yeni.png --auto-dict` çalıştırın, çıkan sözlük ve ID'leri `--dict` ve `--labels "101:LAVA_A,102:LAVA_B,103:LAVA_C"` ile verin.
- İşaretler girişin **iki yanında** olduğundan kod, iki işaret görünce **geçidin ortasını** (mesafe + açı) hesaplıyor. Navigasyon doğrudan bu noktayı hedef alabilir.

### Mors
- Zirve alanından görülen, **yeri açıklanmayan** bir ışık işaretçisi **Uluslararası Mors Kodu** yayınlıyor. Mesaj **rover kameralarıyla** okunup **RSCP** ile gönderiliyor.
- **İlk karakter = mikro roverin bırakılacağı lav tüpü (A/B/C)**. Bu yüzden ilk harf en kritik çıktı.
- **Bonus**: işaretçinin zirveden kerterizi (bearing).
- Şartnamede **hız, ışık rengi, mesajın tekrar edip etmediği ve görev saati (gündüz/gece) belirtilmemiş**. Kod bunların hepsine uyum sağlayacak şekilde yazıldı (aşağıya bakın).

### Mors zamanlaması (ITU)
| Öğe | Süre | Işık |
|---|---|---|
| Nokta (·) | 1 birim | açık |
| Çizgi (–) | 3 birim | açık |
| Harf içi boşluk | 1 birim | kapalı |
| Harfler arası | 3 birim | kapalı |
| Kelimeler arası | 7 birim | kapalı |

Örnek: `A` = `·–`, `B` = `–···`, `C` = `–·–·`.

---

## 2. Nasıl çalışıyor?

### `aruco_reader.py`
1. Gri görüntü (karanlık tüp için isteğe bağlı CLAHE kontrast artırma)
2. OpenCV `ArucoDetector`, uzaktaki küçük işaretler için ayarlanmış parametrelerle
3. `solvePnP (IPPE_SQUARE)` ile 3B konum: **mesafe, yanal sapma, açı, işaretin dönüklüğü**
4. ID'den etikete eşleme (AIRLOCK, LAVA_TUBE, LAVA_A…)
5. Aynı etiketten iki işaret görüldüğünde **geçit merkezi**
6. Çıktı: her kare için JSON (ROS/RSCP tarafına kolay aktarılır)

```powershell
python aruco_reader.py --camera 0
python aruco_reader.py --camera 0 --calib calib.npz --clahe --only-known
python aruco_reader.py --generate 297 --out m1.png
```

### `morse_reader.py`
1. **İşaretçiyi bulma**: İlk ~4 saniyede her pikselin zamansal değişimine bakılır. Yanıp sönen nokta öne çıkar; güneş, sabit lambalar ve parlak kayalar elenir. İşaretçinin yeri bilinmediği için bu adım şart.
2. **Takip**: Bölgedeki en parlak %10 pikselin ortalaması alınır. Bu, uzaktaki küçük bir işaretçide düz ortalamadan çok daha hassas.
3. **Eşikleme**: Parlaklık değerleri iki kümeye (açık/kapalı) ayrılır, üstüne histerezis uygulanır.
4. **Hız tahmini**: Birim süresi otomatik bulunur (1-3-7 oranları + en küçük kareler). 60 ms ile 500 ms arası test edildi.
5. **Gürültü**: Tek karelik hatalar birleştirilerek temizlenir.
6. **Tekrar oylaması**: Mesaj döngüyle tekrarlanıyorsa tam tekrarlar karşılaştırılır ve çoğunluk oyu alınır. Kayıt mesajın ortasında başlasa bile sorun olmaz.
7. **Kerteriz**: `rover yönü (IMU/pusula) + atan((x − cx) / fx)` formülüyle hesaplanır.

```powershell
python morse_reader.py --camera 0 --gui
python morse_reader.py --camera 0 --exposure -6 --heading 87.5 --hfov 70
python morse_reader.py --make-test-video "A LUPUS" --out test.mp4
python morse_reader.py --video test.mp4
python morse_reader.py --symbols ".- / .-.. ..- .--. ..- ..."
```

---

## 3. Atölyede kamerayla test planı

1. **Kamera kalibrasyonu**: Satranç tahtasıyla `camera_matrix` ve `dist_coeffs` çıkarılıp `calib.npz` olarak kaydedilmeli. Kalibrasyon olmadan mesafe hatası %5–15 olur. Kameranın yatay görüş açısını (HFOV) da not edin.
2. **ArUco**: `markers/` içindeki PNG'leri **siyah kare tam 20 cm** olacak şekilde basın. 1, 3, 5, 8 ve 10 metrede ölçülen mesafeyi metreyle karşılaştırın. Açılı bakış, güneş altı ve karanlık (`--clahe`) koşullarını da deneyin.
3. **Mors**: Bir LED + Arduino ile işaretçi yapın (örnek: birim 100–300 ms, mesaj tekrarlı). Gerçek zirve mesafesine benzer şekilde **20–40 m** uzaktan, gündüz ve güneşe karşı deneyin.
   - **Otomatik pozlamayı kapatın** (`--exposure`). Açık kalırsa kamera yanıp sönmeyi bastırır.
   - FPS, birim başına en az 3 kare verecek kadar yüksek olmalı (100 ms birim → ≥30 FPS). Kod yetersizse uyarı veriyor.
   - Uzak işaretçi için zoom/dar açılı lens düşünülebilir. Okuma sırasında rover sabit durmalı.
4. Parlaklık kaydını `--dump kayit.csv` ile saklayın. Sonradan `--csv kayit.csv` ile tekrar çözülebilir (hata ayıklama için çok faydalı).

## 4. Açık sorular (S&C'ye / hakemlere sorulabilir)
- ARC'27 ArUco sözlüğü ve A/B/C ID'leri (henüz yayınlanmadı)
- Mors işaretçisinin hızı, rengi, mesajın tekrar edip etmediği, mesajların ayrımı
- Otonom görev gündüz mü yapılacak? (Işık kontrastını doğrudan etkiler.)
- RSCP'de Mors mesajı ve kerteriz için mesaj formatı (01.06.2027'de son sürüm)

> Not: Raporlarda **Yapay Zekâ Kullanım Beyanı** zorunlu. Bu kodlar Claude ile hazırlandı, beyanda belirtilmeli.

---

## 5. Saha test kiti (baskı + kalibrasyon)

| Dosya | Görev |
|---|---|
| `saha_kiti.py` | Basılabilir ArUco PDF'leri ve kalibrasyon tahtası üretir: `python saha_kiti.py --out saha_kiti --a3` |
| `kalibrasyon.py` | Satranç tahtasıyla kamera kalibrasyonu → `calib.npz`: `python kalibrasyon.py --camera 0` |

Üretilen PDF'ler: `isaretler_A3.pdf` (20 cm, en garanti), `isaretler_A4_20cm_kenarliksiz.pdf` (kenarlıksız baskı gerekir), `isaretler_A4_20cm_2sayfa.pdf` (kes-yapıştır), `isaretler_A4_18cm.pdf` (`--size 0.18`), `isaretler_A4_masa.pdf` (`--size 0.10`), `kalibrasyon_tahtasi_A4.pdf` (9×6 iç köşe, 25 mm).
A/B/C sayfaları **geçici ID** (101/102/103) kullanır; ARC'27 resmi ID'leri gelince `--extra "ID:LAVA_A,..."` ile yeniden üretin.
Gereksinim: `reportlab` (sadece PDF üretimi için).

---

## 6. Simülasyon ve revizyon (5 Aralık 2026)

`simulasyon/` klasörü: `rover_kamera.py` rover kamerasından temsili görev videosu üretir (ArUco ve Mors gerçek kodla çözülür), `saha_testi.py` ArUco'yu mesafe / açı / karanlık / bulanıklıkta ölçer. Simülasyon gerçeğe göre temizdir; sonuçlar üst sınırdır.

Simülasyon bulgularına göre `aruco_reader.py` güncellendi:

| Değişiklik | Neden | Simülasyon sonucu (önce → sonra) |
|---|---|---|
| Yedek denemeler: CLAHE, keskinleştirme, 2x büyütme (2'den az işaret bulunursa) | Karanlık, uzak, bulanık görüntü | Işık %5: 0 → 2 işaret · 17 m: 0 → 1 · 65° yandan: 1 → 2 |
| Bulunan işaretlerde hassas köşe (apriltag, sadece kırpıntıda) | Mesafe hatası | 3 m: %0,5 → %0,1 · 5 m: %0,9 → %0,3 · 10 m 30°: %4,4 → %3,2 |
| `sharpness` + `blurry` bayrağı (`--blur-threshold`, varsayılan 40) | Bulanıkta okuma kesiliyor | Navigasyon yavaşlamalı/durmalı. Eşiği kendi kameranızla ayarlayın |
| Geçit için `lateral_offset_m` (0 = tam karşısı) ve `normal_dist_m` | Yandan yaklaşımda hizalama | 5 m 30°: gerçek −2,50 m, ölçülen −2,47 m |
| `GateMemory` | 1,5 m'den yakında iki işaret kadraja sığmıyor | Son geçit tahmini 3 sn saklanır, kalan mesafe odometriyle |
| `--no-robust` | Hız gerekirse | İşaret görünen karede ~7 ms, işaret yoksa ~55 ms (yedek denemeler) |

Sınırlar: 15 m'den sonra güvenilir değil (mesafe hatası %7+), ≥2 piksel bulanıklıkta okunamıyor. Uzaktan GNSS/RSCP ile yaklaşın, son metrelerde ArUco'ya geçin.

---

## 7. Batarya yüzdesi okuma (`battery_reader.py`)

**Şartname (ARC'27 §7.1.3.1, Adım 11, 20 puan):** Her lav tüpünde şarj seviyesini **yüzde olarak** gösteren bir batarya ünitesi var. Mikro rover değeri kamerasıyla okuyup ana rovera gönderir, ana rover RSCP ile iletir. Değer iletilince görev biter; yanlış değer göndermemek kritik. **Ekranın tipi, rengi ve `%` işaretinin yeri şartnamede yok.**

**Nasıl çalışıyor:**
1. Gri görüntü, medyan filtre (gürültü) ve CLAHE (karanlık tüp). Hem "koyu zemin / açık yazı" hem "açık zemin / koyu yazı" denenir.
2. Eşikleme (yerel adaptif + Otsu) ve bağlantılı bileşenler.
3. Aynı karakterin parçaları birleştirilir: 7 segmentin ayrı segmentleri, `%` işaretinin 3 parçası. Ekran çerçevesi ve alttaki bar göstergesi rakamlarla birleşmez.
4. Benzer boyda, aynı hizada, yan yana karakterler satır olur.
5. Her karakter HOG + k-en-yakın-komşu ile sınıflandırılır. Sınıflandırıcı açılışta **sentetik veriyle** eğitilir (OpenCV Hershey yazı tipleri, bilgisayardaki TTF yazı tipleri, çizilmiş 7 segment rakamlar). Hazır OCR (Tesseract vb.) kullanılmadı: 7 segmenti kötü okuyor ve ayrı kurulum istiyor.
6. Satır `%?ddd%?` kalıbına uymalı, değer 0–100 olmalı. Seçilen satırın yanında aynı boyda okunamamış bir karakter varsa güven düşürülür (eksik okuma koruması).
7. `BatteryVoter`: aynı değeri en az 5 karede ve %70 çoğunlukla görmeden karar vermez.

```powershell
python battery_reader.py --camera 0 --gui
python battery_reader.py --image ekran.jpg
python battery_reader.py --camera 0 --roi 400 200 300 150      # ekran bölgesi biliniyorsa daha hızlı ve güvenli
python battery_reader.py --make-test-image 73 --style seg7 --out test.png
```

**Sentetik test sonuçları** (300 görüntü: 7 segment / LCD / ekran yazısı, `%` başta / sonda / yok, ±25° açı, %15'e kadar karanlık, bulanıklık):

| Ölçü | Sonuç |
|---|---|
| Tek karede doğru okuma | 291 / 300 (%97) |
| Güveni ≥ 0,35 olan okumalar | 227, bunlardan **1'i yanlış** (17 → "7%": ince "1" kaçtı) |
| Simülasyondaki ekran ("%73", mikro rover kamerası) | 15 / 15 kare doğru, oylama 73 |
| Ekran yokken | değer üretmiyor (oylama karar vermiyor) |
| Hız | eğitim ~2 sn (bir kez), okuma ~1 sn / kare tam görüntüde (960×540); `--roi` ile çok daha hızlı |

**Sınırlar ve yapılacaklar:**
- Gerçek batarya ünitesi görülmedi. Ekran tipi belli olunca (kılavuz v.2/v.3) o ekrandan fotoğraflarla test edilmeli.
- Kalan hata tipi: 7 segment "1" gibi ince rakamların kaçması. Mikro rover ekrana farklı açılardan birkaç kare çekip oylamalı.
- Mikro roverin işlemcisi zayıfsa `--roi` ile sadece ekran bölgesi verilmeli veya kare boyutu küçültülmeli.
- Yansıma (parlak ekran camı) ve ekran yenileme titremesi simülasyonda yok.
