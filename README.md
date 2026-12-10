# LUPUS – ARC'27 Rover Yazılımı

LUPUS takımının **Anadolu Rover Challenge 2027 (ARC'27)** için geliştirdiği rover yazılımı.
Bu depoda şu an **görüntü işleme** (ArUco işaret okuma ve Mors kodu çözme), görev gereksinimleri, saha test kiti ve rover kamerası simülasyonu bulunuyor.

<p align="center">
  <img src="docs/media/onizleme.gif" alt="Rover kamerası simülasyonu: lav tüpü girişlerini ArUco ile tanıma" width="640"><br>
  <sub>Rover kamerasından temsili Otonom Görev simülasyonu. Yeşil kutular ve mesafeler depodaki gerçek <code>aruco_reader.py</code> çıktısıdır.
  <a href="docs/media/otonom_gorev_rover_kamerasi.mp4">Tam videoyu izle (1 dk 42 sn)</a></sub>
</p>

---

## İçindekiler
- [Durum](#durum)
- [Otonom Görev](#otonom-görev)
- [Depo yapısı](#depo-yapısı)
- [Hızlı başlangıç](#hızlı-başlangıç)
- [Modüller](#modüller)
- [Simülasyon ve test sonuçları](#simülasyon-ve-test-sonuçları)
- [Yol haritası](#yol-haritası)
- [Önemli tarihler](#önemli-tarihler)

---

## Durum

| Bileşen | Durum | Not |
|---|---|---|
| ArUco okuma (hava kilidi, lav tüpü A/B/C) | ✅ Hazır, simülasyonda test edildi | Gerçek kamera testi bekliyor |
| Mors kodu okuma + kerteriz | ✅ Hazır, simülasyonda test edildi | LED ile atölye testi bekliyor |
| Batarya yüzdesi okuma | ✅ Hazır, sentetik + simülasyonda test edildi | Ekran tipi şartnamede yok; gerçek ekranla test bekliyor |
| Kamera kalibrasyonu, basılabilir işaretler | ✅ Hazır | [Saha kiti](docs/saha_kiti/README.md) |
| Rover kamerası simülasyonu | ✅ Hazır | Sadece görüntü işleme için; fizik yok |
| Aktivite ışığı (1 Hz, heartbeat) | ⬜ Yok | Teknik kontrolde zorunlu |
| RSCP / RSC-CM haberleşmesi (RS-232) | ⬜ Yok | Teknik kontrolde zorunlu, son sürüm 01.06.2027 |
| Teleop + yer istasyonu | ⬜ Yok | Teknik kontrolde zorunlu |
| Görev durum makinesi | ⬜ Yok | Komut gelmeden hareket = −%5 |
| GNSS/IMU navigasyon, geofence | ⬜ Yok | |
| Manyetometre ile kaya arama | ⬜ Yok | 20 puan |
| Mikro rover alma / bırakma | ⬜ Yok | 10 + 15 puan |

Ayrıntılı gereksinimler: [docs/ARC27_yazilim_gereksinimleri.md](docs/ARC27_yazilim_gereksinimleri.md)

---

## Otonom Görev

Ay sahası, 30 dakika, 160 puan. Görev boyunca takım rover'a dokunamaz ve uzaktan kumanda edemez; tüm komutlar hakemden **RSCP** ile gelir.

<p align="center">
  <img src="docs/media/otonom_gorev_saha.png" alt="Otonom Görev saha çizimi" width="900"><br>
  <sub>Temsili kuşbakışı çizim. Adımlar ARC'27 Kılavuzu v.1 §7.1.3'ten; saha yerleşimi ve mesafeler şartnamede verilmediği için temsilidir.</sub>
</p>

Bu depodaki kodun kullanıldığı adımlar:

| Adım | Görev | Puan | Modül |
|---|---|---|---|
| 5 | Işık işaretçisini bul, Mors mesajını çöz (ilk harf = lav tüpü) | 20 | `vision/morse_reader.py` |
| Bonus | İşaretçinin kerterizi | 10 | `vision/morse_reader.py` |
| 6 | "return" sonrası ArUco ile hava kilidine dönüş | 15 | `vision/aruco_reader.py` |
| 9 | A/B/C girişini ArUco ile tanı, doğru girişte 2 m'de dur | 15 | `vision/aruco_reader.py` |
| 10 | Mikro rover girişteki ArUco'yu görüp tüpe girer | 15 | `vision/aruco_reader.py` |
| 11 | Mikro rover batarya ünitesindeki yüzdeyi okur | 20 | `vision/battery_reader.py` |

---

## Depo yapısı

```
LUPUS/
├── README.md                         ← bu dosya
├── docs/
│   ├── ARC27_yazilim_gereksinimleri.md   görev görev yazılım gereksinimleri (kılavuzdan)
│   ├── simulasyon_test_sonuclari.md      simülasyonda ölçülen doğruluk tabloları
│   ├── sensor_gorevi_simulasyonu.html    Sensör / İş Birliği görevi etkileşimli simülasyonu
│   ├── saha_kiti/README.md               işaret baskısı, kalibrasyon ve saha test planı
│   ├── sartname/gorseller/               şartnamenin ArUco ve Mors ile ilgili sayfaları
│   └── media/                            saha çizimi, simülasyon videosu, önizlemeler
└── vision/                           görüntü işleme
    ├── aruco_reader.py                   ArUco okuma, mesafe, geçit merkezi, hizalama
    ├── morse_reader.py                   Mors işaretçisini bulma, takip, çözme, kerteriz
    ├── battery_reader.py                 batarya ekranındaki yüzdeyi okuma (7 segment / LCD / ekran)
    ├── saha_kiti.py                      basılabilir işaret PDF'leri + kalibrasyon tahtası
    ├── kalibrasyon.py                    kamera kalibrasyonu → calib.npz
    ├── test_vision.py                    kamerasız testler
    ├── markers/                          ARC'26 işaret görselleri (ID 297, 269)
    ├── simulasyon/
    │   ├── rover_kamera.py               rover kamerasından görev videosu üretir
    │   └── saha_testi.py                 ArUco'yu mesafe/açı/karanlık/bulanıklıkta ölçer
    └── README.md                         modüllerin ayrıntılı açıklaması
```

---

## Hızlı başlangıç

Python 3.10+ gerekir.

```bash
git clone https://github.com/esmanurpolattimur/LUPUS
cd LUPUS/vision
pip install -r requirements.txt

python test_vision.py                                   # tüm testler "OK" demeli
python aruco_reader.py --camera 0                       # canlı ArUco okuma
python morse_reader.py --camera 0 --gui                 # canlı Mors okuma
python battery_reader.py --camera 0 --gui               # canlı batarya yüzdesi okuma
```

Gerçek kamerayla doğru mesafe için önce kalibrasyon yapın:

```bash
python saha_kiti.py --out saha_kiti --a3                # basılacak PDF'ler
python kalibrasyon.py --camera 0                        # satranç tahtasıyla → calib.npz
python aruco_reader.py --camera 0 --calib calib.npz
```

Ayrıntılar: [Saha test kiti](docs/saha_kiti/README.md)

---

## Modüller

### `aruco_reader.py` – ArUco işaret okuma
- Sözlük `DICT_ARUCO_ORIGINAL`, işaretler 20 × 20 cm (ARC'26 §8.14). Hava kilidi **ID 297**, lav tüpü **ID 269**. ARC'27 A/B/C ID'leri henüz yayınlanmadı (geçici 101/102/103).
- Her işaret için mesafe, yön açısı ve yanal konum; aynı etiketli iki işaretten **geçit merkezi** ve geçide göre **yanal sapma** (`lateral_offset_m`, 0 = tam karşısı).
- **Sağlam mod** (varsayılan): ilk denemede yeterli işaret bulunamazsa CLAHE, keskinleştirme ve 2x büyütme ile yeniden dener; köşeleri hassas yöntemle iyileştirir.
- **Bulanıklık uyarısı** (`blurry`): navigasyon yavaşlamalı veya durmalı.
- **GateMemory**: çok yakında işaretler kadrajdan çıkınca son geçit tahminini saklar.

### `morse_reader.py` – Mors kodu okuma
- Yeri bilinmeyen yanıp sönen ışığı zamansal değişimle **kendisi bulur**; güneş ve sabit ışıklar elenir.
- Birim süresini otomatik tahmin eder (50–500 ms), tekrar eden mesajlarda çoğunluk oyu alır.
- İlk harfi lav tüpü olarak verir; kerterizi rover yönü + görüntüdeki konumdan hesaplar.

### `battery_reader.py` – Batarya yüzdesi okuma
- Ekranın tipi şartnamede yok; **7 segment, LCD ve normal ekran** yazılarını, `%` başta / sonda / hiç yokken okur.
- Hazır OCR yok: 11 sınıflık (0–9, %) küçük bir sınıflandırıcı açılışta sentetik veriyle ~2 sn'de eğitilir. Sadece OpenCV + NumPy.
- Değer 0–100 aralığında ve `%?ddd%?` kalıbında olmalı. Bir rakam düşmüş görünüyorsa (ör. "%48" → "%4") güven düşürülür.
- **BatteryVoter**: birkaç karenin çoğunluk oyu. Değer RSCP ile bir kez gönderildiği için tek kareye güvenilmez.

Ayrıntılar: [vision/README.md](vision/README.md)

---

## Simülasyon ve test sonuçları

`vision/simulasyon/rover_kamera.py` sahayı basit bir 3B modelle çizer ve her kareyi **depodaki gerçek koda** verir. Ölçülen değerler bilinen gerçek değerlerle karşılaştırılır.

| Test | Sonuç |
|---|---|
| ArUco, 3–8 m | iki işaret de okunuyor, mesafe hatası %0,1–1,4 |
| ArUco, 10–15 m | okunuyor, hata %2–7 |
| ArUco, 18 m+ | okunamıyor → uzaktan GNSS ile yaklaşılmalı |
| ArUco, 55°'ye kadar yandan | iki işaret de okunuyor |
| ArUco, ışık %5 | okunuyor (otomatik kontrast) |
| Mors, 10–50 m, 50–300 ms birim | "B2" mesajı her durumda doğru çözüldü |
| Batarya, 300 sentetik ekran (3 stil, ±25°, karanlık, bulanık) | tek karede %97 doğru; güven ≥ 0,35 olan 227 okumadan 1'i yanlış |
| Batarya, simülasyondaki ekran ("%73") | 15 karenin 15'i doğru, oylama 73'te karar verdi |

Tam tablolar: [docs/simulasyon_test_sonuclari.md](docs/simulasyon_test_sonuclari.md)

> Simülasyon gerçeğe göre temizdir (lens bozulması, güneş yansıması, toz yok). Sonuçlar üst sınırdır; asıl doğrulama basılı işaretlerle gerçek kamera testidir.

```bash
cd vision/simulasyon
python saha_testi.py                     # ArUco doğruluk tablosu
python rover_kamera.py video.mp4         # görev videosu (pip install pillow imageio-ffmpeg)
```

---

## Yol haritası

1. **Teknik kontrol (yarışmaya girebilmek için zorunlu):** aktivite ışığı (1 Hz, kontrol döngüsünün heartbeat'ine bağlı), RSCP bağlantısı ve uzaktan durdurma, teleop (≥5 m ilerleme + 360° dönüş).
2. **Otonom görevin omurgası:** RSCP mesajlarına bağlı görev durum makinesi, GNSS + IMU + odometri ile waypoint navigasyonu, geofence.
3. **Görüntü işlemeyi navigasyona bağlamak:** ArUco geçit merkezi ve yanal sapma ile son yaklaşma, Mors sonucunu RSCP ile gönderme.
4. **Kodu olmayan yüksek puanlı görevler:** manyetometre ile kaya arama, mikro rover.
5. **Saha testleri:** gerçek kamerayla kalibrasyon ve 1–15 m ölçüm, LED + Arduino ile 20–40 m Mors denemesi.

---

## Önemli tarihler

| Tarih | Olay |
|---|---|
| 13.12.2026 | Kılavuz v.2 (ArUco ID'leri ve işaret boyutu kontrol edilmeli) |
| 24.01.2027 | Kılavuz v.3 |
| 31.03.2027 | Rapor + video son tarihi |
| 01.06.2027 | RSCP iletişim protokolünün son sürümü |
| Temmuz 2027 | Finaller |

---

> **Yapay Zekâ Kullanım Beyanı:** Bu depodaki kodun ve belgelerin bir kısmı Claude (Anthropic) yardımıyla hazırlanmıştır. ARC kuralları gereği raporlarda beyan edilmelidir.
