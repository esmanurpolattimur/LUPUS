# LUPUS saha test kiti (görüntü işleme)

Gerçek kamerayla ArUco testi için basılacak işaretler ve kalibrasyon tahtası.

![Basılacak ArUco işaretleri](../media/aruco_isaretleri.png)

PDF'ler depoda tutulmaz (`.gitignore`), betikle üretilir:

```bash
cd vision
pip install -r requirements.txt
python saha_kiti.py --out saha_kiti --a3
```

## Basılacaklar
| Dosya | Kâğıt | Ne için |
|---|---|---|
| `isaretler_A3.pdf` | A3, 7 sayfa (**en garanti**) | Şartnamedeki gerçek boy (20 cm), her işaret tek parça, birleştirme yok. `--size` gerekmez |
| `isaretler_A4_18cm.pdf` | A4, 7 sayfa (sadece hızlı deneme) | Her işaret tek A4'te, siyah kare 18 cm. `aruco_reader.py --size 0.18` ile kullanın. M1 hava kilidi sol+sağ (ID 297), M2 lav tüpü sol+sağ (ID 269), A/B/C (geçici ID 101/102/103) |
| `isaretler_A4_20cm_kenarliksiz.pdf` | A4, 7 sayfa (kenarlıksız baskı gerekir) | 20 cm tek parça; iki yanda sadece 5 mm boşluk kalır, önce tek sayfa deneyip ölçün |
| `isaretler_A4_20cm_2sayfa.pdf` | A4, 14 sayfa (A3 yoksa) | Şartnamedeki gerçek boy (20 cm, ARC'26 §8.14). Her işaret iki sayfaya bölünmüş: 1. sayfayı kırmızı çizgiden kesip 2. sayfadaki kırmızı çizginin üstüne yapıştırın. `--size` vermeye gerek yok |
| `isaretler_A4_masa.pdf` | A4, 5 sayfa | Masa testi için 10 cm işaretler. `aruco_reader.py --size 0.10` ile kullanın |
| `kalibrasyon_tahtasi_A4.pdf` | A4 yatay | Kamera kalibrasyonu, 9×6 iç köşe, kare 25 mm |

**Baskı:** Yazıcıda "Gerçek boyut / %100" seçin. Her sayfadaki 10 cm cetveli ölçün. Mat kâğıt kullanın (parlak kâğıt güneşte yansır), sert bir yüzeye (dekota/mukavva) düz yapıştırın.

## Test sırası
1. **Kalibrasyon:** `python vision/kalibrasyon.py --camera 0 --width 1280 --height 720` → tahtayı farklı açı ve köşelerde gösterip SPACE ile 15–25 kare alın, `q` ile bitirin. RMS < 0,5 px hedef. Çıktı `calib.npz`.
2. **Mesafe testi:** `python aruco_reader.py --camera 0 --calib calib.npz` (20 cm işaretler; sadece 18 cm deneme sayfalarında `--size 0.18` ekleyin) → 1, 3, 5, 8, 10 m'de ölçülen mesafeyi metreyle karşılaştırın.
3. **Geçit testi:** İki M1 sayfasını ~1,5–2 m arayla yan yana koyun, geçit merkezinin doğru hesaplandığını kontrol edin.
4. **Zor koşullar:** açılı bakış (30°, 60°), güneşe karşı, gölge, karanlık (`--clahe`).

## Ölçüm tablosu
| Gerçek mesafe (m) | Ölçülen (m) | Hata (%) | Açı | Işık | Not |
|---|---|---|---|---|---|
| 1 | | | 0° | | |
| 3 | | | 0° | | |
| 5 | | | 0° | | |
| 8 | | | 0° | | |
| 10 | | | 0° | | |

## ARC'27 resmi ID'leri gelince
`python saha_kiti.py --out saha_kiti --extra "ID1:LAVA_A,ID2:LAVA_B,ID3:LAVA_C"`
(Sözlük değişirse önce `aruco_reader.py --image yeni.png --auto-dict` ile kontrol edin.)
