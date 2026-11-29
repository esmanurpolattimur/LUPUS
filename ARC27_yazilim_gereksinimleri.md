# ARC'27 Kılavuzu v.1 — Yazılım Gereksinimleri

Kaynak: `ARC_27_TR.pdf` (v.1, 15.11.2026). Parantez içleri kılavuz bölüm numaralarıdır.

---

## 1. Tüm görevler için ortak

| # | Gereksinim | Kaynak | Ceza / önem |
|---|---|---|---|
| 1.1 | **Aktivite ışığı kontrolü**: Yeşil = uzaktan kumanda, Sarı = otonom, Kırmızı = devre dışı. Görev boyunca **1 Hz** sürekli yanıp sönmeli; mod değişince **anında** renk değişmeli. Sabit ışık / sadece mod değişiminde yanan ışık geçersiz. | 3.1.5.1 | −%10 (görev başına 1 kez) |
| 1.2 | Yanıp sönme = kontrol sisteminin "canlı" olduğunun göstergesi → ışık, kontrol döngüsünün **heartbeat**'ine bağlanmalı (yazılım donarsa ışık da durmalı). Yanıp sönme durursa hakem E-stop'a basabilir. | 3.1.5.1 | Müdahale sayılır |
| 1.3 | **Uzaktan kumanda (teleop) yazılımı**: rover–üs arası RF bağlantı (uydu/hücresel yasak). Saha ~40 m çap, anten üs dışında ≥10 m kablo, direk ≤3 m. | 3.1.6, 4.3 | — |
| 1.4 | **Yer istasyonu arayüzü**: Üs ekibi rover'ı doğrudan göremez → canlı kamera akışı + telemetri ile sürüş. | 4.4 | — |
| 1.5 | Çevredeki kablosuz cihazlarla aynı ortamda çalışabilme (frekans/kanal seçimi, kopma toleransı). BTK frekans planına uyum. | 3.1.6 | — |
| 1.6 | **Geofencing** algoritması (saha merkez koordinatları verilecek) — şiddetle tavsiye. Saha dışına çıkış = müdahale. | 4.13 | Müdahale −%15/40/70 |
| 1.7 | Koordinat formatı: **WGS84 enlem/boylam + EGM96 geoit yüksekliği**, ör. `(41.100276, 29.020975, 53.96)`. | 4.12 | — |
| 1.8 | "Hedefe ulaşma" mesafesi: Otonom görevde **2 m**, diğerlerinde **1,5 m** (rover'ın en yakın noktası ile hedef yüzeyi arası). | 4.14 | — |
| 1.9 | Teknik kontrol: Rover teleop ile **≥5 m ilerleyip 360° dönebilmeli** (Kırmızı madde – geçemezse hiç yarışamaz). Rover panelde bir butona basabilmeli. | 3.1.7 | Kırmızı madde |

## 2. RSCP / RSC-CM entegrasyonu (Otonom + Bilim görevindeki otonom kısım için kritik)

| # | Gereksinim | Kaynak |
|---|---|---|
| 2.1 | ARC'ın verdiği **RSC-CM** modülüne bağlantı: **RS-232, DB9 dişi**, **115200 bps, 8 veri biti, parity yok, 1 stop bit**. Yeterince uzun RS-232 kablo. | 4.15, 7.1.3.3.1 |
| 2.2 | **RSCP** çerçeveleme protokolünün parser/serializer'ı (ör. `NavigateToGPS` mesaj tipi). Detaylar, Python/C++ örnekleri ve **zorunlu mesaj zamanlamaları** GitHub deposunda → takip edilmeli. Son sürüm: **01.06.2027**. | 7.1.3.3.2, 2.3.1 |
| 2.3 | RSCP üzerinden **uzaktan durdurma** komutunu işleyip rover'ı durdurmak (Teknik kontrolde Turuncu madde → geçemezse Otonom göreve giremez). | 3.1.7 |
| 2.4 | RSC-CM montajı: rover'da **4 × M5** delik (donanım, ama yazılım ekibi konnektör/sürücüyü hazırlamalı). | 3.1.7 |

## 3. Otonom Görev (Ay sahası, 30 dk, 160 puan) — en yoğun yazılım yükü

**Genel kurallar (7.1.3.3):**
- Görev boyunca takım rover ile **hiçbir şekilde iletişim kuramaz** (başlat/durdur dahil). Tüm talimatlar RSCP'den gelir.
- Rover'daki **tüm antenler sökülür** → teleop yolu fiziksel olarak yok olmalı. **Uzaktan kumanda tespit edilirse −%100.**
- Bir sonraki aşamanın talimatı **gelmeden yapılan her hareket** → zorunlu uzaktan durdurma (−%5 her biri). Yazılım, komut gelene kadar kesinlikle beklemeli (state machine).
- Mikro rover'da da aynı aktivite ışığı kuralları geçerli.

| Adım | Yazılım işi | Puan |
|---|---|---|
| 0 | Aktivite ışığı hem ana hem mikro roverda doğru (sarı, 1 Hz) | 5 |
| 1 | Hava kilidinden otonom çıkış | 5 |
| 2 | RSCP'den **krater merkezi koordinatı** al → **GNSS tabanlı otonom navigasyon**, kratere giriş (eğimli arazi, engelden kaçınma) | 10 |
| 3 | **Manyetometre** ile 3 benzer kayadan manyetik olanı bul (arama deseni + sensör füzyonu), **2 m içinde tamamen dur**, kayanın **koordinatını hesapla ve RSCP ile gönder**. **Sadece ilk koordinat mesajı sayılır** → gönderimden önce doğrulama mantığı şart. | 20 |
| 4 | RSCP'den zirve koordinatı → tepeye otonom tırmanış, 2 m yarıçaplı dairenin içinde dur | 10 |
| 5 | **Mors kodu çözme**: kamerayla uzaktaki ışık işaretçisini bul, yanıp sönmeyi zaman serisi olarak oku, Uluslararası Mors ile decode et, mesajı RSCP ile gönder. **İlk karakter = lav tüpü (A/B/C)**. | 20 |
| Bonus | İşaretçinin **kerterizini (bearing)** hesapla ve gönder (pusula/IMU heading + görüntüdeki açısal konum) | 10 |
| 6 | `"return"` mesajı gelince **ArUco işaretlerini algılayarak** hava kilidine otonom dönüş | 15 |
| 7 | Mikro rover'ı yuvasından **otonom alma** (kol/rampa/kenetlenme/mikro roverın otonom tırmanması — görsel servo). Taşırken yere değmemeli (−%10). | 10 |
| 8 | RSCP'den lav tüpü sahası koordinatı → mikro rover taşınırken otonom navigasyon | 5 |
| 9 | **ArUco ile A/B/C girişlerini tanı**, Mors'tan gelen harfe göre doğru girişi seç, 2 m içinde dur, mikro roverı otonom konuşlandır | 15 |
| 10 | **Mikro rover**: girişteki ArUco'yu algılayıp tüpe otonom gir ve içeride ilerle (GNSS yok, muhtemelen loş ortam → görsel/odometri tabanlı) | 15 |
| 11 | Mikro rover kamerayla batarya ünitesindeki **yüzde değerini oku (OCR / 7-segment tanıma)** → ana rovera gönder → ana rover **RSCP ile iletir** | 20 |

**Altyapı ihtiyaçları:** lokalizasyon (GNSS + IMU + tekerlek odometrisi füzyonu), yol planlama, engel algılama, görev durum makinesi (RSCP mesajlarına bağlı), geofence, ArUco tespiti, mikro rover ↔ ana rover veri bağlantısı.

> ⚠️ Belirsiz nokta: Ana rover antenleri sökülürken mikro rover ↔ ana rover kablosuz bağlantısının nasıl ele alınacağı v.1'de net değil → S&C'ye sorulmalı.

## 4. Bilim Görevi (Mars sahası) — yazılım kısımları

| Adım | Yazılım işi | Kaynak |
|---|---|---|
| 2 | **Panoramik/stratigrafik fotoğraf** (tüm yapılar kadrajda; 360° şart değil) → görüntü birleştirme (stitching) aracı | 7.1.1.1 |
| 3, 8 | **Matkap kontrolü**: ≥10 cm derinlik ölçümü/geri bildirimi, ≥10 g numune (derinlik + ağırlık sensörü okuma) | 7.1.1.1 |
| 5, 10 | **Araç üstü ölçümler**: sensör verisini kaydet, zaman damgalı logla, sunumda istenen formatta çıkar (format sonra paylaşılacak). Sunumda **sensör sonuçları ekran görüntüleriyle tablo** halinde gösterilecek (2 puan). | 7.1.1.1, Puan #27 |
| 6–7 | **Güneş kavuşumu**: verilen koordinattan ikinci numune alanına **otonom gidiş** seçeneği (5 dk bekleme yerine). Otonom deneme başarısız olursa 5 dk dolana kadar manuel kontrole geçilemez → mod geçişleri ve aktivite ışığı doğru yönetilmeli. | 7.1.1.1 |
| 13 | Gizem bölgesinde kaya fotoğrafı → üs hakemine gösterilecek | 7.1.1.1 |
| Sunum | Numune alanı **ölçekli** fotoğraf, panoramik fotoğraflar, tüm görüntülerin kaydı/arşivlenmesi | 7.1.1.1 Bölüm 3 |

## 5. Gece Görevi (Mars, karanlıkta, 15 dk)

| Adım | Yazılım işi |
|---|---|
| 1–2 | **UV lamba kontrolü**, düşük ışıkta kamera ayarları (pozlama/kazanç), floresan kayanın tespiti (isteğe bağlı görüntü işleme) ve parlarken fotoğraf |
| 4–7 | Manipülatör kontrolü: kaya taşıma, SAC kapağını açma/kapama, numuneyi yerleştirme |
| 8–9, 12 | Lazer ünitesini etkinleştirme / devre dışı bırakma, numuneye yöneltme |
| 10–11 | Analiz butonuna basma, SAC ekranındaki sonucun **net, okunaklı fotoğrafı** |
| Genel | Karanlıkta teleop: aydınlatma kontrolü, gece görüşüne uygun kamera akışı |

## 6. İş Birliği Görevi (Ay, teleop, çok rover)

| Adım | Yazılım işi |
|---|---|
| 1–3 | Teleop navigasyon, kaydedici/sensör taşıma (manipülatör hassas kontrolü) |
| 5 | Alet panelindeki **PIN kodunu kamerayla oku**, arkadaki tuş takımına gir (birden fazla PIN) |
| 6 | Boru hattı **renk sırasını tanı**, doğru renkte yedek boruyu seç |
| 7 | Yakıt ikmali: bir rover pompayı çalıştırırken diğeri iniş aracındaki **yakıt seviyesini izleyip ortağına geri bildirim** verir → takımlar arası iletişim/koordinasyon yöntemi (İş Birliği Sunumunda anlatılacak) |
| 8 | Yagi anten montajı + pim hizalama (hassas kol kontrolü, çoklu kamera) |
| 9–10 | RTG değişimi: standart rover + **mikro rover** koordinasyonu |
| Genel | Aynı sahada çok sayıda rover → RF girişim dayanıklılığı; yer istasyonu gözlem noktasında |

## 7. Raporlar / Dokümantasyon

- Tasarım Raporunda rover'ın 3.1 gereksinimlerini karşıladığı gösterilmeli (yazılım mimarisi, otonomi, haberleşme dahil).
- **Video Sunumu**: rover'ın teknik kontrol maddelerini karşıladığı gösterilmeli (aktivite ışığı, teleop, RSCP uzaktan durdurma vb.).
- Her raporda **Yapay Zekâ Kullanım Beyanı** zorunlu (kodlama desteği dahil). Uydurma test sonucu/veri → diskalifiye.
- İş Birliği Sunumu: rover–astronot–yer kontrol **iletişim yöntemleri**.

## 8. Takip edilecek tarihler (yazılım ekibi için)

| Tarih | Olay |
|---|---|
| 13.12.2026 | Kılavuz v.2 |
| 24.01.2027 | Kılavuz v.3 (Mars sahası detayları; sonrasında kurallar esaslı değişmez) |
| 31.03.2027 | Rapor + video son tarihi |
| **01.06.2027** | **İletişim protokolünün (RSCP) son sürümü** |
| Temmuz 2027 | Finaller |
