# Simülasyon test sonuçları (5 Aralık 2026)

Depodaki gerçek kod (`aruco_reader.py`, `morse_reader.py`) simülasyonda üretilen kamera görüntüleriyle test edildi.
Kamera: 1280×720, 70° yatay görüş açısı, kalibrasyon kusursuz (gerçek kamerada hata daha yüksek olacak).

## ArUco (hava kilidi, 20 cm işaretler, aralarında 2,6 m)
| Durum | Okunan işaret | Mesafe hatası |
|---|---|---|
| 3 m, karşıdan | 2/2 | %0,5 |
| 5 m, karşıdan | 2/2 | %1,0 |
| 8 m, karşıdan | 2/2 | %1,4 |
| 10 m, karşıdan | 2/2 | %4,5 |
| 12 m | 2/2 | %2,0 |
| 15 m | 2/2 | %7,0 |
| 17–22 m | 0/2 | okunamadı |
| 1,5 m | 0/2 | işaretler görüş alanı dışında |
| 5 m, 15° yandan | 2/2 | %1,8 |
| 5 m, 30–55° yandan | 2/2 (ilk sürümde 1/2 görünüyordu: simülasyondaki çizim hatasıydı, düzeltildi) | %1–2,3 |
| 10 m, 45° yandan | 0/2 | okunamadı |
| 5 m, ışık %10 | 2/2 | %1,2 |
| 5 m, ışık %5 | normalde 0/2, `--clahe` ile 2/2 | %1,7 |
| 8 m, bulanıklık 1 px | 2/2 | %2,9–3,7 |
| 8 m, bulanıklık ≥2 px | 0/2 | okunamadı |

## Mors (mesaj "B2", tam boru hattı: işaretçiyi bulma + takip + çözme)
| Durum | Sonuç |
|---|---|
| 10, 20, 30, 40, 50 m (birim 100 ms) | hepsi "B2", güven 0,99 |
| birim 50 ms (30 FPS'te birim başına 1,5 kare) | "B2", güven 0,86 |
| birim 70 / 200 / 300 ms | "B2", güven 0,97–1,0 |

## Çıkarımlar
1. ArUco ~15 m'ye kadar okunuyor, en güvenilir aralık 3–8 m. Uzaktan RSCP/GNSS ile yaklaşıp son metrelerde ArUco'ya geçilmeli.
2. 1,5 m'den yakında iki işaret birden kadraja sığmıyor; 2 m'de durma kuralı için yaklaşma ~3 m'den başlamalı ve son kısım ölçülen mesafeyle tamamlanmalı.
3. ~~Yandan bakınca tek işaret~~ → simülasyon hatasıydı; 55°'ye kadar iki işaret de okunuyor. Hizalama için artık `lateral_offset_m` var.
4. Hareket bulanıklığı okumayı bozuyor → işaret okurken rover yavaşlamalı veya durmalı.
5. Karanlıkta (lav tüpü) `--clahe` açık olmalı.
6. Mors simülasyonda kusursuz; gerçek risk güneş, toz ve titreşim → atölyede LED ile test şart.

Not: Simülasyon gerçeğe göre temiz (lens bozulması, gerçek güneş yansıması, kamera gürültüsü yok). Bu sonuçlar üst sınır kabul edilmeli; asıl doğrulama basılı işaretlerle gerçek kamera testi.

## Revizyon sonrası (aruco_reader.py, dal: vision-saha-kiti)
| Durum | Önce | Sonra |
|---|---|---|
| 3 m mesafe hatası | %0,5 | %0,1 |
| 5 m mesafe hatası | %0,9 | %0,3 |
| 10 m, 30° yandan | %4,4 | %3,2 |
| 5 m, 65° yandan | 1 işaret | 2 işaret |
| Işık %5 | okunamadı | 2 işaret (otomatik CLAHE) |
| Işık %3 | okunamadı | 1 işaret |
| 17 m | okunamadı | 1 işaret |
| 8 m, bulanıklık 1,5 px | okunamadı | 1 işaret + "bulanık" uyarısı |
| Hız | ~5 ms/kare | işaret varken ~7 ms, yokken ~55 ms |
Değişmeyenler: 18–22 m okunamıyor, 10–15 m'de hata %4–7, ≥2 px bulanıklıkta okunamıyor (fiziksel sınır → bulanıklık uyarısıyla rover yavaşlamalı).
