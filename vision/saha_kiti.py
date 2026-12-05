"""
LUPUS - Saha test kiti uretici (ARC'27 Otonom Gorev, goruntu isleme)

Uretilen dosyalar (--out klasorune):
  isaretler_A4_18cm.pdf     : Tek A4'e sigan 18 cm isaretler (aruco_reader.py --size 0.18 ile kullanin)
  isaretler_A4_20cm_kenarliksiz.pdf: Tek A4'te 20 cm (kenarliksiz baski gerekir, 5 mm kenar payi)
  isaretler_A4_20cm_2sayfa.pdf: Gercek boy 20 cm isaret, iki A4'e bolunmus (kes-yapistir)
  isaretler_A4_masa.pdf     : Masa testi icin 10 cm isaretler (aruco_reader.py --size 0.10 ile kullanin)
  isaretler_A3.pdf          : (--a3 ile) Gercek boy 20 cm, A3 sayfa basina bir isaret
  kalibrasyon_tahtasi_A4.pdf: 10 x 7 kare satranc tahtasi, kare 25 mm (9 x 6 ic kose)
  onizleme/*.png            : Ekranda bakmak icin PNG onizlemeler

Kullanim:
  python saha_kiti.py --out saha_kiti
  python saha_kiti.py --out saha_kiti --extra "101:LAVA_A,102:LAVA_B,103:LAVA_C"

BASKI: Yazici ayarinda "Gercek boyut / %100 / Olceklendirme yok" secin.
Her sayfadaki 10 cm cetvel cizgisini metreyle olcun; 10,0 cm degilse baski olcekli cikmistir.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

DICT_NAME = "DICT_ARUCO_ORIGINAL"

# ARC'26 kilavuzundan cozulen isaretler (bkz. README). Saginda ve solunda ayni ID.
OFFICIAL = [
    (297, "M1 - HAVA KILIDI (sol)", "AIRLOCK"),
    (297, "M1 - HAVA KILIDI (sag)", "AIRLOCK"),
    (269, "M2 - LAV TUPU GIRISI (sol)", "LAVA_TUBE"),
    (269, "M2 - LAV TUPU GIRISI (sag)", "LAVA_TUBE"),
]
# ARC'27 A/B/C ID'leri henuz yayinlanmadi: GECICI test ID'leri
PROVISIONAL = [
    (101, "LAV TUPU A (GECICI TEST ID)", "LAVA_A"),
    (102, "LAV TUPU B (GECICI TEST ID)", "LAVA_B"),
    (103, "LAV TUPU C (GECICI TEST ID)", "LAVA_C"),
]


def marker_bits(marker_id: int) -> np.ndarray:
    """Isaretin cerceve dahil hucre matrisi (1 = beyaz, 0 = siyah)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    n = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, marker_id, n, borderBits=1)
    return (img > 127).astype(np.uint8)


def draw_marker(c: canvas.Canvas, bits: np.ndarray, x0: float, y0: float, size: float):
    """(x0, y0) sol-alt kose, size = siyah karenin kenari (pt). Vektor cizim: keskin baski."""
    n = bits.shape[0]
    cell = size / n
    c.setFillColorRGB(0, 0, 0)
    for r in range(n):
        for col in range(n):
            if bits[r, col] == 0:
                c.rect(x0 + col * cell, y0 + (n - 1 - r) * cell, cell, cell, stroke=0, fill=1)


def draw_ruler(c: canvas.Canvas, x: float, y: float, length_mm: float = 100):
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.8)
    c.line(x, y, x + length_mm * mm, y)
    for i in range(0, int(length_mm) + 1, 10):
        h = 4 * mm if i % 50 == 0 else 2 * mm
        c.line(x + i * mm, y, x + i * mm, y + h)
    c.setFont("Helvetica", 8)
    c.drawString(x, y - 4 * mm, f"OLCEK KONTROLU: bu cizgi tam {length_mm / 10:.0f} cm olmali")


def tr(s: str) -> str:
    # Standart PDF fontlari Turkce karakterleri tam desteklemiyor; ASCII'ye cevir.
    return s.translate(str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC"))


def marker_page(c, page_size, marker_id, title, label, size_mm, provisional):
    pw, ph = page_size
    size = size_mm * mm
    x0 = (pw - size) / 2
    y0 = (ph - size) / 2 + 15 * mm
    draw_marker(c, marker_bits(marker_id), x0, y0, size)

    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 18 if size_mm >= 150 else 12)
    c.drawCentredString(pw / 2, y0 - 14 * mm, tr(title))
    c.setFont("Helvetica", 10)
    c.drawCentredString(pw / 2, y0 - 21 * mm,
                        f"ID {marker_id}  |  {DICT_NAME} (5x5)  |  etiket: {label}  |  "
                        f"siyah kare kenari: {size_mm / 10:.0f} cm")
    if provisional:
        c.setFillColorRGB(0.7, 0.1, 0.1)
        c.drawCentredString(pw / 2, y0 - 27 * mm,
                            "ARC'27 resmi ID'leri yayinlaninca bu sayfayi yeniden uretin.")
        c.setFillColorRGB(0, 0, 0)
    if size_mm == 200 and page_size == A4:
        c.setFillColorRGB(0.7, 0.1, 0.1)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(pw / 2, y0 - 33 * mm,
                            "KENARLIKSIZ (borderless) ve %100 basin. Siyah kare 20,0 cm degilse kullanmayin.")
        c.setFillColorRGB(0, 0, 0)
    if size_mm != 200:
        c.setFont("Helvetica-Bold", 10)
        c.drawCentredString(pw / 2, y0 - 33 * mm,
                            f"aruco_reader.py --size {size_mm / 1000:.2f} ile kullanin")
    c.setFont("Helvetica", 8)
    c.drawCentredString(pw / 2, y0 + size + 6 * mm,
                        "Siyah karenin cevresindeki beyaz bosluga dokunmayin (en az 1 hucre).")
    draw_ruler(c, 20 * mm, 22 * mm)
    c.setFont("Helvetica", 7)
    c.drawRightString(pw - 15 * mm, 12 * mm, "LUPUS - ARC'27 saha test kiti - Gercek boyut (%100) basin")
    c.showPage()


def build_markers_pdf(path, page_size, size_mm, items):
    c = canvas.Canvas(path, pagesize=page_size)
    c.setTitle("LUPUS ArUco isaretleri")
    for mid, title, label, prov in items:
        marker_page(c, page_size, mid, title, label, size_mm, prov)
    c.save()


def build_split_pdf(path, items, size_mm=200, overlap_mm=15):
    """20 cm isareti iki A4 yatay sayfaya boler. Sayfa 1 kesik cizgiden kesilir,
    sayfa 2'deki ayni cizginin uzerine hizalanip yapistirilir."""
    page = landscape(A4)
    pw, ph = page
    size = size_mm * mm
    half = size / 2
    x0 = (pw - size) / 2
    c = canvas.Canvas(path, pagesize=page)
    c.setTitle("LUPUS ArUco isaretleri - 20 cm, iki A4")
    for mid, title, label, prov in items:
        bits = marker_bits(mid)
        for part in (1, 2):
            if part == 1:   # ust yari; kesim cizgisi sayfanin altina yakin
                cut_y = 40 * mm
                y0 = cut_y - half
                clip = (x0 - 5 * mm, cut_y, size + 10 * mm, half + 5 * mm)
            else:           # alt yari + bindirme seridi
                cut_y = ph - 30 * mm
                y0 = cut_y - half
                clip = (x0 - 5 * mm, y0 - 5 * mm, size + 10 * mm, half + overlap_mm * mm + 5 * mm)
            c.saveState()
            p = c.beginPath(); p.rect(*clip); c.clipPath(p, stroke=0, fill=0)
            draw_marker(c, bits, x0, y0, size)
            c.restoreState()
            c.setDash(4, 3); c.setLineWidth(0.6); c.setStrokeColorRGB(0.8, 0.1, 0.1)
            c.line(10 * mm, cut_y, pw - 10 * mm, cut_y)
            c.setDash()
            for xx in (x0, x0 + size):   # hizalama isaretleri
                c.line(xx, cut_y - 4 * mm, xx, cut_y + 4 * mm)
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica-Bold", 11)
            if part == 1:
                c.drawString(15 * mm, ph - 15 * mm, tr(f"{title}  -  SAYFA 1/2 (UST YARI)"))
                c.setFont("Helvetica", 9)
                c.drawString(15 * mm, cut_y - 8 * mm,
                             "Bu sayfayi kirmizi kesik cizgiden KESIN ve 2. sayfadaki kirmizi cizginin "
                             "tam uzerine, dikey hizalama cizgileri ust uste gelecek sekilde yapistirin.")
            else:
                c.drawString(15 * mm, 15 * mm, tr(f"{title}  -  SAYFA 2/2 (ALT YARI)"))
                c.setFont("Helvetica", 9)
                c.drawString(15 * mm, 9 * mm,
                             f"ID {mid} | {DICT_NAME} | siyah kare kenari 20 cm | "
                             "kirmizi cizginin ustundeki serit yapistirma payidir.")
                if prov:
                    c.setFillColorRGB(0.7, 0.1, 0.1)
                    c.drawString(15 * mm, 4 * mm, "GECICI TEST ID: ARC'27 resmi ID'leri gelince yeniden uretin.")
                    c.setFillColorRGB(0, 0, 0)
                draw_ruler(c, pw - 120 * mm, 22 * mm)
            c.showPage()
    c.save()


def build_checkerboard_pdf(path, cols=10, rows=7, square_mm=25.0):
    page = landscape(A4)
    pw, ph = page
    c = canvas.Canvas(path, pagesize=page)
    c.setTitle("LUPUS kamera kalibrasyon tahtasi")
    s = square_mm * mm
    x0 = (pw - cols * s) / 2
    y0 = (ph - rows * s) / 2 + 6 * mm
    c.setFillColorRGB(0, 0, 0)
    for r in range(rows):
        for col in range(cols):
            if (r + col) % 2 == 0:
                c.rect(x0 + col * s, y0 + r * s, s, s, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x0, y0 - 7 * mm,
                 f"Kalibrasyon tahtasi: {cols}x{rows} kare, kare {square_mm:.0f} mm, "
                 f"ic kose {cols - 1}x{rows - 1}")
    c.setFont("Helvetica", 8)
    c.drawString(x0, y0 - 11 * mm,
                 f"python kalibrasyon.py --camera 0 --cols {cols - 1} --rows {rows - 1} "
                 f"--square {square_mm / 1000:.3f}   |  Sert, duz bir yuzeye yapistirin.")
    draw_ruler(c, 15 * mm, 12 * mm)
    c.showPage()
    c.save()


def png_preview(path, marker_id, title, px=700):
    bits = marker_bits(marker_id)
    n = bits.shape[0]
    cell = px // n
    img = cv2.resize(bits * 255, (n * cell, n * cell), interpolation=cv2.INTER_NEAREST)
    pad = cell
    img = cv2.copyMakeBorder(img, pad, pad + 60, pad, pad, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, tr(title), (pad, img.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(img, f"ID {marker_id} | {DICT_NAME}", (pad, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
    cv2.imwrite(path, img)


def parse_extra(s):
    out = []
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split(":")
            out.append((int(k), f"{v.strip()} (ARC'27)", v.strip()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="LUPUS saha test kiti (PDF) uretici")
    ap.add_argument("--out", default="saha_kiti")
    ap.add_argument("--a3", action="store_true", help="A3 gercek boy PDF'i de uret")
    ap.add_argument("--extra", help="Resmi ARC'27 ID'leri: '101:LAVA_A,102:LAVA_B,103:LAVA_C' "
                                    "(verilirse gecici ID'lerin yerine gecer)")
    args = ap.parse_args(argv)

    os.makedirs(os.path.join(args.out, "onizleme"), exist_ok=True)
    extra = parse_extra(args.extra)
    items = [(m, t, l, False) for m, t, l in OFFICIAL]
    items += [(m, t, l, False) for m, t, l in extra] if extra else \
             [(m, t, l, True) for m, t, l in PROVISIONAL]

    if args.a3:
        build_markers_pdf(os.path.join(args.out, "isaretler_A3.pdf"), A3, 200, items)
    build_markers_pdf(os.path.join(args.out, "isaretler_A4_18cm.pdf"), A4, 180, items)
    build_markers_pdf(os.path.join(args.out, "isaretler_A4_20cm_kenarliksiz.pdf"), A4, 200, items)
    build_split_pdf(os.path.join(args.out, "isaretler_A4_20cm_2sayfa.pdf"), items)
    uniq = list({m: (m, t.split(" (")[0], l, p) for m, t, l, p in items}.values())
    build_markers_pdf(os.path.join(args.out, "isaretler_A4_masa.pdf"), A4, 100, uniq)
    build_checkerboard_pdf(os.path.join(args.out, "kalibrasyon_tahtasi_A4.pdf"))
    for m, t, l, p in uniq:
        png_preview(os.path.join(args.out, "onizleme", f"{l}_{m}.png"), m, t)
    print(f"Saha kiti {args.out}/ klasorune yazildi.")


if __name__ == "__main__":
    main()
