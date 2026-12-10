"""
ARC'27 - Batarya yuzdesi okuma modulu
=====================================

Sartname (ARC'27 7.1.3.1 Adim 11 "Read the battery level and send it", 20 puan):
  * Her lav tupunde sarj seviyesini YUZDE olarak gosteren bir batarya unitesi var.
  * Mikro rover degeri KAMERASIYLA okur, ana rovera gonderir; ana rover RSCP ile iletir.
  * Deger iletilince gorev tamamlanmis sayilir -> yanlis deger gondermemek kritik.
  Ekranin tipi (7 segment / LCD / normal ekran), rengi ve "%" isaretinin yeri
  sartnamede YOK. Kod hepsine dayanikli yazildi.

Neden hazir OCR (Tesseract, EasyOCR) degil?
  * 7 segment rakamlari normal OCR'lar kotu okur; Tesseract ayrica kurulum ister.
  * Burada sadece 11 sinif var (0-9 ve %). Kucuk, bagimliliksiz bir siniflandirici
    yeterli ve mikro rover gibi zayif bir bilgisayarda hizli calisir.

Algoritma:
  1) Gri goruntu (+ karanlik tup icin CLAHE). Iki kutup denenir:
     acik zemin/koyu yazi ve koyu zemin/acik yazi.
  2) Esikleme (yerel adaptif + Otsu) -> baglantili bilesenler.
  3) Ayni karakterin parcalari birlestirilir (7 segmentin ayri segmentleri,
     "%" isaretinin 3 parcasi). Ekran cercevesi gibi baska seyleri cevreleyen
     sekiller atilir.
  4) Benzer yukseklikte, ayni hizada, yan yana karakterler bir "satir" olur.
  5) Her karakter HOG ozellikleri + k-en-yakin-komsu ile siniflandirilir.
     Siniflandirici acilista SENTETIK olarak egitilir: OpenCV Hershey yazi
     tipleri, bilgisayardaki TTF yazi tipleri ve cizilmis 7 segment rakamlar.
  6) Satir "%?ddd%?" kalibina uymali ve deger 0-100 olmali; en iyi satir secilir.
  7) BatteryVoter: birkac karenin cogunluk oyu -> tek karelik hatalar elenir.

Kullanim:
  python battery_reader.py --camera 0 --gui
  python battery_reader.py --image ekran.jpg
  python battery_reader.py --camera 0 --roi 400 200 300 150      # ekran bolgesi biliniyorsa
  python battery_reader.py --make-test-image 73 --style seg7 --out test.png
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

CLASSES = list("0123456789%")
GW, GH = 24, 32                          # siniflandirici giris boyutu (genislik, yukseklik)
PATTERN = re.compile(r"^%?(\d{1,3})%?$")

# ---------------------------------------------------------------------------
# 7 segment cizimi (egitim ve test icin)
# ---------------------------------------------------------------------------
#  a
# f b
#  g
# e c
#  d
SEG7 = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
        "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
SEG7_ALT = {"7": "abcf", "9": "abcfg", "6": "fgedc"}     # bazi ekranlardaki varyantlar


def draw_seg7(ch: str, h: int = 60, thick: float = 0.16, gap: float = 0.02,
              shear: float = 0.0, segs: str | None = None, width_ratio: float = 0.55):
    """Tek bir 7 segment rakami cizer (beyaz murekkep, siyah zemin)."""
    segs = segs or SEG7[ch]
    w = int(h * width_ratio)
    t = max(2, int(h * thick))
    g = int(h * gap)
    pad = int(h * 0.25)
    img = np.zeros((h + 2 * pad, w + 2 * pad + int(abs(shear) * h)), np.uint8)
    ox, oy = pad + (int(shear * h) if shear > 0 else 0), pad
    mid = h // 2
    rects = {
        "a": (t // 2 + g, 0, w - t // 2 - g, t),
        "d": (t // 2 + g, h - t, w - t // 2 - g, h),
        "g": (t // 2 + g, mid - t // 2, w - t // 2 - g, mid + t - t // 2),
        "f": (0, t // 2 + g, t, mid - g),
        "b": (w - t, t // 2 + g, w, mid - g),
        "e": (0, mid + g, t, h - t // 2 - g),
        "c": (w - t, mid + g, w, h - t // 2 - g),
    }
    for s in segs:
        x0, y0, x1, y1 = rects[s]
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        pts[:, 0] += ox - shear * (pts[:, 1] - h / 2) if shear else ox
        pts[:, 1] += oy
        cv2.fillConvexPoly(img, pts.round().astype(np.int32), 255)
    return img


# ---------------------------------------------------------------------------
# Ozellik cikarma
# ---------------------------------------------------------------------------
def normalize_glyph(ink: np.ndarray) -> np.ndarray:
    """Murekkebi beyaz (255) olan kirpilmis karakteri en-boy oranini koruyarak GWxGH'ye yerlestirir."""
    h, w = ink.shape
    s = (GH - 4) / h
    if w * s > GW - 2:
        s = (GW - 2) / w
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(ink, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((GH, GW), np.uint8)
    x0, y0 = (GW - nw) // 2, (GH - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def _hog(img: np.ndarray, cell: int = 4, bins: int = 9) -> np.ndarray:
    """Kucuk HOG (OpenCV 5'te HOGDescriptor ana pakette yok): 4x4 hucre, 2x2 blok normalizasyonu."""
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / (180.0 / bins)
    b0 = np.floor(ang).astype(int) % bins
    frac = ang - np.floor(ang)
    cy, cx = img.shape[0] // cell, img.shape[1] // cell
    hist = np.zeros((cy, cx, bins), np.float32)
    rows = (np.arange(img.shape[0]) // cell)[:, None].repeat(img.shape[1], 1)
    cols = (np.arange(img.shape[1]) // cell)[None, :].repeat(img.shape[0], 0)
    np.add.at(hist, (rows, cols, b0), mag * (1 - frac))
    np.add.at(hist, (rows, cols, (b0 + 1) % bins), mag * frac)
    blocks = []
    for y in range(cy - 1):
        for x in range(cx - 1):
            v = hist[y:y + 2, x:x + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-5))
    return np.concatenate(blocks)


def glyph_features(ink: np.ndarray) -> np.ndarray:
    h, w = ink.shape
    hog = _hog(normalize_glyph(ink))
    hog /= np.linalg.norm(hog) + 1e-6
    aspect = math.log(max(w, 1) / max(h, 1))
    fill = float((ink > 127).mean())
    return np.concatenate([hog, [aspect * 0.6, fill * 0.6]]).astype(np.float32)


def crop_ink(binary: np.ndarray):
    ys, xs = np.nonzero(binary > 127)
    if len(xs) == 0:
        return None
    return binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# ---------------------------------------------------------------------------
# Sentetik egitim
# ---------------------------------------------------------------------------
_TTF_CANDIDATES = [
    # Windows
    "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "consola.ttf", "consolab.ttf", "segoeui.ttf",
    "segoeuib.ttf", "calibri.ttf", "calibrib.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf",
    "tahomabd.ttf", "cour.ttf", "courbd.ttf", "lucon.ttf", "times.ttf", "impact.ttf",
    # Linux
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationMono-Regular.ttf",
]
_FONT_DIRS = [r"C:/Windows/Fonts", "/usr/share/fonts", "/usr/local/share/fonts",
              os.path.expanduser("~/.fonts"), "/Library/Fonts", "/System/Library/Fonts"]


def find_ttf_fonts(limit: int = 14) -> list[str]:
    found = []
    for d in _FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for name in _TTF_CANDIDATES:
            hits = glob.glob(os.path.join(d, "**", name), recursive=True)
            if hits:
                found.append(hits[0])
    seen, out = set(), []
    for f in found:
        k = os.path.basename(f).lower()
        if k not in seen:
            seen.add(k); out.append(f)
    return out[:limit]


def _render_hershey(ch, font, thick, italic):
    img = np.zeros((120, 120), np.uint8)
    cv2.putText(img, ch, (20, 90), font | (cv2.FONT_ITALIC if italic else 0), 2.2, 255, thick,
                cv2.LINE_AA)
    return img


def _render_ttf(ch, path, size=72):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    try:
        fnt = ImageFont.truetype(path, size)
    except OSError:
        return None
    im = Image.new("L", (140, 140), 0)
    ImageDraw.Draw(im).text((25, 15), ch, font=fnt, fill=255)
    return np.array(im)


def _augment(img, rng):
    h, w = img.shape
    out = []
    for _ in range(6):
        a = rng.uniform(-6, 6)
        sh = rng.uniform(-0.12, 0.12)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        M[0, 1] += sh
        im = cv2.warpAffine(img, M, (w, h))
        k = rng.integers(0, 3)
        if k == 1:
            im = cv2.erode(im, np.ones((3, 3), np.uint8))
        elif k == 2:
            im = cv2.dilate(im, np.ones((3, 3), np.uint8))
        ink = crop_ink((im > 110).astype(np.uint8) * 255)
        if ink is None or ink.shape[0] < 5:
            continue
        # dusuk cozunurluk benzetimi
        th = int(rng.uniform(12, 40))
        s = th / ink.shape[0]
        small = cv2.resize(ink, (max(1, round(ink.shape[1] * s)), th), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.3, 1.0))
        small = ((small > 110) * 255).astype(np.uint8)
        ink2 = crop_ink(small)
        if ink2 is not None:
            out.append(ink2)
    return out


class GlyphClassifier:
    """HOG + k-en-yakin-komsu. Acilista sentetik veriyle egitilir (~1-3 sn)."""

    def __init__(self, seed: int = 0, cache: str | None = None):
        if cache and os.path.exists(cache):
            d = np.load(cache)
            self.X, self.y = d["X"], d["y"]
            return
        rng = np.random.default_rng(seed)
        X, y = [], []

        def add(img, label):
            for ink in _augment(img, rng):
                X.append(glyph_features(ink)); y.append(label)

        hershey = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
                   cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN]
        fonts = find_ttf_fonts()
        for li, ch in enumerate(CLASSES):
            for f in hershey:
                for th in (2, 4, 7):
                    for it in (False, True):
                        add(_render_hershey(ch, f, th, it), li)
            for p in fonts:
                im = _render_ttf(ch, p)
                if im is not None:
                    add(im, li)
            if ch.isdigit():
                variants = [SEG7[ch]] + ([SEG7_ALT[ch]] if ch in SEG7_ALT else [])
                for segs in variants:
                    for thick in (0.10, 0.16, 0.22):
                        for shear in (0.0, 0.12):
                            for gap in (0.0, 0.03):
                                add(draw_seg7(ch, 64, thick, gap, shear, segs), li)
        self.X = np.array(X, np.float32)
        self.y = np.array(y, np.int32)
        if cache:
            np.savez_compressed(cache, X=self.X, y=self.y)

    def classify(self, ink: np.ndarray, k: int = 7):
        """(karakter, guven 0..1, en yakin uzaklik) dondurur."""
        return self.classify_many([ink], k)[0]

    def classify_many(self, inks: list, k: int = 7):
        """Birden cok karakteri tek matris carpimiyla siniflandirir (hizli)."""
        if not inks:
            return []
        if not hasattr(self, "_x2"):
            self._x2 = (self.X ** 2).sum(1)
        F = np.stack([glyph_features(i) for i in inks])
        D2 = self._x2[None, :] - 2.0 * F @ self.X.T + (F ** 2).sum(1)[:, None]
        D = np.sqrt(np.maximum(D2, 0))
        out = []
        for d in D:
            idx = np.argpartition(d, k)[:k]
            idx = idx[np.argsort(d[idx])]
            votes = Counter()
            for i in idx:
                votes[int(self.y[i])] += 1.0 / (d[i] + 1e-3)
            lab, score = votes.most_common(1)[0]
            conf = score / sum(votes.values())
            dmin = float(d[idx[0]])
            conf *= math.exp(-max(0.0, dmin - 0.35) * 4)  # tanidik olmayan sekil -> dusuk guven
            out.append((CLASSES[lab], float(conf), dmin))
        return out


# ---------------------------------------------------------------------------
# Okuma
# ---------------------------------------------------------------------------
@dataclass
class BatteryReading:
    value: int | None                  # 0..100 ya da None
    text: str = ""                     # ham okunan dizi ("%73", "73%", "73")
    confidence: float = 0.0
    bbox: tuple | None = None          # (x, y, w, h) tam goruntude
    char_boxes: list = field(default_factory=list)
    has_percent: bool = False
    suspicious: bool = False           # bir karakter eksik okunmus olabilir


def _looks_incomplete(line, all_lines) -> bool:
    """Secilen satirin yaninda/arasinda ayni boyda okunamamis bir karakter var mi?"""
    h = float(np.median([b[3] for b in line]))
    x0 = min(b[0] for b in line); x1 = max(b[0] + b[2] for b in line)
    yc = float(np.median([b[1] + b[3] / 2 for b in line]))
    # 1) baska bir esiklemede ayni yerde daha uzun bir satir bulunduysa
    for other in all_lines:
        if len(other) <= len(line):
            continue
        ox0 = min(b[0] for b in other); ox1 = max(b[0] + b[2] for b in other)
        oh = float(np.median([b[3] for b in other]))
        oyc = float(np.median([b[1] + b[3] / 2 for b in other]))
        if min(x1, ox1) - max(x0, ox0) > 0.5 * (x1 - x0) and 0.75 < oh / h < 1.33 \
                and abs(oyc - yc) < 0.3 * h:
            return True
    # 2) karakterler arasinda bir karakter sigacak kadar bosluk varsa
    if len(line) >= 2:
        gaps = [line[i + 1][0] - (line[i][0] + line[i][2]) for i in range(len(line) - 1)]
        if max(gaps) > 0.45 * h and (len(gaps) == 1 or max(gaps) > 2.0 * max(1, min(gaps))):
            return True
    return False


def _merge_pieces(boxes):
    """Ayni karakterin parcalarini (7 segment segmentleri, % parcalari) birlestirir."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: boxes[i][0])     # x'e gore tarama: sadece ust uste binenler
    for a, i in enumerate(order):
        xi, yi, wi, hi = boxes[i]
        for j in order[a + 1:]:
            xj, yj, wj, hj = boxes[j]
            if xj >= xi + wi:
                break
            ov = min(xi + wi, xj + wj) - max(xi, xj)
            if ov < 0.3 * min(wi, wj):
                continue
            # dar parcanin merkezi genis parcanin yatay araliginda olmali
            # (yan yana duran iki ayri karakterin kenarlari birlesmesin)
            (xw, ww), (xn, wn) = ((xi, wi), (xj, wj)) if wi >= wj else ((xj, wj), (xi, wi))
            cn = xn + wn / 2
            if not (xw - 0.2 * ww <= cn <= xw + 1.2 * ww):
                continue
            # ekrandaki uzun yatay bar gostergesi rakamlarla birlesmesin
            if (wi > 2.5 * wj and wi > 5 * hi) or (wj > 2.5 * wi and wj > 5 * hj):
                continue
            vgap = max(yi, yj) - min(yi + hi, yj + hj)       # negatif = dikeyde ust uste
            # 7 segmentte segmentler neredeyse birbirine degiyor; bar gostergesi ise belirgin bosluklu
            if vgap > 0.06 * max(hi, hj) + 1:
                continue
            # biri digerini tamamen sariyorsa (cerceve) birlestirme
            if (xi <= xj and yi <= yj and xi + wi >= xj + wj and yi + hi >= yj + hj and hi > 1.5 * hj) or \
               (xj <= xi and yj <= yi and xj + wj >= xi + wi and yj + hj >= yi + hi and hj > 1.5 * hi):
                continue
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        xs = [boxes[i][0] for i in g]; ys = [boxes[i][1] for i in g]
        xe = [boxes[i][0] + boxes[i][2] for i in g]; ye = [boxes[i][1] + boxes[i][3] for i in g]
        out.append((min(xs), min(ys), max(xe) - min(xs), max(ye) - min(ys)))
    return out


def _lines(boxes):
    """Benzer yukseklikte, ayni hizada ve yan yana kutulari satirlara ayirir."""
    boxes = sorted(boxes, key=lambda b: b[0])
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i in range(n):
        xi, yi, wi, hi = boxes[i]
        for j in range(i + 1, n):
            xj, yj, wj, hj = boxes[j]
            gap = xj - (xi + wi)
            h = max(hi, hj)
            if gap > 1.0 * h:
                break
            if gap < -0.15 * h:
                continue
            if not (0.7 < hj / hi < 1.43):
                continue
            if abs((yi + hi / 2) - (yj + hj / 2)) > 0.3 * h:
                continue
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    return [sorted(g, key=lambda b: b[0]) for g in groups.values()]


class BatteryReader:
    def __init__(self, classifier: GlyphClassifier | None = None, min_char_h: int = 10,
                 use_clahe: bool = True):
        self.clf = classifier or GlyphClassifier()
        self.min_char_h = min_char_h
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) if use_clahe else None

    def _binaries(self, gray):
        h, w = gray.shape
        block = max(15, (min(h, w) // 6) | 1)
        for inv in (False, True):
            g = 255 - gray if inv else gray
            # yazi = yerel ortalamadan belirgin sekilde parlak pikseller
            yield cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
                                        block, -12)
            _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            yield otsu

    def read(self, frame, roi=None) -> BatteryReading:
        ox, oy = 0, 0
        if roi is not None:
            x, y, w, h = roi
            frame = frame[y:y + h, x:x + w]
            ox, oy = x, y
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 3)                  # sensor gurultusu (karanlikta artar)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
            gray = cv2.medianBlur(gray, 3)              # CLAHE'nin buyuttugu gurultu
        H, W = gray.shape
        best = BatteryReading(None)
        best_score, best_line, all_lines = 0.0, None, []
        for binary in self._binaries(gray):
            n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            st = stats[1:]
            keep = (st[:, cv2.CC_STAT_AREA] >= 6) & (np.maximum(st[:, 2], st[:, 3]) >= 4) & \
                   (st[:, 3] < 0.95 * H)
            raw = [tuple(int(v) for v in s[:4]) for s in st[keep]]
            if len(raw) > 6000:                     # cok gurultulu esikleme
                continue
            chars = []
            for b in _merge_pieces(raw):
                x, y, w, h = b
                if h < self.min_char_h or h > 0.9 * H or not (0.08 < w / h < 1.6):
                    continue
                ink = binary[y:y + h, x:x + w]
                fill = (ink > 0).mean()
                if not (0.08 < fill < 0.95):
                    continue
                chars.append(b)
            lines = [ln for ln in _lines(chars) if 1 <= len(ln) <= 5]
            all_lines.extend(lines)
            flat = [b for ln in lines for b in ln]
            res = self.clf.classify_many([binary[y:y + h, x:x + w] for (x, y, w, h) in flat])
            pos = 0
            for line in lines:
                cls = res[pos:pos + len(line)]
                pos += len(line)
                txt = "".join(c for c, _, _ in cls)
                confs = [c for _, c, _ in cls]
                m = PATTERN.match(txt)
                if not m or txt.count("%") > 1:
                    continue
                val = int(m.group(1))
                if val > 100 or (len(m.group(1)) > 1 and m.group(1)[0] == "0"):
                    continue
                conf = float(np.mean(confs) * min(confs) ** 0.5)
                hmean = np.mean([b[3] for b in line])
                score = conf * (1.25 if "%" in txt else 1.0) * (0.85 + 0.15 * min(1.0, hmean / (0.3 * H)))
                if len(m.group(1)) == 1 and "%" not in txt:
                    score *= 0.6                        # tek basina tek rakam zayif kanit
                if score > best_score:
                    xs = [b[0] for b in line]; ys = [b[1] for b in line]
                    xe = [b[0] + b[2] for b in line]; ye = [b[1] + b[3] for b in line]
                    best_score, best_line = score, line
                    best = BatteryReading(
                        value=val, text=txt, confidence=round(conf, 3),
                        bbox=(min(xs) + ox, min(ys) + oy, max(xe) - min(xs), max(ye) - min(ys)),
                        char_boxes=[(x + ox, y + oy, w, h) for (x, y, w, h) in line],
                        has_percent="%" in txt)
        if best.value is not None and _looks_incomplete(best_line, all_lines):
            # Bir rakam dusmus olabilir (orn. "%48" -> "%4"). Yanlis degeri RSCP'ye
            # gondermektense bu kareyi oylamaya sokmayalim.
            best.confidence = round(best.confidence * 0.3, 3)
            best.suspicious = True
        return best

    @staticmethod
    def draw(frame, r: BatteryReading):
        out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if r.value is None:
            cv2.putText(out, "batarya: okunamadi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return out
        for (x, y, w, h) in r.char_boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), 1)
        x, y, w, h = r.bbox
        cv2.rectangle(out, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 255, 0), 2)
        cv2.putText(out, f"%{r.value}  ({r.text}, guven {r.confidence:.2f})", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return out


class BatteryVoter:
    """Birkac karenin cogunluk oyu. Deger RSCP ile yalnizca bir kez gonderilecegi icin
    tek bir kareye guvenmeyin: decided() bir deger dondurene kadar okumaya devam edin."""

    def __init__(self, need: int = 5, min_conf: float = 0.35, agree: float = 0.7, window: int = 15):
        self.need, self.min_conf, self.agree, self.window = need, min_conf, agree, window
        self.values: list[int] = []

    def add(self, r: BatteryReading):
        if r.value is not None and r.confidence >= self.min_conf:
            self.values.append(r.value)
            self.values = self.values[-self.window:]

    def decided(self) -> int | None:
        if len(self.values) < self.need:
            return None
        v, c = Counter(self.values).most_common(1)[0]
        return v if c >= self.need and c / len(self.values) >= self.agree else None


# ---------------------------------------------------------------------------
# Test goruntusu ureticisi
# ---------------------------------------------------------------------------
def make_display(value: int, style: str = "seg7", percent: str = "before", h: int = 70,
                 rng=None) -> np.ndarray:
    """Sentetik batarya ekrani (BGR). style: seg7 | lcd | font. percent: before | after | none"""
    rng = rng or np.random.default_rng()
    digits = str(value)
    if style == "seg7":
        ink_col = [(80, 255, 120), (40, 40, 255), (255, 200, 80), (60, 220, 255)][rng.integers(0, 4)]
        bg_col, thick, shear = (25, 30, 25), rng.uniform(0.12, 0.2), rng.choice([0.0, 0.1])
        glyphs = [draw_seg7(c, h, thick, 0.02, shear) for c in digits]
    else:
        ink_col, bg_col = ((235, 235, 235), (20, 20, 20)) if style == "font" else ((30, 40, 30), (150, 185, 160))
        glyphs = []
        for c in digits:
            im = np.zeros((h * 2, h * 2), np.uint8)
            cv2.putText(im, c, (h // 3, int(h * 1.5)), cv2.FONT_HERSHEY_DUPLEX, h / 30, 255, max(2, h // 14))
            glyphs.append(im)
    pc = np.zeros((h * 2, h * 2), np.uint8)
    cv2.putText(pc, "%", (h // 3, int(h * 1.5)), cv2.FONT_HERSHEY_SIMPLEX, h / 32, 255, max(2, h // 15))
    seq = ([pc] if percent == "before" else []) + glyphs + ([pc] if percent == "after" else [])
    crops = [crop_ink(g) for g in seq]
    crops = [cv2.resize(c, (max(1, int(c.shape[1] * h / c.shape[0])), h)) for c in crops]
    gap = h // 5
    Wd = sum(c.shape[1] for c in crops) + gap * (len(crops) + 3)
    Hd = int(h * 1.9)
    mask = np.zeros((Hd, Wd), np.uint8)
    x = gap * 2
    for c in crops:
        mask[(Hd - h) // 2 - h // 8:(Hd - h) // 2 - h // 8 + h, x:x + c.shape[1]] = c
        x += c.shape[1] + gap
    disp = np.zeros((Hd, Wd, 3), np.uint8)
    disp[:] = bg_col
    disp[mask > 127] = ink_col
    # alttaki bar gostergesi
    by = Hd - h // 4 - 6
    cv2.rectangle(disp, (gap * 2, by), (Wd - gap * 2, by + h // 5), ink_col, 2)
    cv2.rectangle(disp, (gap * 2, by), (gap * 2 + int((Wd - gap * 4) * value / 100), by + h // 5), ink_col, -1)
    return disp


def place_in_scene(disp, size=(960, 540), angle=0.0, dark=1.0, blur=0.0, noise=5.0, scale=1.0, rng=None):
    """Ekrani gurultulu bir sahneye perspektifle yerlestirir (kamera goruntusu benzetimi)."""
    rng = rng or np.random.default_rng()
    W, H = size
    bg = rng.normal(70, 20, (H // 8, W // 8, 3)).clip(0, 255).astype(np.uint8)
    scene = cv2.resize(bg, (W, H), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(scene, (W // 2 - 260, H // 2 - 170), (W // 2 + 260, H // 2 + 170), (55, 55, 60), -1)  # unite govdesi
    dh, dw = disp.shape[:2]
    s = scale * min(W * 0.45 / dw, H * 0.45 / dh)
    tw, th = dw * s, dh * s
    cx, cy = W / 2, H / 2
    k = math.sin(math.radians(angle)) * 0.25
    dst = np.float32([[cx - tw / 2, cy - th / 2 * (1 - k)], [cx + tw / 2, cy - th / 2 * (1 + k)],
                      [cx + tw / 2, cy + th / 2 * (1 + k)], [cx - tw / 2, cy + th / 2 * (1 - k)]])
    dst[:, 0] = cx + (dst[:, 0] - cx) * math.cos(math.radians(angle))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]]), dst)
    warped = cv2.warpPerspective(disp, M, (W, H))
    mask = cv2.warpPerspective(np.full((dh, dw), 255, np.uint8), M, (W, H))
    scene[mask > 0] = warped[mask > 0]
    img = scene.astype(np.float32) * dark
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img += rng.normal(0, noise, img.shape)
    return img.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="ARC'27 batarya yuzdesi okuyucu")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int)
    src.add_argument("--image")
    src.add_argument("--video")
    src.add_argument("--make-test-image", type=int, metavar="DEGER")
    ap.add_argument("--style", default="seg7", choices=["seg7", "lcd", "font"])
    ap.add_argument("--percent", default="before", choices=["before", "after", "none"])
    ap.add_argument("--out", default="batarya_test.png")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Ekran bolgesi")
    ap.add_argument("--need", type=int, default=5, help="Karar icin gereken ayni okuma sayisi")
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args(argv)

    if args.make_test_image is not None:
        img = place_in_scene(make_display(args.make_test_image, args.style, args.percent))
        cv2.imwrite(args.out, img)
        print(f"{args.out} yazildi (deger {args.make_test_image}, {args.style})")
        return 0

    t0 = time.time()
    reader = BatteryReader()
    print(f"[bilgi] siniflandirici hazir ({len(reader.clf.y)} ornek, {time.time() - t0:.1f} s)",
          file=sys.stderr)

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"Goruntu okunamadi: {args.image}")
        r = reader.read(img, args.roi)
        print(f"BATARYA: {r.value}  (okunan '{r.text}', guven {r.confidence})")
        if args.gui:
            cv2.imshow("Batarya", reader.draw(img, r)); cv2.waitKey(0)
        return 0 if r.value is not None else 1

    cap = cv2.VideoCapture(args.video if args.video else (args.camera or 0))
    if not cap.isOpened():
        sys.exit("Kamera/video acilamadi.")
    voter = BatteryVoter(need=args.need)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = reader.read(frame, args.roi)
        voter.add(r)
        if r.value is not None:
            print(f"[kare] {r.value} ('{r.text}', guven {r.confidence})", flush=True)
        v = voter.decided()
        if args.gui:
            cv2.imshow("Batarya (q: cikis)", reader.draw(frame, r))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if v is not None:
            print(f"BATARYA: {v}   (son {len(voter.values)} okumanin cogunlugu)")
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
