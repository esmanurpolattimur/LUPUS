"""
ARC'27 - Mors kodu okuma modulu
===============================

Sartname (ARC'27 7.1.3.1 Adim 5 "Decode the Morse message and send it", 20 puan):
  * Zirve alanindan (2 m yaricapli daire), YERI ACIKLANMAYAN bir isik isaretcisi
    (light beacon) gorulur.
  * Isaretci Uluslararasi Mors Kodu ile bir mesaj yayinlar.
  * Rover mesaji KENDI KAMERALARIYLA okur ve cozulmus mesaji RSCP ile gonderir.
  * Mesajin ILK KARAKTERI, mikro roverin birakilacagi lav tupunu belirtir (A / B / C).
  * Bonus (10 puan): isaretcinin zirveden gorulen kerterizi (bearing) gonderilir.

Uluslararasi Mors zamanlamasi (ITU-R M.1677-1):
  nokta (dit)            = 1 birim  ISIK ACIK
  cizgi (dah)            = 3 birim  ISIK ACIK
  harf ici bosluk        = 1 birim  ISIK KAPALI
  harfler arasi bosluk   = 3 birim  ISIK KAPALI
  kelimeler arasi bosluk = 7 birim  ISIK KAPALI
  Birim suresi sartnamede verilmedi -> kod hizi OTOMATIK tahmin eder.

Algoritma:
  1) Isaretciyi bul: ilk birkac saniyede piksel bazinda zamansal degisim
     (yanip sonen nokta) haritasi cikarilir; sabit isiklar/gunes elenir.
  2) Takip: her karede isaretci bolgesindeki parlaklik + zaman damgasi.
  3) Esikleme: parlaklik gecmisinin iki kumeye (acik/kapali) ayrilmasi + histerezis.
  4) Acik/kapali surelerinden birim suresi tahmini (1-3-7 oranlari, en kucuk kareler).
  5) Nokta/cizgi ve bosluklarin siniflandirilmasi -> metin.
  6) Isaretci mesaji tekrarliyorsa tekrarlar arasinda cogunluk oylamasi.
  7) Bearing = rover yonu (IMU/pusula) + isaretcinin goruntudeki aci kaymasi.

Kullanim:
  python morse_reader.py --camera 0
  python morse_reader.py --video beacon.mp4
  python morse_reader.py --camera 0 --heading 87.5 --hfov 70     # bonus bearing
  python morse_reader.py --camera 0 --exposure -6                 # sabit pozlama
  python morse_reader.py --make-test-video "A LUPUS" --out test.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Uluslararasi Mors alfabesi (ITU)
# ---------------------------------------------------------------------------
MORSE_TABLE: dict[str, str] = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
    ".-.-.-": ".", "--..--": ",", "..--..": "?", ".----.": "'", "-.-.--": "!",
    "-..-.": "/", "-.--.": "(", "-.--.-": ")", ".-...": "&", "---...": ":",
    "-.-.-.": ";", "-...-": "=", ".-.-.": "+", "-....-": "-", "..--.-": "_",
    ".-..-.": '"', "...-..-": "$", ".--.-.": "@",
}
TEXT_TO_MORSE = {v: k for k, v in MORSE_TABLE.items()}
UNKNOWN = "#"


def encode(text: str) -> str:
    """'SOS' -> '... --- ...' (kelimeler ' / ' ile ayrilir). Test ve kontrol icin."""
    return " / ".join(" ".join(TEXT_TO_MORSE[c] for c in w if c in TEXT_TO_MORSE)
                      for w in text.upper().split())


def decode_symbols(symbols: str) -> str:
    """'... --- ... / .-' -> 'SOS A'"""
    words = []
    for w in symbols.strip().split("/"):
        words.append("".join(MORSE_TABLE.get(c, UNKNOWN) for c in w.split()))
    return " ".join(words)


# ---------------------------------------------------------------------------
# Zamanlama -> metin
# ---------------------------------------------------------------------------
@dataclass
class Run:
    on: bool
    duration: float
    t_start: float


@dataclass
class DecodeResult:
    text: str                       # en guvenilir mesaj
    raw_text: str                   # tum kaydin ham cozumu
    symbols: str                    # nokta/cizgi dizisi
    unit_s: float                   # tahmini birim suresi
    wpm: float                      # PARIS standardina gore kelime/dakika
    messages: list = field(default_factory=list)   # tekrar eden tam mesajlar
    confidence: float = 0.0         # 0..1 (tekrar uyumu + zamanlama uyumu)
    lava_tube: str | None = None    # ilk karakter (A/B/C beklenir)


def samples_to_runs(times, states) -> list[Run]:
    """Ornek dizisini (zaman, acik/kapali) ardisik sure parcalarina cevirir.
    Kare zamani gecis aninin ortasi kabul edilir."""
    runs: list[Run] = []
    if len(times) < 2:
        return runs
    start = times[0]
    cur = bool(states[0])
    for i in range(1, len(times)):
        s = bool(states[i])
        if s != cur:
            edge = (times[i - 1] + times[i]) / 2
            runs.append(Run(cur, edge - start, start))
            start, cur = edge, s
    runs.append(Run(cur, times[-1] - start, start))
    return runs


def merge_glitches(runs: list[Run], min_dur: float) -> list[Run]:
    """min_dur'dan kisa parcaciklari (gurultu, titreme) komsulariyla birlestirir."""
    runs = [Run(r.on, r.duration, r.t_start) for r in runs]
    changed = True
    while changed and len(runs) > 2:
        changed = False
        for i in range(1, len(runs) - 1):
            if runs[i].duration < min_dur:
                a, b, c = runs[i - 1], runs[i], runs[i + 1]
                merged = Run(a.on, a.duration + b.duration + c.duration, a.t_start)
                runs[i - 1:i + 2] = [merged]
                changed = True
                break
    return runs


def _two_means_1d(x: np.ndarray, iters: int = 30):
    """1B iki kume (log olcekte). (kucuk_merkez, buyuk_merkez, etiketler) dondurur."""
    lx = np.log(x)
    c0, c1 = lx.min(), lx.max()
    lab = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        lab = (np.abs(lx - c1) < np.abs(lx - c0)).astype(int)
        if lab.all() or not lab.any():
            break
        n0, n1 = lx[lab == 0].mean(), lx[lab == 1].mean()
        if n0 == c0 and n1 == c1:
            break
        c0, c1 = n0, n1
    return math.exp(c0), math.exp(c1), lab


def estimate_unit(runs: list[Run]) -> float:
    """Birim suresini tahmin eder. Acik sureler {1,3}, kapali sureler {1,3,7} birimdir.
    Tek tip sembol (orn. sadece 'E' / 'T') durumu kapali bosluklarla cozulur."""
    inner = runs[1:-1] if len(runs) > 2 else runs   # bastaki/sondaki yarim parcalar guvenilmez
    on = np.array([r.duration for r in inner if r.on and r.duration > 0])
    off = np.array([r.duration for r in inner if not r.on and r.duration > 0])
    if len(on) == 0:
        raise ValueError("Hic isik darbesi bulunamadi.")

    lo, hi, _ = _two_means_1d(on)
    if hi / lo > 2.0:                       # hem nokta hem cizgi var
        unit = lo
    else:                                   # tek tip darbe: nokta mi cizgi mi?
        p = float(np.median(on))
        if len(off):
            gap = float(np.min(off)) if len(off) < 3 else float(np.percentile(off, 20))
            # Harf ici bosluk = 1 birim. Darbe ~3 bosluk ise cizgi.
            unit = p / 3 if p / gap > 2.0 else p
        else:
            unit = p
    # En kucuk kareler ile iyilestir: d_i ~ k_i * unit
    ks, ds = [], []
    for d in on:
        ks.append(1 if d < 2 * unit else 3); ds.append(d)
    for d in off:
        k = 1 if d < 2 * unit else (3 if d < 5 * unit else 7)
        if d < 9 * unit:                    # mesaj tekrari arasindaki uzun bosluklari katma
            ks.append(k); ds.append(d)
    ks, ds = np.array(ks, float), np.array(ds, float)
    return float((ks * ds).sum() / (ks * ks).sum())


def timing_fit(runs: list[Run], unit: float) -> float:
    """Surelerin ideal 1/3/7 katlarina ne kadar uydugu (1 = mukemmel)."""
    errs = []
    for r in runs[1:-1]:
        u = r.duration / unit
        targets = (1, 3) if r.on else (1, 3, 7)
        if not r.on and u > 9:
            continue
        errs.append(min(abs(u - t) / t for t in targets))
    return float(max(0.0, 1.0 - np.mean(errs))) if errs else 0.0


def runs_to_symbols(runs: list[Run], unit: float, message_gap_units: float = 10.0) -> list[str]:
    """Parcalari sembol dizisine cevirir. Cok uzun bosluk ('||') = mesaj tekrari siniri."""
    out: list[str] = []
    for r in runs:
        u = r.duration / unit
        if r.on:
            out.append("." if u < 2.0 else "-")
        else:
            if u < 2.0:
                continue                  # harf ici
            elif u < 5.0:
                out.append(" ")           # harf arasi
            elif u < message_gap_units:
                out.append(" / ")         # kelime arasi
            else:
                out.append(" || ")        # mesaj tekrari
    return out


def _vote(messages: list[str]) -> tuple[str, float]:
    """Ayni uzunluktaki tekrarlar icin karakter bazli, aksi halde tam metin cogunluk oyu."""
    if not messages:
        return "", 0.0
    best, cnt = Counter(messages).most_common(1)[0]
    same_len = [m for m in messages if len(m) == len(best)]
    if len(same_len) >= 3:
        best = "".join(Counter(chars).most_common(1)[0][0] for chars in zip(*same_len))
    agree = sum(m == best for m in messages) / len(messages)
    return best, agree


def find_period(text: str) -> str | None:
    """Mesaj kelime boslugu ile tekrar ediyorsa ('LUPUS A LUPUS A LU') tekrar birimini bulur."""
    words = text.split()
    for p in range(1, len(words) // 2 + 1):
        if all(words[i] == words[i + p] for i in range(len(words) - p)
               if UNKNOWN not in words[i] + words[i + p]):
            if len(words) >= 2 * p:
                return " ".join(words[:p])
    return None


def decode_runs(runs: list[Run], message_gap_units: float = 10.0,
                glitch_frac: float = 0.35) -> DecodeResult:
    if len([r for r in runs if r.on]) == 0:
        raise ValueError("Isik darbesi yok.")
    # 1. tur: kaba birim ile gurultu temizle, sonra birimi tekrar hesapla
    unit = estimate_unit(runs)
    runs = merge_glitches(runs, glitch_frac * unit)
    unit = estimate_unit(runs)

    symbols = "".join(runs_to_symbols(runs, unit, message_gap_units))
    # Bastaki/sondaki kapali bosluklari temizle
    symbols = symbols.strip(" /|")
    chunks = [c.strip(" /") for c in symbols.split("||")]
    decoded = [decode_symbols(c) for c in chunks if c]
    raw = " || ".join(decoded)

    # Kayit isaretciyi mesajin ortasindan yakalayabilir -> ilk/son parca eksik olabilir.
    # Iki tarafi da uzun boslukla cevrili parcalar "tam mesaj" sayilir.
    starts_mid = runs[0].on or runs[0].duration / unit < message_gap_units
    ends_mid = runs[-1].on or runs[-1].duration / unit < message_gap_units
    complete = decoded[:]
    if len(complete) > 1 and starts_mid:
        complete = complete[1:]
    if len(complete) > 1 and ends_mid:
        complete = complete[:-1]

    if len(complete) >= 2:
        text, agree = _vote(complete)
    else:
        text = complete[0] if complete else ""
        per = find_period(text)
        agree = 0.5
        if per:
            text, agree = per, 0.8

    fit = timing_fit(runs, unit)
    conf = round(0.5 * agree + 0.5 * fit, 3)
    if UNKNOWN in text:
        conf = round(conf * 0.5, 3)
    first = next((c for c in text if c.isalnum()), None)
    return DecodeResult(text=text, raw_text=raw, symbols=symbols, unit_s=round(unit, 4),
                        wpm=round(1.2 / unit, 1), messages=complete, confidence=conf,
                        lava_tube=first)


def decode_samples(times, states, **kw) -> DecodeResult:
    return decode_runs(samples_to_runs(list(times), list(states)), **kw)


# ---------------------------------------------------------------------------
# Parlaklik -> acik/kapali (adaptif esik + histerezis)
# ---------------------------------------------------------------------------
class Binarizer:
    def __init__(self, window: int = 600, hysteresis: float = 0.15, min_contrast: float = 12.0):
        self.hist: list[float] = []
        self.window = window
        self.hyst = hysteresis
        self.min_contrast = min_contrast
        self.state = False

    def levels(self):
        h = np.array(self.hist[-self.window:])
        if len(h) < 5:
            return None
        lo, hi, _ = _two_means_1d(h + 1.0)
        return lo - 1.0, hi - 1.0

    def update(self, v: float) -> bool:
        self.hist.append(v)
        lv = self.levels()
        if lv is None or lv[1] - lv[0] < self.min_contrast:
            return self.state
        lo, hi = lv
        mid, band = (lo + hi) / 2, (hi - lo) * self.hyst
        if self.state and v < mid - band:
            self.state = False
        elif not self.state and v > mid + band:
            self.state = True
        return self.state

    @staticmethod
    def offline(values) -> np.ndarray:
        """Kayit tamamken: tum veri ile esik (canli moddan daha kararli)."""
        v = np.asarray(values, float)
        lo, hi, _ = _two_means_1d(v - v.min() + 1.0)
        lo, hi = lo - 1 + v.min(), hi - 1 + v.min()
        mid, band = (lo + hi) / 2, (hi - lo) * 0.15
        out, s = np.zeros(len(v), bool), False
        for i, x in enumerate(v):
            if s and x < mid - band:
                s = False
            elif not s and x > mid + band:
                s = True
            out[i] = s
        return out


# ---------------------------------------------------------------------------
# Kamera: isaretciyi bul + takip et
# ---------------------------------------------------------------------------
class BeaconLocator:
    """Yanip sonen isik kaynagini zamansal degisim haritasi ile bulur.
    Sabit lambalar, gunes, parlak kayalar degismedigi icin elenir."""

    def __init__(self, scale: float = 0.25, channel: str = "gray"):
        self.scale = scale
        self.channel = channel
        self.frames: list[np.ndarray] = []

    def to_gray(self, frame):
        import cv2
        if frame.ndim == 2:
            return frame
        if self.channel == "gray":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.channel == "v":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
        return frame[:, :, {"b": 0, "g": 1, "r": 2}[self.channel]]

    def add(self, frame):
        import cv2
        g = self.to_gray(frame)
        small = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.frames.append(small.astype(np.float32))

    def locate(self, frame_shape):
        """(x, y, r) tam cozunurlukte isaretci merkezi ve takip yaricapi, ya da None."""
        import cv2
        if len(self.frames) < 10:
            return None
        stack = np.stack(self.frames)
        var = stack.max(0) - stack.min(0)                     # zamansal degisim
        var = cv2.GaussianBlur(var, (5, 5), 0)
        _, peak, _, (px, py) = cv2.minMaxLoc(var)
        if peak < 15:                                         # anlamli yanip sonme yok
            return None
        mask = (var > 0.4 * peak).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        comp = lab[py, px]
        w, h = stats[comp, cv2.CC_STAT_WIDTH], stats[comp, cv2.CC_STAT_HEIGHT]
        r = int(max(w, h) / self.scale / 2) + 6
        x = int(round(px / self.scale)); y = int(round(py / self.scale))
        return x, y, max(r, 6)


class BeaconTracker:
    """Isaretci bolgesindeki parlakligi olcer (en parlak %10 piksel ortalamasi:
    uzaktaki kucuk isaretci icin ortalamadan cok daha duyarli)."""

    def __init__(self, x: int, y: int, r: int, channel: str = "gray"):
        self.x, self.y, self.r = x, y, r
        self.loc = BeaconLocator(channel=channel)

    def measure(self, frame) -> float:
        g = self.loc.to_gray(frame)
        h, w = g.shape[:2]
        x0, x1 = max(0, self.x - self.r), min(w, self.x + self.r + 1)
        y0, y1 = max(0, self.y - self.r), min(h, self.y + self.r + 1)
        roi = g[y0:y1, x0:x1].ravel()
        if roi.size == 0:
            return 0.0
        k = max(1, roi.size // 10)
        return float(np.partition(roi, -k)[-k:].mean())


def beacon_bearing(x_px: float, frame_w: int, heading_deg: float | None, hfov_deg: float,
                   camera_matrix=None) -> tuple[float, float | None]:
    """Goruntu ekseninden aci kaymasi ve (heading verilmisse) mutlak kerteriz.
    Kerteriz: kuzeyden saat yonunde 0-360 derece. Kamera rover'in onune bakiyor varsayilir;
    farkli monte edilmisse kamera yaw ofsetini heading'e ekleyin."""
    if camera_matrix is not None:
        fx, cx = camera_matrix[0, 0], camera_matrix[0, 2]
    else:
        fx = (frame_w / 2) / math.tan(math.radians(hfov_deg) / 2)
        cx = frame_w / 2
    offset = math.degrees(math.atan2(x_px - cx, fx))
    if heading_deg is None:
        return offset, None
    return offset, (heading_deg + offset) % 360.0


# ---------------------------------------------------------------------------
# Test videosu ureticisi (kamera olmadan deneme icin)
# ---------------------------------------------------------------------------
def make_test_video(text: str, path: str, unit_s: float = 0.15, fps: float = 30.0,
                    repeats: int = 3, size=(640, 480), beacon=(470, 180), radius: int = 4,
                    noise: float = 6.0, jitter: float = 0.1, seed: int = 0):
    """Gurultulu sahne + kucuk yanip sonen nokta + sabit parlak 'gunes' iceren video yazar."""
    import cv2
    rng = np.random.default_rng(seed)
    # Zaman cizelgesi (acik/kapali, birim)
    seq: list[tuple[bool, float]] = [(False, 5)]   # basta 5 birim karanlik
    for _ in range(repeats):
        for wi, word in enumerate(text.upper().split()):
            if wi:
                seq.append((False, 7))
            for ci, ch in enumerate(word):
                if ci:
                    seq.append((False, 3))
                for si, s in enumerate(TEXT_TO_MORSE[ch]):
                    if si:
                        seq.append((False, 1))
                    seq.append((True, 1 if s == "." else 3))
        seq.append((False, 14))                        # mesaj tekrari arasi
    # Elle tutulan manipulator gibi zamanlama titremesi
    edges, t = [], 0.0
    for on, u in seq:
        d = u * unit_s * (1 + rng.uniform(-jitter, jitter))
        edges.append((t, t + d, on)); t += d
    n = int(t * fps)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    bg = (rng.normal(70, 25, (size[1], size[0], 3))).clip(0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (15, 15), 0)
    cv2.circle(bg, (120, 90), 25, (255, 255, 255), -1)  # sabit parlak kaynak (elenmeli)
    j = 0
    for i in range(n):
        ft = i / fps
        while j < len(edges) - 1 and ft >= edges[j][1]:
            j += 1
        img = bg.copy()
        if edges[j][2]:
            cv2.circle(img, beacon, radius, (200, 230, 255), -1)
        img = (img.astype(np.float32) + rng.normal(0, noise, img.shape)).clip(0, 255)
        vw.write(img.astype(np.uint8))
    vw.release()
    return t


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_capture(args) -> int:
    import cv2
    src = args.video if args.video else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit("Kamera/video acilamadi.")
    is_file = args.video is not None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 60)
        if args.exposure is not None:
            # Otomatik pozlama yanip sonmeyi bastirir -> sabitleyin
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # V4L2 'manual'; Windows DSHOW'da da gecerli
            cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)

    K = None
    if args.calib:
        K = np.load(args.calib)["camera_matrix"]

    locator = BeaconLocator(channel=args.channel)
    tracker: BeaconTracker | None = None
    times, values = [], []
    t_start = time.monotonic()
    idx = 0
    status = "Isaretci araniyor..."
    last_decode = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps if is_file else time.monotonic() - t_start
        idx += 1

        if tracker is None:
            if args.roi:
                x, y, r = args.roi
                tracker = BeaconTracker(x, y, r, args.channel)
            else:
                locator.add(frame)
                if t >= args.search_time:
                    loc = locator.locate(frame.shape)
                    if loc:
                        tracker = BeaconTracker(*loc, channel=args.channel)
                        off, brg = beacon_bearing(loc[0], frame.shape[1], args.heading, args.hfov, K)
                        msg = f"[isaretci] piksel=({loc[0]},{loc[1]}) r={loc[2]} " \
                              f"aci_kaymasi={off:+.2f} derece"
                        if brg is not None:
                            msg += f"  KERTERIZ={brg:.1f} derece"
                        print(msg, flush=True)
                        if is_file:     # dosyada arama sirasindaki kareleri de kullan
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); idx = 0
                            continue
                    else:
                        locator.frames = locator.frames[-int(fps * 2):]  # aramaya devam
        else:
            times.append(t)
            values.append(tracker.measure(frame))
            if not is_file and len(times) % int(fps * 2) == 0 and len(times) > fps * 4:
                try:
                    res = decode_samples(times, Binarizer.offline(values),
                                         message_gap_units=args.msg_gap)
                    if res.text != last_decode:
                        last_decode = res.text
                        print(f"[ara sonuc] {res.text!r}  guven={res.confidence} "
                              f"birim={res.unit_s * 1000:.0f}ms tekrar={len(res.messages)}",
                              flush=True)
                    if len(res.messages) >= args.need_repeats and res.confidence > 0.8:
                        break
                except ValueError:
                    pass
            if not is_file and t > args.max_time:
                break

        if args.gui:
            vis = frame.copy()
            if tracker:
                on = bool(Binarizer.offline(values[-300:])[-1]) if len(values) > 5 else False
                cv2.circle(vis, (tracker.x, tracker.y), tracker.r + 4,
                           (0, 255, 0) if on else (0, 0, 255), 2)
                status = f"Okunuyor: {last_decode or ''}"
            cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Mors (q: bitir)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if args.gui:
        cv2.destroyAllWindows()

    if tracker is None:
        print("Yanip sonen isaretci bulunamadi. --roi x y r ile elle verin.")
        return 1
    if len(times) < 10:
        print("Yeterli veri yok.")
        return 1
    if args.dump:
        np.savetxt(args.dump, np.c_[times, values], delimiter=",", header="t,brightness",
                   comments="")
    res = decode_samples(times, Binarizer.offline(values), message_gap_units=args.msg_gap)
    print_result(res, fps, args)
    return 0


def print_result(res: DecodeResult, fps: float, args=None):
    print("=" * 60)
    print(f"MESAJ        : {res.text}")
    print(f"LAV TUPU     : {res.lava_tube}")
    print(f"Guven        : {res.confidence}")
    print(f"Birim / hiz  : {res.unit_s * 1000:.0f} ms  (~{res.wpm} WPM)")
    print(f"Tam tekrarlar: {res.messages}")
    print(f"Ham          : {res.raw_text}")
    print(f"Semboller    : {res.symbols}")
    if fps and res.unit_s * fps < 3:
        print(f"[uyari] Birim basina sadece {res.unit_s * fps:.1f} kare var; FPS'i artirin.")
    print("=" * 60)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ARC'27 Mors isaretci okuyucu")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=None)
    src.add_argument("--video")
    src.add_argument("--csv", help="'t,brightness' sutunlu kayit dosyasini coz")
    src.add_argument("--symbols", help="Elle sembol coz: '.- / -...'")
    src.add_argument("--make-test-video", metavar="METIN")
    ap.add_argument("--out", default="morse_test.mp4")
    ap.add_argument("--unit", type=float, default=0.15, help="Test videosu birim suresi (s)")
    ap.add_argument("--channel", default="gray", choices=["gray", "v", "r", "g", "b"],
                    help="Renkli isaretci icin kanal (kirmizi LED -> r)")
    ap.add_argument("--roi", type=int, nargs=3, metavar=("X", "Y", "R"),
                    help="Isaretci konumunu elle ver (otomatik arama yerine)")
    ap.add_argument("--search-time", type=float, default=4.0, help="Arama suresi (s)")
    ap.add_argument("--max-time", type=float, default=120.0, help="Canli kayit ust siniri (s)")
    ap.add_argument("--need-repeats", type=int, default=2, help="Bitirmek icin gereken tam tekrar")
    ap.add_argument("--msg-gap", type=float, default=10.0, help="Mesaj tekrar boslugu (birim)")
    ap.add_argument("--heading", type=float, help="Rover yonu (derece, kuzey=0) -> bonus kerteriz")
    ap.add_argument("--hfov", type=float, default=70.0, help="Kamera yatay gorus acisi (derece)")
    ap.add_argument("--calib", help="camera_matrix iceren .npz")
    ap.add_argument("--exposure", type=float, help="Sabit pozlama degeri (kameraya ozgu)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--gui", action="store_true", help="Pencere goster")
    ap.add_argument("--dump", help="Parlaklik kaydini CSV olarak kaydet")
    args = ap.parse_args(argv)

    if args.symbols:
        print(decode_symbols(args.symbols)); return 0
    if args.make_test_video:
        dur = make_test_video(args.make_test_video, args.out, unit_s=args.unit)
        print(f"{args.out} yazildi ({dur:.1f} s). Morse: {encode(args.make_test_video)}"); return 0
    if args.csv:
        d = np.loadtxt(args.csv, delimiter=",", skiprows=1)
        res = decode_samples(d[:, 0], Binarizer.offline(d[:, 1]), message_gap_units=args.msg_gap)
        print_result(res, 1 / np.median(np.diff(d[:, 0])) if len(d) > 1 else 0); return 0
    if args.camera is None and args.video is None:
        args.camera = 0
    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())
