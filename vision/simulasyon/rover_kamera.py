"""LUPUS - ARC'27 Otonom Gorev: rover kamerasindan temsili simulasyon videosu.
ArUco tespitleri ve Mors cozumu depodaki gercek kodla (aruco_reader / morse_reader) yapilir.
Saha yerlesimi ve mesafeler temsilidir (sartnamede verilmiyor).

Kullanim:  python rover_kamera.py cikti.mp4      (Pillow ve ffmpeg gerekir: pip install pillow imageio-ffmpeg)"""
import math, sys, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aruco_reader as AR
import morse_reader as MR
import battery_reader as BR

W, H, FPS = 1280, 720, 30
HFOV = 70.0
FX = (W / 2) / math.tan(math.radians(HFOV / 2))
K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]], float)
PITCH = math.radians(6)
NEAR = 0.15
def _font(*names):
    """Linux (DejaVu), Windows ve macOS'ta bulunan ilk yazi tipini secer."""
    dirs = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts",
            "/System/Library/Fonts/Supplemental"]
    for n in names:
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(f"Yazi tipi bulunamadi: {names}")

FONT = _font("DejaVuSans.ttf", "arial.ttf", "Arial.ttf")
FONTB = _font("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf")
FONTM = _font("DejaVuSansMono.ttf", "consola.ttf", "Courier New.ttf")
F = {s: ImageFont.truetype(FONT, s) for s in (14, 16, 18, 22)}
FB = {s: ImageFont.truetype(FONTB, s) for s in (14, 16, 18, 22, 28, 40)}
FM = {s: ImageFont.truetype(FONTM, s) for s in (14, 16, 20)}
LAT0, LON0 = 41.100276, 29.020975
rng = np.random.default_rng(3)

# ------------------------------------------------------------------ terrain
HILL = (6.0, 29.0)
def terrain(x, y):
    r = math.hypot(x - HILL[0], y - HILL[1])
    if r < 1.5: return 3.0
    if r < 6.0: return 3.0 * (6.0 - r) / 4.5
    return 0.0

# ------------------------------------------------------------------ camera
class Cam:
    def __init__(s, x, y, th, h, pitch=PITCH):
        s.x, s.y, s.th, s.h, s.pitch = x, y, th, h, pitch
        s.sn, s.cs = math.sin(th), math.cos(th)
        s.cp, s.sp = math.cos(pitch), math.sin(pitch)
    def to_cam(s, P):
        P = np.asarray(P, float).reshape(-1, 3)
        dx, dy, dz = P[:, 0] - s.x, P[:, 1] - s.y, P[:, 2] - s.h
        f = dx * s.sn + dy * s.cs
        r = dx * s.cs - dy * s.sn
        depth = f * s.cp - dz * s.sp
        up = f * s.sp + dz * s.cp
        return np.stack([r, up, depth], 1)
    @staticmethod
    def proj(C):
        return np.stack([W / 2 + FX * C[:, 0] / C[:, 2], H / 2 - FX * C[:, 1] / C[:, 2]], 1)

def clip_near(C):
    out = []
    n = len(C)
    for i in range(n):
        a, b = C[i], C[(i + 1) % n]
        ia, ib = a[2] >= NEAR, b[2] >= NEAR
        if ia: out.append(a)
        if ia != ib:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else None

# ------------------------------------------------------------------ textures
def marker_tex(mid):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    m = cv2.aruco.generateImageMarker(d, mid, 200)
    m = cv2.copyMakeBorder(m, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

def text_tex(txt, w, h, bg=(30, 30, 30), fg=(240, 240, 240), font=None, size=None):
    im = Image.new("RGB", (w, h), bg[::-1])
    d = ImageDraw.Draw(im)
    fnt = ImageFont.truetype(font or FONTB, size or int(h * 0.7))
    bb = d.textbbox((0, 0), txt, font=fnt)
    d.text(((w - bb[2]) / 2 - bb[0] / 2, (h - bb[3]) / 2 - bb[1] / 2), txt, font=fnt, fill=fg[::-1])
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def battery_tex():
    im = np.full((160, 240, 3), (40, 40, 40), np.uint8)
    cv2.rectangle(im, (8, 8), (232, 152), (90, 90, 90), 3)
    t = text_tex("%73", 200, 90, (20, 30, 20), (80, 255, 120), FONTM, 70)
    im[20:110, 20:220] = t
    cv2.rectangle(im, (30, 120), (210, 140), (80, 255, 120), 2)
    cv2.rectangle(im, (32, 122), (32 + int(176 * .73), 138), (80, 255, 120), -1)
    return im

TEX = {k: marker_tex(k) for k in (297, 101, 102, 103)}
TEX["bat"] = battery_tex()
for L in "ABC":
    TEX["sign" + L] = text_tex(L, 120, 120, (230, 230, 230), (20, 20, 20))

# ------------------------------------------------------------------ world
faces = []      # (pts Nx3, color BGR, tag)
quads = []      # (pts 4x3 [tl,tr,br,bl], texkey, tag)

def box(x0, x1, y0, y1, z0, z1, col, tag="", skip=()):
    shade = {"n": .85, "s": 1.0, "e": .75, "w": .9, "t": 1.1}
    c = lambda k: tuple(min(255, int(v * shade[k])) for v in col)
    if "s" not in skip: faces.append((np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]), c("s"), tag))
    if "n" not in skip: faces.append((np.array([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]), c("n"), tag))
    if "w" not in skip: faces.append((np.array([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]), c("w"), tag))
    if "e" not in skip: faces.append((np.array([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]), c("e"), tag))
    if "t" not in skip: faces.append((np.array([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]), c("t"), tag))

def vquad_y(xc, y, zc, w, h, key, tag=""):          # plane y=const, normal +y (viewer from north)
    quads.append((np.array([[xc + w / 2, y, zc + h / 2], [xc - w / 2, y, zc + h / 2],
                            [xc - w / 2, y, zc - h / 2], [xc + w / 2, y, zc - h / 2]]), key, tag))

def vquad_x(x, yc, zc, w, h, key, tag=""):          # plane x=const, normal -x (viewer from west)
    quads.append((np.array([[x, yc + w / 2, zc + h / 2], [x, yc - w / 2, zc + h / 2],
                            [x, yc - w / 2, zc - h / 2], [x, yc + w / 2, zc - h / 2]]), key, tag))

# Hava kilidi: x -2..2, y -2..2, on yuz y=2 (kapi x -0.8..0.8, z<2)
AL = (120, 125, 135)
box(-2, 2, -2, 2, 0, 2.6, AL, "airlock", skip=("n",))
faces.append((np.array([[-2, 2, 0], [-0.8, 2, 0], [-0.8, 2, 2.6], [-2, 2, 2.6]]), (150, 155, 165), "airlock"))
faces.append((np.array([[0.8, 2, 0], [2, 2, 0], [2, 2, 2.6], [0.8, 2, 2.6]]), (150, 155, 165), "airlock"))
faces.append((np.array([[-0.8, 2, 2.0], [0.8, 2, 2.0], [0.8, 2, 2.6], [-0.8, 2, 2.6]]), (150, 155, 165), "airlock"))
faces.append((np.array([[-2, 2.02, 2.2], [2, 2.02, 2.2], [2, 2.02, 2.35], [-2, 2.02, 2.35]]), (40, 160, 230), "airlock"))
vquad_y(-1.3, 2.02, 0.9, 0.28, 0.28, 297)
vquad_y(1.3, 2.02, 0.9, 0.28, 0.28, 297)
# Mikro rover yuvasi + mikro rover
box(3.7, 4.3, 2.7, 3.3, 0, 0.35, (150, 150, 150), "dock")
box(3.8, 4.2, 2.8, 3.2, 0.35, 0.6, (170, 120, 20), "micro")
# Krater kayalari
ROCKS = [(-7.0, 13.0), (-4.5, 15.5), (-6.5, 16.8)]
MAG_ROCK = ROCKS[1]
for (x, y) in ROCKS:
    nS = 7; rr = [0.38 + 0.08 * math.sin(3 * i + x) for i in range(nS)]
    bot = [[x + rr[i] * math.cos(2 * math.pi * i / nS), y + rr[i] * math.sin(2 * math.pi * i / nS), 0] for i in range(nS)]
    tp = [[x + .55 * rr[i] * math.cos(2 * math.pi * i / nS + .3), y + .55 * rr[i] * math.sin(2 * math.pi * i / nS + .3), .42] for i in range(nS)]
    for i in range(nS):
        j = (i + 1) % nS
        lum = 0.65 + 0.35 * max(0, math.cos(2 * math.pi * (i + .5) / nS + 2.2))
        faces.append((np.array([bot[i], bot[j], tp[j], tp[i]]), tuple(int(v * lum) for v in (100, 104, 112)), "rock"))
    faces.append((np.array(tp), (125, 128, 135), "rock"))
# Lav tupu duvari: x=16, y 3..17
WALL = (85, 105, 125)
ENTR = {"A": 14.0, "B": 10.0, "C": 6.0}
ys = [3.0]
for L in ("C", "B", "A"):
    yc = ENTR[L]
    ys += [yc - 0.7, yc + 0.7]
ys.append(17.0)
for i in range(0, len(ys), 2):
    faces.append((np.array([[16, ys[i], 0], [16, ys[i + 1], 0], [16, ys[i + 1], 2.8], [16, ys[i], 2.8]]), WALL, "wall"))
for L, yc in ENTR.items():
    faces.append((np.array([[16, yc - .7, 1.6], [16, yc + .7, 1.6], [16, yc + .7, 2.8], [16, yc - .7, 2.8]]), WALL, "wall"))
    faces.append((np.array([[16.01, yc - .7, 0], [16.01, yc + .7, 0], [16.01, yc + .7, 1.6], [16.01, yc - .7, 1.6]]), (18, 18, 22), "hole" + L))
    vquad_x(15.98, yc - 1.0, 0.9, 0.28, 0.28, {"A": 101, "B": 102, "C": 103}[L])
    vquad_x(15.98, yc + 1.0, 0.9, 0.28, 0.28, {"A": 101, "B": 102, "C": 103}[L])
    vquad_x(15.98, yc, 2.1, 0.45, 0.45, "sign" + L)
faces.append((np.array([[16, 3, 0], [17.5, 2, 0], [17.5, 2, 2.8], [16, 3, 2.8]]), tuple(int(v * .8) for v in WALL), "wall"))
faces.append((np.array([[16, 17, 0], [17.5, 18, 0], [17.5, 18, 2.8], [16, 17, 2.8]]), tuple(int(v * .8) for v in WALL), "wall"))
# B tupu ici (x 16..24.2)
TUBE = (60, 70, 82)
for x0 in np.arange(16.0, 24.2, 0.8):
    x1 = min(x0 + 0.8, 24.2)
    k = 0.75 + 0.25 * ((int(x0 / 0.8)) % 2)
    c = tuple(int(v * k) for v in TUBE)
    faces.append((np.array([[x0, 10.7, 0], [x1, 10.7, 0], [x1, 10.7, 1.6], [x0, 10.7, 1.6]]), c, "tube"))
    faces.append((np.array([[x0, 9.3, 0], [x1, 9.3, 0], [x1, 9.3, 1.6], [x0, 9.3, 1.6]]), c, "tube"))
    faces.append((np.array([[x0, 9.3, 1.6], [x1, 9.3, 1.6], [x1, 10.7, 1.6], [x0, 10.7, 1.6]]), tuple(int(v * .7) for v in c), "tube"))
    faces.append((np.array([[x0, 9.3, 0.001], [x1, 9.3, 0.001], [x1, 10.7, 0.001], [x0, 10.7, 0.001]]), tuple(int(v * 1.25) for v in c), "tubefloor"))
faces.append((np.array([[24.2, 9.3, 0], [24.2, 10.7, 0], [24.2, 10.7, 1.6], [24.2, 9.3, 1.6]]), (70, 72, 78), "tube"))
quads.append((np.array([[24.18, 10.3, 0.75], [24.18, 9.7, 0.75], [24.18, 9.7, 0.35], [24.18, 10.3, 0.35]]), "bat", "tube"))
# Tepe (koni mesh)
hill_tris = []
N = 28
for i in range(N):
    a0, a1 = 2 * math.pi * i / N, 2 * math.pi * (i + 1) / N
    p = lambda r, a, z: [HILL[0] + r * math.cos(a), HILL[1] + r * math.sin(a), z]
    q = np.array([p(6, a0, 0), p(6, a1, 0), p(1.5, a1, 3), p(1.5, a0, 3)])
    nrm = np.cross(q[1] - q[0], q[3] - q[0]); nrm /= np.linalg.norm(nrm)
    lum = 0.6 + 0.4 * max(0, np.dot(nrm, np.array([-.5, -.6, .62])))
    hill_tris.append((q, tuple(int(v * lum) for v in (150, 152, 158)), "hill"))
top = np.array([[HILL[0] + 1.5 * math.cos(2 * math.pi * i / N), HILL[1] + 1.5 * math.sin(2 * math.pi * i / N), 3.0] for i in range(N)])
hill_tris.append((top, (165, 168, 172), "hilltop"))
ring = np.array([[HILL[0] + 2 * math.cos(2 * math.pi * i / 40), HILL[1] + 2 * math.sin(2 * math.pi * i / 40), 3.01] for i in range(40)])
faces.extend(hill_tris)
# Isik isaretcisi
BEACON = (22.0, 40.0, 1.6)
faces.append((np.array([[21.95, 40, 0], [22.05, 40, 0], [22.05, 40, 1.5], [21.95, 40, 1.5]]), (60, 60, 60), "pole"))
# Krater (zemin poligonlari)
CRATER = (-6.0, 14.5, 5.0)
crater_poly = np.array([[CRATER[0] + CRATER[2] * math.cos(a), CRATER[1] + CRATER[2] * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
crater_in = np.array([[CRATER[0] + (CRATER[2] - .6) * math.cos(a), CRATER[1] + (CRATER[2] - .6) * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
# Zemin taslari
peb = []
while len(peb) < 2600:
    x, y = rng.uniform(-14, 30), rng.uniform(-6, 46)
    if -2.2 < x < 2.2 and -2.2 < y < 2.2: continue
    if x > 15.9 and 2 < y < 18: continue
    peb.append((x, y, terrain(x, y), rng.uniform(.03, .12), rng.uniform(.55, 1.0)))
peb = np.array(peb)
stars = np.array([(rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.6), rng.uniform(80, 255)) for _ in range(260)])

# ------------------------------------------------------------------ Morse beacon schedule
MORSE_MSG = "B2"
UNIT = 0.10
def morse_edges():
    seq = []
    for ci, ch in enumerate(MORSE_MSG):
        if ci: seq.append((False, 3))
        for si, s in enumerate(MR.TEXT_TO_MORSE[ch]):
            if si: seq.append((False, 1))
            seq.append((True, 1 if s == "." else 3))
    seq.append((False, 14))
    out, t = [], 0.0
    for on, u in seq:
        out.append((t, t + u * UNIT, on)); t += u * UNIT
    return out, t
EDGES, PERIOD = morse_edges()
def beacon_on(t):
    tt = t % PERIOD
    for a, b, on in EDGES:
        if a <= tt < b: return on
    return False

# ------------------------------------------------------------------ renderer
def render(cam, t, micro=False, hide_holes=(), hide_tags=()):
    img = np.zeros((H, W, 3), np.uint8)
    hz = H / 2 - FX * math.tan(cam.pitch)   # horizon (approx)
    # sky + stars
    for az, el, b in stars:
        d = (az - cam.th + math.pi) % (2 * math.pi) - math.pi
        if abs(d) < math.radians(40):
            u = W / 2 + FX * math.tan(d); v = hz - FX * math.tan(el)
            if 0 <= v < hz and 0 <= u < W: img[int(v), int(u)] = (b, b, b)
    # ground gradient
    hzi = max(0, int(hz))
    g = np.linspace(95, 150, H - hzi).astype(np.uint8)
    img[hzi:] = np.stack([g, g, g + 4], 1)[:, None, :]
    # crater floor
    for poly, col in ((crater_poly, (112, 114, 120)), (crater_in, (100, 102, 108))):
        C = clip_near(cam.to_cam(poly))
        if C is not None:
            cv2.fillPoly(img, [Cam.proj(C).round().astype(np.int32)], col, cv2.LINE_AA)
    # pebbles (far -> near)
    C = cam.to_cam(peb[:, :3])
    m = (C[:, 2] > 0.3) & (C[:, 2] < 40)
    Cm, pm = C[m], peb[m]
    order = np.argsort(-Cm[:, 2])
    P = Cam.proj(Cm)
    for i in order:
        u, v = P[i]
        if -20 < u < W + 20 and 0 < v < H + 20:
            r = max(1, int(FX * pm[i, 3] / Cm[i, 2] / 2))
            c = int(70 + 60 * pm[i, 4])
            cv2.ellipse(img, (int(u), int(v)), (r, max(1, r // 2)), 0, 0, 360, (c, c, c + 3), -1, cv2.LINE_AA)
    # objects (painter)
    items = []
    for pts, col, tag in faces:
        if tag.startswith("hole") and (tag[-1] in hide_holes): continue
        if tag.startswith("tube") and not micro: continue
        if tag in hide_tags: continue
        C = cam.to_cam(pts)
        if (C[:, 2] < NEAR).all(): continue
        d = C[:, 2].mean() if tag not in ("tubefloor",) else C[:, 2].mean() + 50
        if tag.startswith("hole"): d -= 0.05
        items.append((d, "f", C, col, tag))
    for pts, key, tag in quads:
        if tag == "tube" and not micro: continue
        C = cam.to_cam(pts)
        if (C[:, 2] < 0.25).any(): continue
        items.append((C[:, 2].mean() - 0.4, "q", C, key, tag))
    items.sort(key=lambda x: -x[0])
    for d, kind, C, x, tag in items:
        if kind == "f":
            Cc = clip_near(C)
            if Cc is None: continue
            P = Cam.proj(Cc)
            if np.abs(P).max() > 1e5: continue
            cv2.fillPoly(img, [P.round().astype(np.int32)], x, cv2.LINE_AA)
        else:
            tex = TEX[x]; h, w = tex.shape[:2]
            P = Cam.proj(C).astype(np.float32)
            x0, y0 = np.floor(P.min(0)).astype(int); x1, y1 = np.ceil(P.max(0)).astype(int)
            x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1 + 1), min(H, y1 + 1)
            if x1c <= x0c or y1c <= y0c: continue
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            M = cv2.getPerspectiveTransform(src, P - np.float32([x0c, y0c]))
            sz = (x1c - x0c, y1c - y0c)
            warped = cv2.warpPerspective(tex, M, sz, flags=cv2.INTER_AREA)
            mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, sz)
            roi = img[y0c:y1c, x0c:x1c]
            roi[mask > 128] = warped[mask > 128]
    # hill top ring (2 m)
    C = cam.to_cam(ring)
    if (C[:, 2] > NEAR).all():
        cv2.polylines(img, [Cam.proj(C).round().astype(np.int32)], True, (90, 200, 90), 2, cv2.LINE_AA)
    # beacon light
    Cb = cam.to_cam([BEACON])[0]
    bpx = None
    if Cb[2] > 1:
        u, v = Cam.proj(Cb[None])[0]
        r = max(2, int(FX * 0.12 / Cb[2]))
        if 0 <= u < W and 0 <= v < H:
            bpx = (int(u), int(v))
            if beacon_on(t):
                cv2.circle(img, bpx, r * 3, (120, 200, 255), -1, cv2.LINE_AA)
                img[:] = cv2.addWeighted(img, 1, cv2.GaussianBlur(img, (0, 0), 1), 0, 0)
                cv2.circle(img, bpx, r * 2, (200, 240, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, bpx, r, (70, 70, 75), -1, cv2.LINE_AA)
    if micro:   # dark tube + headlight
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H * .55) / H) ** 2)
        k = np.clip(1.25 - 1.9 * dist, 0.15, 1.0)
        dark = 0.8 if cam.x > 16.3 else 1.0
        img = (img * (k * dark)[..., None]).astype(np.uint8)
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img, bpx

# ------------------------------------------------------------------ timeline
def hd(dx, dy): return math.degrees(math.atan2(dx, dy))
def seg(name, dur, keys, **kw): return dict(name=name, dur=dur, keys=keys, **kw)
# keys: list of (t, x, y, heading_deg)
SEGS = [
 seg("0", 4, [(0, 0, 0.6, 0)], title="Aktivite ışığı: SARI, 1 Hz yanıp sönüyor", pts=5),
 seg("1", 4, [(0, 0, 0.6, 0), (3.6, 0, 4.0, 0)], title="Hava kilidinden otonom çıkış", pts=5),
 seg("2", 8, [(0, 0, 4.0, 0), (1.2, 0, 4.0, -30), (5.5, -3.5, 10.0, -30), (8, -5.0, 12.0, -20)], title="Krater koordinatına GNSS ile otonom gidiş", pts=10),
 seg("3", 10, [(0, -5.0, 12.0, -20), (1.5, -5.0, 12.0, -63), (4.0, -6.0, 12.5, -63), (5.5, -6.0, 12.5, 25), (8.5, -5.05, 14.4, 25), (10, -5.05, 14.4, 25)], title="Manyetometreyle manyetik kayayı bul, 2 m içinde dur", pts=20),
 seg("4", 8, [(0, -5.05, 14.4, 25), (1.2, -5.05, 14.4, 39), (7.5, 6.0, 28.2, 39), (8, 6.0, 28.2, 39)], title="Zirveye otonom tırmanış, 2 m dairede dur", pts=10),
 seg("5", 13, [(0, 6.0, 28.2, 39), (2.2, 6.0, 28.2, 51), (13, 6.0, 28.2, 51)], title="Işık işaretçisini bul, Mors mesajını çöz", pts="20 + 10"),
 seg("6", 11, [(0, 6.0, 28.2, 51), (1.8, 6.0, 28.2, 197), (6.0, 0.0, 10.0, 180), (9.5, 0.0, 4.6, 180), (11, 0.0, 4.6, 180)], title="\"return\": ArUco ile hava kilidine dönüş", pts=15),
 seg("7", 6, [(0, 0.0, 4.6, 180), (1.6, 0.0, 4.6, 106), (4.2, 3.0, 3.6, 106), (6, 3.0, 3.6, 106)], title="Mikro rover'ı yuvasından otonom al", pts=10),
 seg("8", 8, [(0, 3.0, 3.6, 106), (1.2, 3.0, 3.6, 50), (6.3, 11.0, 10.0, 50), (8, 11.0, 10.0, 90)], title="Lav tüpü sahasına otonom gidiş", pts=5),
 seg("9", 9, [(0, 11.0, 10.0, 90), (5, 14.0, 10.0, 90), (9, 14.0, 10.0, 90)], title="A/B/C girişini ArUco ile tanı, B'de dur, mikro rover'ı bırak", pts=15),
 seg("10", 9, [(0, 13.6, 10.0, 90), (3.0, 13.6, 10.0, 90), (9, 19.5, 10.0, 90)], title="Mikro rover ArUco'yu görüp lav tüpüne girer", pts=15, micro=True),
 seg("11", 7, [(0, 19.5, 10.0, 90), (3.5, 23.0, 10.0, 90), (7, 23.0, 10.0, 90)], title="Batarya yüzdesini oku, ana rover → RSCP", pts=20, micro=True),
]
END_DUR = 5

def interp(keys, t):
    if t <= keys[0][0]: return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if a[0] <= t <= b[0]:
            s = (t - a[0]) / (b[0] - a[0]); s = s * s * (3 - 2 * s)
            dh = (b[3] - a[3] + 180) % 360 - 180
            return (a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2]), a[3] + s * dh)
    return keys[-1][1:]

def gps(x, y):
    return LAT0 + y / 111320, LON0 + x / (111320 * math.cos(math.radians(LAT0)))

def ffmpeg_exe():
    """PATH'teki ffmpeg; yoksa 'pip install imageio-ffmpeg' paketinin getirdigi ffmpeg."""
    import shutil
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg bulunamadi. Kurun:  pip install imageio-ffmpeg")

# ------------------------------------------------------------------ main loop
def main(out, only=None):
    labels = {297: "HAVA KILIDI", 101: "LAV A", 102: "LAV B", 103: "LAV C"}
    reader = AR.ArucoReader(labels=labels, camera_matrix=K, dist_coeffs=np.zeros(5), allowed_ids=set(labels))
    reader_micro = AR.ArucoReader(labels=labels, camera_matrix=K, dist_coeffs=np.zeros(5), allowed_ids=set(labels), use_clahe=True)
    bat_reader, bat_voter, bat = BR.BatteryReader(), BR.BatteryVoter(), None
    ff = None
    if out:
        ff = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                               "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    log = [("←", "RSCP: görev başladı (otonom)")]
    T = 0.0
    morse_t, morse_v = [], []
    morse_res = None
    sent = set()
    mag_peak = 0
    shots = {}
    for si, S in enumerate(SEGS):
        n = int(S["dur"] * FPS)
        micro = S.get("micro", False)
        for fi in range(n):
            lt = fi / FPS
            x, y, hdg = interp(S["keys"], lt)
            h = 0.15 if micro else 0.8 + terrain(x, y)
            cam = Cam(x, y, math.radians(hdg), h, math.radians(-12) if micro else PITCH)
            img, bpx = render(cam, T, micro=micro, hide_holes=("B",) if micro else (), hide_tags=("micro",) if (si > 7 or (si == 7 and lt > 4.2)) else ())
            texts, sid = [], S["name"]
            def once(key, entry):
                if key not in sent: sent.add(key); log.append(entry)
            # ---- per-step logic
            det = None
            if sid == "2" and lt > 0.2: once("c", ("←", "RSCP NavigateToGPS: krater merkezi"))
            if sid == "3":
                dm = math.hypot(x - MAG_ROCK[0], y - MAG_ROCK[1])
                do = min(math.hypot(x - rx, y - ry) for rx, ry in ROCKS if (rx, ry) != MAG_ROCK)
                val = 48 + 900 / (1 + dm ** 3) + 6 * math.sin(T * 7)
                mag_peak = max(mag_peak, val)
                bx, by, bw, bh = 30, 470, 330, 70
                ov = img.copy(); cv2.rectangle(ov, (bx, by), (bx + bw, by + bh), (20, 20, 20), -1); img = cv2.addWeighted(ov, .7, img, .3, 0)
                fr = min(1, val / 400)
                col = (60, 60, 230) if val > 150 else (200, 200, 200)
                cv2.rectangle(img, (bx + 12, by + 40), (bx + 12 + int(300 * fr), by + 58), col, -1)
                cv2.rectangle(img, (bx + 12, by + 40), (bx + 312, by + 58), (160, 160, 160), 1)
                texts += [(bx + 12, by + 10, f"Manyetometre: {val:5.0f} µT", FB[16], (255, 255, 255)), (bx + 255, by + 12, "(temsili)", F[14], (170, 170, 170))]
                if lt > 8.6:
                    la, lo = gps(*MAG_ROCK)
                    once("rock", ("→", f"RSCP kaya koordinatı: {la:.6f}, {lo:.6f}"))
                    texts.append((W // 2 - 200, 300, "MANYETİK KAYA BULUNDU – DURDU", FB[22], (255, 90, 90)))
            if sid == "4" and lt > 0.2: once("s", ("←", "RSCP NavigateToGPS: zirve"))
            if sid == "4" and lt > 7.6: texts.append((W // 2 - 140, 300, "2 m daire içinde – DURDU", FB[22], (120, 230, 120)))
            if sid == "5":
                if bpx is not None and lt > 2.3:
                    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    u, v = bpx
                    patch = g[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
                    morse_t.append(T); morse_v.append(float(np.sort(patch.ravel())[-8:].mean()))
                    cv2.rectangle(img, (u - 22, v - 22), (u + 22, v + 22), (255, 170, 60), 2)
                    texts.append((u + 26, v - 22, "yanıp sönen ışık", F[14], (255, 200, 120)))
                bx, by, bw, bh = 30, 440, 470, 120
                ov = img.copy(); cv2.rectangle(ov, (bx, by), (bx + bw, by + bh), (20, 20, 20), -1); img = cv2.addWeighted(ov, .75, img, .25, 0)
                texts.append((bx + 12, by + 8, "morse_reader.py (gerçek kod)", FB[16], (255, 210, 140)))
                if len(morse_v) > 2:
                    vv = np.array(morse_v[-150:]); lo_, hi_ = vv.min(), max(vv.max(), vv.min() + 1)
                    pts = [(bx + 12 + int(i * 440 / 150), by + 80 - int(40 * (val - lo_) / (hi_ - lo_))) for i, val in enumerate(vv)]
                    cv2.polylines(img, [np.array(pts, np.int32)], False, (120, 220, 255), 2, cv2.LINE_AA)
                if len(morse_v) > 30 and fi % 10 == 0:
                    try:
                        vv = np.array(morse_v); thr = (vv.min() + vv.max()) / 2
                        morse_res = MR.decode_samples(morse_t, list(vv > thr))
                    except Exception:
                        pass
                if morse_res is not None:
                    texts.append((bx + 12, by + 92, f"Çözülen: \"{morse_res.text}\"   semboller: {morse_res.symbols[:30]}", FM[16], (255, 255, 255)))
                if lt > 11.3 and morse_res is not None:
                    once("m", ("→", f"RSCP Mors mesajı: \"{morse_res.text}\"  → lav tüpü {morse_res.lava_tube}"))
                    brg = (hdg + math.degrees(math.atan2(bpx[0] - W / 2, FX))) % 360 if bpx else hdg
                    once("b", ("→", f"RSCP kerteriz (bonus): {brg:.1f}°"))
                    texts.append((W // 2 - 190, 250, f"İlk harf {morse_res.lava_tube} → mikro rover {morse_res.lava_tube} girişine", FB[22], (120, 230, 120)))
            if sid == "6" and lt > 0.2: once("r", ("←", "RSCP: \"return\""))
            if sid in ("6", "9", "10"):
                det = (reader_micro if micro else reader).detect(img)
            if sid == "7" and lt > 4.4:
                texts.append((W // 2 - 170, 300, "Mikro rover alındı (yere değmeden)", FB[22], (120, 230, 120)))
            if sid == "8" and lt > 0.2: once("l", ("←", "RSCP NavigateToGPS: lav tüpü sahası"))
            if sid == "9" and lt > 5.5:
                texts.append((W // 2 - 300, 100, "B girişine 2 m – DURDU · mikro rover bırakılıyor", FB[22], (120, 230, 120)))
            if sid == "11":
                if fi % 3 == 0:                          # gercek battery_reader.py, her 3 karede bir
                    bat = bat_reader.read(img)
                    bat_voter.add(bat)
                if bat is not None and bat.value is not None:
                    bx_, by_, bw_, bh_ = bat.bbox
                    cv2.rectangle(img, (bx_ - 6, by_ - 6), (bx_ + bw_ + 6, by_ + bh_ + 6), (80, 255, 120), 2)
                    texts.append((bx_ - 6, by_ - 30, f"battery_reader.py: %{bat.value}  (güven {bat.confidence:.2f})",
                                  FB[16], (120, 255, 150)))
                if bat_voter.decided() is not None:
                    once("bat", ("→", f"RSCP batarya: %{bat_voter.decided()} (mikro → ana rover)"))
            # ---- ArUco overlays (real detections)
            if det is not None:
                for m in det.markers:
                    p = np.array(m.corners, np.int32)
                    sel = m.label == "LAV B" or m.label == "HAVA KILIDI"
                    col = (80, 255, 120) if sel else (255, 200, 80)
                    cv2.polylines(img, [p], True, col, 2, cv2.LINE_AA)
                    texts.append((int(p[:, 0].min()), int(p[:, 1].min()) - 34, f"{m.label} · ID {m.id}", FB[14], col[::-1]))
                    if m.distance_m: texts.append((int(p[:, 0].min()), int(p[:, 1].min()) - 18, f"{m.distance_m:.2f} m", F[14], (255, 255, 255)))
                for gt in det.gates:
                    u = int(W / 2 + FX * gt.center_x_m / gt.center_z_m)
                    vs = [np.mean(np.array(m.corners)[:, 1]) for m in det.markers if m.label == gt.label]
                    v = int(np.mean(vs))
                    col = (80, 255, 120) if gt.label in ("LAV B", "HAVA KILIDI") else (255, 200, 80)
                    cv2.drawMarker(img, (u, v), col, cv2.MARKER_CROSS, 30, 2)
                    texts.append((u - 60, v + 22, f"geçit {gt.distance_m:.1f} m, {gt.bearing_deg:+.0f}°", F[14], (255, 255, 255)))
                if det.markers:
                    texts.append((30, 470, "aruco_reader.py (gerçek kod) · tespit: " + ", ".join(sorted({m.label for m in det.markers})), FB[16], (255, 210, 140)))
            # ---- HUD frame
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W, 64), (15, 15, 15), -1)
            cv2.rectangle(ov, (0, H - 70), (W, H), (15, 15, 15), -1)
            cv2.rectangle(ov, (W - 470, H - 82 - 160), (W - 16, H - 82), (15, 15, 15), -1)
            img = cv2.addWeighted(ov, .72, img, .28, 0)
            led = (T % 1.0) < 0.5
            cv2.circle(img, (34, 32), 13, (0, 210, 255) if led else (30, 60, 70), -1, cv2.LINE_AA)
            cv2.circle(img, (34, 32), 13, (200, 200, 200), 1, cv2.LINE_AA)
            texts += [(58, 10, "MİKRO ROVER KAMERASI" if micro else "LUPUS ANA ROVER · ÖN KAMERA", FB[18], (255, 255, 255)),
                      (58, 36, "MOD: OTONOM · aktivite ışığı sarı 1 Hz", F[14], (255, 210, 0))]
            mt = T * 16
            la, lo = gps(x, y)
            texts += [(W - 330, 10, f"Görev süresi {int(mt // 60):02d}:{int(mt % 60):02d} / 30:00", FB[18], (255, 255, 255)),
                      (W - 330, 36, "(hızlandırılmış, temsili saha)", F[14], (170, 170, 170)),
                      (480, 14, f"GNSS {la:.6f}, {lo:.6f}", FM[14], (200, 200, 200)),
                      (480, 36, f"yön {hdg % 360:05.1f}°  yükseklik {terrain(x, y):.1f} m", FM[14], (200, 200, 200))]
            texts.append((W - 456, H - 236, "RSCP mesajları", FB[14], (255, 210, 140)))
            for i, (d_, s_) in enumerate(log[-6:]):
                texts.append((W - 456, H - 212 + 22 * i, f"{d_} {s_}"[:52], F[14], (140, 220, 255) if d_ == "←" else (140, 255, 160)))
            cv2.circle(img, (44, H - 35), 22, (22, 110, 200), -1, cv2.LINE_AA)
            texts += [(44 - (8 if len(sid) == 1 else 14), H - 49, sid, FB[22], (255, 255, 255)),
                      (82, H - 52, S["title"], FB[22], (255, 255, 255)),
                      (82, H - 22, f"Adım {sid} / 11 · {S['pts']} puan", F[14], (190, 190, 190))]
            # ---- text pass
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(pil)
            for tx, ty, s_, fnt, col in texts:
                dr.text((tx + 1, ty + 1), s_, font=fnt, fill=(0, 0, 0))
                dr.text((tx, ty), s_, font=fnt, fill=col)
            frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            if only is not None and (si, fi) in only:
                cv2.imwrite(f"kare_{si}_{fi}.png", frame)
            if ff: ff.stdin.write(frame.tobytes())
            T += 1 / FPS
    # end card
    if ff:
        for fi in range(END_DUR * FPS):
            pil = Image.new("RGB", (W, H), (14, 17, 22)); dr = ImageDraw.Draw(pil)
            dr.text((80, 120), "Otonom görev tamamlandı (simülasyon)", font=FB[40], fill=(255, 255, 255))
            lines = ["Gerçek kodla yapılanlar: ArUco tespiti + mesafe (aruco_reader.py),",
                     f"Mors çözümü (morse_reader.py) → \"{morse_res.text if morse_res else '?'}\",",
                     f"batarya okuma (battery_reader.py) → %{bat_voter.decided()}",
                     "Henüz kodu olmayanlar (temsili): RSCP, navigasyon, manyetometre, mikro rover",
                     "Saha yerleşimi ve mesafeler temsilidir; adımlar ARC'27 Kılavuzu v.1 §7.1.3'ten.",
                     "A/B/C ArUco ID'leri geçicidir (101/102/103)."]
            for i, l in enumerate(lines):
                dr.text((80, 220 + 44 * i), l, font=F[22], fill=(200, 205, 212))
            ff.stdin.write(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR).tobytes())
        ff.stdin.close(); ff.wait()
    print("morse:", morse_res)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lupus_otonom_gorev.mp4")
