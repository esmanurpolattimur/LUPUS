"""Simulasyonda ArUco testi: mesafe, aci, karanlik, bulaniklik.
Kullanim:  python saha_testi.py                       (varsayilan ayarlar)
           python saha_testi.py "eski=dict(robust=False)" "yeni=dict()"   (karsilastirma)
Cikti: (durum) {ayar: (okunan isaret sayisi, en buyuk mesafe hatasi %)}"""
import os, sys, math, itertools, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rover_kamera as RC
AR = RC.AR
def mk(**kw):
    return AR.ArucoReader(labels={297: "AIRLOCK"}, camera_matrix=RC.K, dist_coeffs=np.zeros(5), allowed_ids={297}, **kw)
def scene(dist, ang, dark=1.0, blur=0):
    a = math.radians(ang); x, y = dist * math.sin(a), 2.02 + dist * math.cos(a)
    cam = RC.Cam(x, y, math.atan2(-x, 2.02 - y), 0.8)
    img, _ = RC.render(cam, 0.0)
    if dark < 1: img = np.clip(img * dark + np.random.default_rng(1).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if blur: img = cv2.GaussianBlur(img, (0, 0), blur)
    tr = [math.dist((x, y, 0.8), (s, 2.02, 0.9)) for s in (-1.3, 1.3)]
    return img, tr
def ev(rd, img, tr):
    res = rd.detect(img)
    ds = [m.distance_m for m in res.markers if m.distance_m]
    if not ds: return (0, None)
    best = min(max(abs(d - t) / t * 100 for d, t in zip(ds, p)) for p in itertools.permutations(tr, len(ds)))
    return (len(ds), round(best, 1))
CASES = [("mesafe", d, 0, 1, 0) for d in (3, 5, 8, 10, 12, 15, 17, 18, 20, 22, 25)] + \
        [("aci5m", 5, a, 1, 0) for a in (15, 30, 45, 55, 65)] + [("aci10m", 10, a, 1, 0) for a in (30, 45)] + \
        [("karanlik", 5, 0, k, 0) for k in (0.1, 0.05, 0.03)] + [("bulanik8m", 8, 0, 1, b) for b in (1, 1.5, 2, 3)] + \
        [("bulanik5m", 5, 0, 1, b) for b in (2, 3)]
if __name__ == "__main__":
    readers = {k: mk(**v) for k, v in [(a, eval(b)) for a, b in (x.split("=", 1) for x in sys.argv[1:])]} or {"varsayilan": mk()}
    for c in CASES:
        img, tr = scene(*c[1:])
        print(c, {k: ev(r, img, tr) for k, r in readers.items()})
