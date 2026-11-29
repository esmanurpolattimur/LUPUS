"""
ARC'27 - ArUco okuma modulu
===========================

Sartname bilgisi:
  * ARC'26 (8.14 Marker): tum isaretler 20x20 cm.
      - M1 = hava kilidi (airlock) girisinin sag ve sol tarafi
      - M2 = lav tupu giris/cikisinin sag ve sol tarafi
    ARC'26 kilavuzundaki gorseller OpenCV ile cozuldu:
      sozluk = DICT_ARUCO_ORIGINAL (5x5), M1 = ID 297, M2 = ID 269
  * ARC'27 (7.1.3): ArUco kullanilan adimlar
      - Adim 6 : "return" mesajindan sonra hava kilidine donus (airlock isaretleri)
      - Adim 9 : lav tupu sahasinda A / B / C girisleri ArUco ile etiketli
      - Adim 10: mikro rover tup girisindeki ArUco'yu algilayip iceri girer
    ARC'27 isaretleri HENUZ paylasilmadi -> sozluk ve ID'ler degistirilebilir
    tutuldu (--dict, --labels, --auto-dict).

Ne yapar:
  * Isaretleri bulur, ID -> anlamli etiket (AIRLOCK, LAVA_A ...) eslemesi yapar
  * Kamera kalibrasyonu ile 3B konum: mesafe (m), yanal sapma (m), yon acisi (derece)
  * Ayni etiketten iki isaret (sag + sol) goruldugunde GECIT ORTASINI hesaplar
    -> navigasyon "gecidin ortasina git" diye kullanabilir
  * Karanlik ortam (lav tupu) icin CLAHE kontrast iyilestirme
  * --auto-dict: hangi sozlugun kullanildigini bilmiyorsak hepsini dener

Kullanim ornekleri:
  python aruco_reader.py --camera 0
  python aruco_reader.py --image foto.jpg
  python aruco_reader.py --image arc27_marker.png --auto-dict
  python aruco_reader.py --camera 0 --calib calib.npz --clahe
  python aruco_reader.py --generate 297 --out m1.png      # baski icin isaret uret
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Yapilandirma
# ---------------------------------------------------------------------------
DEFAULT_DICT = "DICT_ARUCO_ORIGINAL"   # ARC'26 isaretlerinden tespit edildi
MARKER_SIZE_M = 0.20                    # 20 x 20 cm (ARC'26 8.14)

# ID -> etiket. ARC'27 isaretleri yayinlaninca burayi (ya da --labels) guncelleyin.
DEFAULT_LABELS: dict[int, str] = {
    297: "AIRLOCK",     # ARC'26 M1
    269: "LAVA_TUBE",   # ARC'26 M2
    # ARC'27 icin ornek (ID'ler henuz belli degil):
    # 101: "LAVA_A", 102: "LAVA_B", 103: "LAVA_C",
}


@dataclass
class MarkerDetection:
    id: int
    label: str
    corners: list                    # 4x2 piksel koordinati (sol-ust, sag-ust, sag-alt, sol-alt)
    center_px: tuple
    distance_m: float | None = None  # kameradan isarete duz mesafe
    x_m: float | None = None         # kamera eksenine gore sag(+)/sol(-)
    z_m: float | None = None         # ileri
    bearing_deg: float | None = None # kamera ekseninden saga(+)/sola(-) aci
    yaw_deg: float | None = None     # isaretin kameraya gore donuklugu
    reproj_err_px: float | None = None


@dataclass
class GateEstimate:
    """Ayni etiketli iki isaretin (sag + sol) ortasi = gecit merkezi."""
    label: str
    ids: list
    center_x_m: float
    center_z_m: float
    distance_m: float
    bearing_deg: float
    width_m: float


@dataclass
class FrameResult:
    timestamp: float
    markers: list = field(default_factory=list)
    gates: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Yardimcilar
# ---------------------------------------------------------------------------
def all_dictionary_names() -> list[str]:
    return sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))


def get_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Bilinmeyen sozluk: {name}. Secenekler: {all_dictionary_names()}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_detector_params() -> "cv2.aruco.DetectorParameters":
    p = cv2.aruco.DetectorParameters()
    # Uzak / kucuk isaretler icin (20 cm isaret ~10 m'de birkac on piksel)
    p.minMarkerPerimeterRate = 0.01
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 53
    p.adaptiveThreshWinSizeStep = 10
    # Kose hassasiyeti -> daha iyi mesafe tahmini
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    # Dis ortam / gunes yansimasi icin biraz toleransli bit okuma
    p.errorCorrectionRate = 0.6
    return p


def load_calibration(path: str | None, frame_shape, hfov_deg: float):
    """Kalibrasyon dosyasi (.npz: camera_matrix, dist_coeffs veya .yaml) yukle.
    Yoksa yatay gorus acisindan (HFOV) yaklasik matris uret -> mesafe ~%5-15 hatali olur."""
    h, w = frame_shape[:2]
    if path:
        if path.endswith(".npz"):
            d = np.load(path)
            return d["camera_matrix"].astype(np.float64), d["dist_coeffs"].astype(np.float64)
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        K = fs.getNode("camera_matrix").mat()
        D = fs.getNode("dist_coeffs").mat()
        fs.release()
        return K.astype(np.float64), D.astype(np.float64)
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.zeros((5, 1))


# ---------------------------------------------------------------------------
# Ana sinif
# ---------------------------------------------------------------------------
class ArucoReader:
    def __init__(self, dict_name: str = DEFAULT_DICT, marker_size_m: float = MARKER_SIZE_M,
                 labels: dict[int, str] | None = None, camera_matrix=None, dist_coeffs=None,
                 use_clahe: bool = False, allowed_ids: set[int] | None = None):
        self.dict_name = dict_name
        self.dictionary = get_dictionary(dict_name)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, make_detector_params())
        self.marker_size = marker_size_m
        self.labels = labels if labels is not None else dict(DEFAULT_LABELS)
        self.K = camera_matrix
        self.D = dist_coeffs
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)) if use_clahe else None
        # Sadece bilinen ID'leri kabul etmek yanlis pozitifleri azaltir
        self.allowed_ids = allowed_ids
        s = marker_size_m / 2
        # IPPE_SQUARE icin nesne noktasi sirasi: sol-ust, sag-ust, sag-alt, sol-alt
        self.obj_pts = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)

    def preprocess(self, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        return gray

    def detect(self, frame) -> FrameResult:
        gray = self.preprocess(frame)
        corners, ids, _ = self.detector.detectMarkers(gray)
        result = FrameResult(timestamp=time.time())
        if ids is None:
            return result
        for c, mid in zip(corners, ids.ravel()):
            mid = int(mid)
            if self.allowed_ids is not None and mid not in self.allowed_ids:
                continue
            pts = c.reshape(4, 2)
            det = MarkerDetection(id=mid, label=self.labels.get(mid, f"ID_{mid}"),
                                  corners=pts.round(1).tolist(),
                                  center_px=tuple(float(v) for v in pts.mean(axis=0).round(1)))
            if self.K is not None:
                self._estimate_pose(det, pts)
            result.markers.append(det)
        result.gates = self._estimate_gates(result.markers)
        return result

    def _estimate_pose(self, det: MarkerDetection, pts):
        ok, rvec, tvec = cv2.solvePnP(self.obj_pts, pts.astype(np.float32), self.K, self.D,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return
        t = tvec.ravel()
        det.x_m, det.z_m = round(float(t[0]), 3), round(float(t[2]), 3)
        det.distance_m = round(float(np.linalg.norm(t)), 3)
        det.bearing_deg = round(math.degrees(math.atan2(t[0], t[2])), 2)
        R, _ = cv2.Rodrigues(rvec)
        # Isaret normalinin kamera eksenine gore yatay donuklugu
        n = R @ np.array([0, 0, 1.0])
        det.yaw_deg = round(math.degrees(math.atan2(n[0], -n[2])), 1)
        proj, _ = cv2.projectPoints(self.obj_pts, rvec, tvec, self.K, self.D)
        det.reproj_err_px = round(float(np.abs(proj.reshape(4, 2) - pts).mean()), 2)

    @staticmethod
    def _estimate_gates(markers: list[MarkerDetection]) -> list[GateEstimate]:
        gates = []
        by_label: dict[str, list[MarkerDetection]] = {}
        for m in markers:
            if m.z_m is not None:
                by_label.setdefault(m.label, []).append(m)
        for label, ms in by_label.items():
            if len(ms) < 2:
                continue
            ms = sorted(ms, key=lambda m: m.x_m)
            left, right = ms[0], ms[-1]   # en soldaki ve en sagdaki
            cx = (left.x_m + right.x_m) / 2
            cz = (left.z_m + right.z_m) / 2
            gates.append(GateEstimate(
                label=label, ids=[left.id, right.id],
                center_x_m=round(cx, 3), center_z_m=round(cz, 3),
                distance_m=round(math.hypot(cx, cz), 3),
                bearing_deg=round(math.degrees(math.atan2(cx, cz)), 2),
                width_m=round(math.hypot(right.x_m - left.x_m, right.z_m - left.z_m), 3)))
        return gates

    def draw(self, frame, result: FrameResult):
        out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        for m in result.markers:
            pts = np.array(m.corners, dtype=np.int32)
            cv2.polylines(out, [pts], True, (0, 255, 0), 2)
            cv2.circle(out, tuple(pts[0]), 5, (0, 0, 255), -1)  # sol-ust kose
            txt = f"{m.label} ({m.id})"
            if m.distance_m is not None:
                txt += f" {m.distance_m:.2f}m {m.bearing_deg:+.1f}deg"
            x, y = pts[:, 0].min(), pts[:, 1].min() - 8
            cv2.putText(out, txt, (int(x), int(max(y, 15))), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 4)
            cv2.putText(out, txt, (int(x), int(max(y, 15))), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
        for i, g in enumerate(result.gates):
            cv2.putText(out, f"GATE {g.label}: {g.distance_m:.2f}m {g.bearing_deg:+.1f}deg "
                             f"(w={g.width_m:.2f}m)", (10, 30 + 25 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        return out


def auto_detect_dictionary(frame) -> list[tuple[str, list[int]]]:
    """Tum hazir sozlukleri dene. Yeni ARC'27 isaretleri gelince ilk is bunu calistirin."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Beyaz kenar bosluksuz gorsellerde (PDF'ten kesilmis) tespit icin kenar ekle
    gray = cv2.copyMakeBorder(gray, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    hits = []
    for name in all_dictionary_names():
        det = cv2.aruco.ArucoDetector(get_dictionary(name), cv2.aruco.DetectorParameters())
        _, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            hits.append((name, sorted(int(i) for i in ids.ravel())))
    return hits


def generate_marker(dict_name: str, marker_id: int, px: int = 800, border_px: int = 80):
    img = cv2.aruco.generateImageMarker(get_dictionary(dict_name), marker_id, px)
    return cv2.copyMakeBorder(img, border_px, border_px, border_px, border_px,
                              cv2.BORDER_CONSTANT, value=255)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_labels(s: str | None) -> dict[int, str] | None:
    """'297:AIRLOCK,101:LAVA_A' veya JSON dosya yolu."""
    if not s:
        return None
    if s.endswith(".json"):
        with open(s, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    return {int(k): v for k, v in (p.split(":") for p in s.split(","))}


def main(argv=None):
    ap = argparse.ArgumentParser(description="ARC'27 ArUco okuyucu")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, help="Kamera indeksi (0, 1, ...)")
    src.add_argument("--image", help="Tek goruntu dosyasi")
    src.add_argument("--video", help="Video dosyasi")
    src.add_argument("--generate", type=int, metavar="ID", help="Baski icin isaret uret")
    ap.add_argument("--out", default="marker.png")
    ap.add_argument("--dict", default=DEFAULT_DICT, help=f"Sozluk (varsayilan {DEFAULT_DICT})")
    ap.add_argument("--auto-dict", action="store_true", help="Tum sozlukleri dene")
    ap.add_argument("--size", type=float, default=MARKER_SIZE_M, help="Isaret kenari (m)")
    ap.add_argument("--labels", help="'297:AIRLOCK,269:LAVA_TUBE' veya labels.json")
    ap.add_argument("--only-known", action="store_true", help="Sadece etiketli ID'leri kabul et")
    ap.add_argument("--calib", help="Kamera kalibrasyonu (.npz / .yaml)")
    ap.add_argument("--hfov", type=float, default=70.0, help="Kalibrasyon yoksa yatay FOV (derece)")
    ap.add_argument("--clahe", action="store_true", help="Karanlik ortam icin kontrast iyilestirme")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-gui", action="store_true", help="Pencere acma, sadece JSON bas")
    args = ap.parse_args(argv)

    if args.generate is not None:
        cv2.imwrite(args.out, generate_marker(args.dict, args.generate))
        print(f"{args.out} yazildi ({args.dict}, ID {args.generate}). "
              f"Basarken siyah kare tam {args.size * 100:.0f} cm olmali.")
        return 0

    if args.image and args.auto_dict:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"Goruntu okunamadi: {args.image}")
        hits = auto_detect_dictionary(img)
        if not hits:
            print("Hicbir sozlukte isaret bulunamadi.")
        for name, ids in hits:
            print(f"{name:28s} -> ID {ids}")
        return 0

    labels = parse_labels(args.labels)
    allowed = set((labels or DEFAULT_LABELS).keys()) if args.only_known else None

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Goruntu okunamadi: {args.image}")
        K, D = load_calibration(args.calib, frame.shape, args.hfov)
        reader = ArucoReader(args.dict, args.size, labels, K, D, args.clahe, allowed)
        res = reader.detect(frame)
        print(res.to_json())
        if not args.no_gui:
            cv2.imshow("ArUco", reader.draw(frame, res))
            cv2.waitKey(0)
        return 0

    cap = cv2.VideoCapture(args.video if args.video else (args.camera or 0))
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Kamera/video acilamadi.")
    K, D = load_calibration(args.calib, frame.shape, args.hfov)
    reader = ArucoReader(args.dict, args.size, labels, K, D, args.clahe, allowed)
    if not args.calib:
        print(f"[uyari] Kalibrasyon yok, HFOV={args.hfov} ile yaklasik mesafe hesaplaniyor.",
              file=sys.stderr)
    t0, n = time.time(), 0
    while ok:
        res = reader.detect(frame)
        n += 1
        if res.markers:
            print(res.to_json(), flush=True)
        if not args.no_gui:
            vis = reader.draw(frame, res)
            cv2.putText(vis, f"{n / (time.time() - t0 + 1e-9):.1f} FPS", (10, vis.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("ArUco (q: cikis)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ok, frame = cap.read()
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
