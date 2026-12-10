"""Kamera olmadan sentetik verilerle test:  python -m pytest test_vision.py -v
(pytest yoksa:  python test_vision.py)"""
import math
import os
import tempfile

import cv2
import numpy as np

import aruco_reader as ar
import battery_reader as br
import morse_reader as mr

_BAT = None


def _bat_reader():
    global _BAT
    if _BAT is None:
        _BAT = br.BatteryReader()          # siniflandirici bir kez egitilir (~2-4 s)
    return _BAT


# ---------------------------------------------------------------- Batarya
def test_battery_styles():
    rng = np.random.default_rng(7)
    r = _bat_reader()
    cases = [(73, "seg7", "before"), (100, "font", "after"), (5, "lcd", "after"),
             (48, "seg7", "none"), (19, "font", "before"), (60, "lcd", "before")]
    for v, st, pc in cases:
        img = br.place_in_scene(br.make_display(v, st, pc, rng=rng), angle=10, rng=rng)
        res = r.read(img)
        assert res.value == v, (v, st, pc, res)


def test_battery_dark_and_voting():
    rng = np.random.default_rng(3)
    r, voter = _bat_reader(), br.BatteryVoter(need=3)
    disp = br.make_display(37, "seg7", "before", rng=rng)
    for k in range(5):
        img = br.place_in_scene(disp, angle=-15 + 7 * k, dark=0.2, rng=rng)
        voter.add(r.read(img))
    assert voter.decided() == 37, voter.values


def test_battery_no_display():
    """Ekran yokken uydurma deger uretmemeli (guvenli bir karar verilmemeli)."""
    rng = np.random.default_rng(1)
    r, voter = _bat_reader(), br.BatteryVoter(need=3)
    for _ in range(4):
        scene = (rng.normal(80, 25, (540, 960, 3))).clip(0, 255).astype(np.uint8)
        voter.add(r.read(cv2.GaussianBlur(scene, (7, 7), 0)))
    assert voter.decided() is None


# ---------------------------------------------------------------- Mors
def synth(text, unit=0.12, fps=30, repeats=3, jitter=0.15, seed=1, lead=2.3):
    """Sembol zamanlamasindan kare ornekleri uretir (kayit mesaj ortasinda baslayabilir)."""
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(repeats):
        for wi, w in enumerate(text.split()):
            if wi: seq.append((False, 7))
            for ci, ch in enumerate(w):
                if ci: seq.append((False, 3))
                for si, s in enumerate(mr.TEXT_TO_MORSE[ch]):
                    if si: seq.append((False, 1))
                    seq.append((True, 1 if s == "." else 3))
        seq.append((False, 14))
    edges, t = [], 0.0
    for on, u in seq:
        d = u * unit * (1 + rng.uniform(-jitter, jitter)); edges.append((t, t + d, on)); t += d
    times = np.arange(lead, t, 1 / fps)
    states = [next(on for a, b, on in edges if a <= x < b) for x in times]
    return times, states


def test_table_roundtrip():
    for msg in ["SOS", "A LUPUS", "B 2027", "C ROVER ARC"]:
        assert mr.decode_symbols(mr.encode(msg)) == msg


def test_decode_timing_variants():
    for text in ["A LUPUS", "B MOON BASE", "C 42", "A", "EEE TTT"]:
        for fps in (15, 30, 60):
            times, states = synth(text, fps=fps)
            res = mr.decode_samples(times, states)
            assert res.text == text, (text, fps, res)
            assert res.lava_tube == text[0]


def test_unit_speed_range():
    for unit in (0.06, 0.1, 0.25, 0.5):
        times, states = synth("B TUBE", unit=unit, fps=60)
        res = mr.decode_samples(times, states)
        assert res.text == "B TUBE", (unit, res)
        assert abs(res.unit_s - unit) / unit < 0.15


def test_glitch_robustness():
    times, states = synth("C ROVER", fps=30)
    states = list(states)
    rng = np.random.default_rng(3)
    for i in rng.choice(len(states), 6, replace=False):  # tek karelik hatalar
        states[i] = not states[i]
    assert mr.decode_samples(times, states).text == "C ROVER"


def test_video_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.mp4")
        mr.make_test_video("A LUPUS", p, unit_s=0.12, repeats=3)
        loc = mr.BeaconLocator()
        cap = cv2.VideoCapture(p)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok: break
            frames.append(f)
        cap.release()
        for f in frames[: int(fps * 4)]:
            loc.add(f)
        x, y, r = loc.locate(frames[0].shape)
        assert abs(x - 470) < 6 and abs(y - 180) < 6, (x, y)   # sabit 'gunes' degil isaretci
        tr = mr.BeaconTracker(x, y, r)
        vals = [tr.measure(f) for f in frames]
        res = mr.decode_samples(np.arange(len(vals)) / fps, mr.Binarizer.offline(vals))
        assert res.text == "A LUPUS" and res.lava_tube == "A", res


def test_bearing():
    off, brg = mr.beacon_bearing(640, 1280, 90.0, 70.0)
    assert abs(off) < 1e-6 and abs(brg - 90) < 1e-6
    off, brg = mr.beacon_bearing(1280, 1280, 350.0, 70.0)   # sag kenar = +35 derece
    assert abs(off - 35) < 1e-6 and abs(brg - 25) < 1e-6


# ---------------------------------------------------------------- ArUco
def render_scene(ids_x, dist=3.0, W=1280, H=720, hfov=70.0, size=0.2):
    """Marker'lari bilinen mesafede, bilinen yanal konumda perspektif ile ciz."""
    K, _ = ar.load_calibration(None, (H, W), hfov)
    scene = np.full((H, W), 140, np.uint8)
    d = ar.get_dictionary(ar.DEFAULT_DICT)
    for mid, x in ids_x:
        m = cv2.aruco.generateImageMarker(d, mid, 400)
        s = size / 2
        obj = np.array([[x - s, -s, dist], [x + s, -s, dist], [x + s, s, dist], [x - s, s, dist]])
        img_pts = (K @ obj.T).T
        img_pts = (img_pts[:, :2] / img_pts[:, 2:]).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [400, 0], [400, 400], [0, 400]]), img_pts)
        warped = cv2.warpPerspective(m, Hm, (W, H), borderValue=0)
        mask = cv2.warpPerspective(np.full((400, 400), 255, np.uint8), Hm, (W, H))
        scene[mask > 0] = warped[mask > 0]
    return scene, K


def test_aruco_pose_and_gate():
    scene, K = render_scene([(297, -0.6), (297, 0.6)], dist=3.0)
    r = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5))
    res = r.detect(scene)
    assert sorted(m.id for m in res.markers) == [297, 297]
    for m in res.markers:
        assert m.label == "AIRLOCK"
        assert abs(m.z_m - 3.0) < 0.1, m
    g = res.gates[0]
    assert g.label == "AIRLOCK" and abs(g.center_x_m) < 0.05 and abs(g.width_m - 1.2) < 0.08


def test_aruco_far_marker():
    scene, K = render_scene([(269, 0.5)], dist=8.0)
    res = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5)).detect(scene)
    assert res.markers and res.markers[0].label == "LAVA_TUBE"
    m = res.markers[0]
    assert abs(m.z_m - 8.0) < 0.5 and abs(m.bearing_deg - math.degrees(math.atan2(0.5, 8))) < 1


def test_aruco_gate_lateral_offset():
    # Gecit merkezi kameranin 1 m sagında -> kamera gecit eksenine gore -1 m (isaretin x ekseni yonunde)
    scene, K = render_scene([(297, 0.4), (297, 1.6)], dist=4.0)
    res = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5)).detect(scene)
    g = res.gates[0]
    assert abs(g.lateral_offset_m + 1.0) < 0.1, g
    assert abs(g.normal_dist_m - 4.0) < 0.2, g


def test_aruco_robust_dark():
    scene, K = render_scene([(297, -0.6), (297, 0.6)], dist=4.0)
    rng = np.random.default_rng(0)
    dark = np.clip(scene * 0.04 + rng.normal(0, 1.5, scene.shape), 0, 255).astype(np.uint8)
    res = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5)).detect(dark)
    assert len(res.markers) == 2 and res.gates, res.method


def test_aruco_blur_flag():
    scene, K = render_scene([(297, -0.6), (297, 0.6)], dist=4.0)
    rng = np.random.default_rng(0)
    noisy = np.clip(scene + rng.normal(0, 4, scene.shape), 0, 255).astype(np.uint8)
    r = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5))
    assert not r.detect(noisy).blurry
    assert r.detect(cv2.GaussianBlur(noisy, (0, 0), 4)).blurry


def test_gate_memory():
    scene, K = render_scene([(297, -0.6), (297, 0.6)], dist=3.0)
    res = ar.ArucoReader(camera_matrix=K, dist_coeffs=np.zeros(5)).detect(scene)
    mem = ar.GateMemory(max_age_s=2.0)
    mem.update(res, now=10.0)
    g, age = mem.get("AIRLOCK", now=11.0)
    assert age == 1.0 and abs(g.distance_m - 3.0) < 0.15
    assert mem.get("AIRLOCK", now=12.5) is None


def test_auto_dict():
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 300)
    names = [n for n, ids in ar.auto_detect_dictionary(img) if 7 in ids]
    assert any(n.startswith("DICT_4X4") for n in names)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
