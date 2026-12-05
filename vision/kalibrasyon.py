"""
LUPUS - Kamera kalibrasyonu (satranc tahtasi)

saha_kiti.py'nin urettigi kalibrasyon_tahtasi_A4.pdf ile kullanin (9 x 6 ic kose, kare 25 mm).
Cikti: calib.npz (camera_matrix, dist_coeffs, image_size) -> aruco_reader.py --calib calib.npz

Canli:   python kalibrasyon.py --camera 0 --width 1280 --height 720
         SPACE = kareyi al (tahta bulunduysa), q = bitir ve hesapla. 15-25 kare yeterli.
Klasor:  python kalibrasyon.py --images kareler/

Ipuclari: Tahtayi farkli acilarda, goruntunun her kosesinde, yakin ve uzak tutun.
Kalibrasyon hangi cozunurlukte yapildiysa aruco_reader.py ayni cozunurlukte calismali.
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def find_corners(gray, pattern):
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRIT)
    return ok, corners


def calibrate(obj_pts, img_pts, size):
    rms, K, D, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return rms, K, D


def object_points(pattern, square):
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return objp


def main(argv=None):
    ap = argparse.ArgumentParser(description="LUPUS kamera kalibrasyonu")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--images", help="Goruntu klasoru (jpg/png)")
    ap.add_argument("--cols", type=int, default=9, help="Yatay ic kose sayisi")
    ap.add_argument("--rows", type=int, default=6, help="Dikey ic kose sayisi")
    ap.add_argument("--square", type=float, default=0.025, help="Kare kenari (m)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--save-frames", help="Alinan kareleri bu klasore kaydet")
    ap.add_argument("--out", default="calib.npz")
    args = ap.parse_args(argv)

    pattern = (args.cols, args.rows)
    objp = object_points(pattern, args.square)
    obj_pts, img_pts, size = [], [], None

    if args.images:
        files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) +
                       glob.glob(os.path.join(args.images, "*.png")))
        for f in files:
            gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
            ok, c = find_corners(gray, pattern)
            print(f"{'OK ' if ok else '-- '} {f}")
            if ok:
                obj_pts.append(objp); img_pts.append(c); size = gray.shape[::-1]
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if args.save_frames:
            os.makedirs(args.save_frames, exist_ok=True)
        while True:
            ok_f, frame = cap.read()
            if not ok_f:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, c = find_corners(gray, pattern)
            vis = frame.copy()
            cv2.drawChessboardCorners(vis, pattern, c, ok)
            cv2.putText(vis, f"alinan: {len(img_pts)}  SPACE=al  q=bitir", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ok else (0, 0, 255), 2)
            cv2.imshow("kalibrasyon", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and ok:
                obj_pts.append(objp); img_pts.append(c); size = gray.shape[::-1]
                if args.save_frames:
                    cv2.imwrite(os.path.join(args.save_frames, f"kare_{len(img_pts):02d}.png"), frame)
            elif k == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    if len(img_pts) < 8:
        print(f"Yetersiz kare ({len(img_pts)}). En az 8, tercihen 15-25 kare gerekli.")
        return 1
    rms, K, D = calibrate(obj_pts, img_pts, size)
    np.savez(args.out, camera_matrix=K, dist_coeffs=D, image_size=np.array(size))
    hfov = 2 * np.degrees(np.arctan(size[0] / (2 * K[0, 0])))
    print(f"Kare sayisi : {len(img_pts)}")
    print(f"RMS hata    : {rms:.3f} px  ({'iyi' if rms < 0.5 else 'kabul edilebilir' if rms < 1.0 else 'kotu: tekrar deneyin'})")
    print(f"Cozunurluk  : {size[0]}x{size[1]}")
    print(f"fx, fy      : {K[0, 0]:.1f}, {K[1, 1]:.1f}")
    print(f"Yatay FOV   : {hfov:.1f} derece")
    print(f"{args.out} yazildi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
