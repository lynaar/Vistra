"""
camera.py - Camera acquisition.

OpenCV's VideoCapture is used ONLY to read frames from the webcam (allowed by
the project rules). A background thread keeps grabbing so that the
application always processes the most recent frame (no buffering lag).

FakeCamera synthesises a camera image of the board seen in perspective, with
a green marker that follows the mouse. It lets the whole pipeline
(detection -> calibration -> mapping) be developed and tested without the
real hardware:  python main.py --fake-camera
"""
import sys
import threading
import time

import cv2
import numpy as np

from .geometry import apply_homography, homography_dlt
from .imgproc import box_downsample


class Camera:
    def __init__(self, ccfg): #ouvrir la caméra avec les paramètres de configuration
        backend = ccfg.get("backend", "auto")
        api = {
            "dshow": cv2.CAP_DSHOW, 
            "msmf": cv2.CAP_MSMF,
            "v4l2": cv2.CAP_V4L2,
        }.get(
            backend,
            cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            )
        src = ccfg.get("index", 0) #premiere cam detecter
        # an integer = local webcam (also a phone used as webcam with DroidCam /
        # Iriun); a string = stream URL (e.g. "http://192.168.1.20:8080/video"
        # with the IP Webcam app on Android)

        #ouvrir la caméra avec les paramètres de configuration
        if isinstance(src, str) and not src.strip().isdigit():
            self.cap = cv2.VideoCapture(src) #url de la caméra
        else:
            self.cap = cv2.VideoCapture(int(src), api)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(src))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(ccfg.get("width", 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(ccfg.get("height", 480)))
        try:
            self.cap.set(cv2.CAP_PROP_FPS, int(ccfg.get("fps", 30)))
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) #pas de liste d'attente, on prend la dernière image disponible
            if ccfg.get("exposure") is not None:        # lock the exposure (optional)
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # 0.25 = manual (V4L2/DSHOW)
                self.cap.set(cv2.CAP_PROP_EXPOSURE, float(ccfg["exposure"]))
        except Exception:
            pass
        self.flip = bool(ccfg.get("flip_horizontal", False))
        self.ok = self.cap.isOpened()
        self.frame = None
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = self.ok

        #lancer un thread pour lire les images de la caméra en arrière-plan, afin d'éviter les retards de traitement
        if self.ok:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            t0 = time.time()
            while self.frame is None and time.time() - t0 < 3.0:
                time.sleep(0.02)
            self.ok = self.frame is not None

    #recupere les images de la camera
    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.flip: #f[hauteur, largeur, canaux] inverse l'image horizontalement si flip est True
                f = f[:, ::-1].copy()
            # phone cameras often send 1280x720 or 1920x1080: bring every frame
            # back to about 640 px wide (box filter), so that the processing
            # time and the area thresholds stay the same whatever the camera
            full = f #reduction image for mediapipe
            k = f.shape[1] // 640 #1=largeur de l'image / 640
            if k >= 2:
                f = box_downsample(f, k) #reduction d'image par un facteur k (box filter)
            with self.lock:
                self.frame = f
                self.frame_full = full          # full resolution (for MediaPipe)
                self.frame_id += 1

    def read(self): # derniere image reduite pour detection 
        """Return (frame, frame_id) of the latest captured image."""
        with self.lock:
            return self.frame, self.frame_id

    def read_full(self): #image originale pour mediapipe
        """(image at the camera's full resolution, frame_id) of the latest frame."""
        with self.lock:
            return getattr(self, "frame_full", None), self.frame_id

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

#simulation camera test sans materiel
class FakeCamera:
    """Synthetic camera for testing (perspective view of the board)."""

    def __init__(self, board_w_mm, board_h_mm, width=640, height=480):
        self.w, self.h = width, height #dimensions de l'image réduite
        self.W, self.H = board_w_mm, board_h_mm #physique
        # true positions of the board corners in the synthetic image
        self.true_corners = np.array([[118, 74], [548, 98], [584, 404], [86, 386]], float)
        board = np.array([[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]], float)
        self.H_true = homography_dlt(board, self.true_corners)    # calcule la transformation entre les coordonnées physiques du tableau et sa représentation
        self.marker = None
        self.frame_id = 0
        self.ok = True
        self.rng = np.random.default_rng(0)
        # static background: grey wall + white board (cv2.fillConvexPoly is
        # only used here, in this test utility)
        bg = np.full((height, width, 3), 95, np.uint8)
        bg[:, :, 0] = np.linspace(80, 120, width).astype(np.uint8)[None, :]
        cv2.fillConvexPoly(bg, self.true_corners.astype(np.int32), (225, 228, 230))
        cv2.fillConvexPoly(bg, np.array([[20, 420], [70, 420], [60, 470], [15, 470]], np.int32),
                           (90, 140, 200))   # a skin-like distractor
        self.background = bg

    def set_projector(self, pw, ph):
        """Simulated projector that lights an area LARGER than the board
        (the whole wall), seen in perspective by the camera."""
        corners_cam = np.array([[28, 12], [628, 34], [634, 472], [8, 460]], float)
        proj = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], float)
        self.H_pc_true = homography_dlt(proj, corners_cam)          # projector -> camera
        Hinv = np.linalg.inv(self.H_pc_true)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        w = Hinv[2, 0] * xx + Hinv[2, 1] * yy + Hinv[2, 2]
        u = np.rint((Hinv[0, 0] * xx + Hinv[0, 1] * yy + Hinv[0, 2]) / w).astype(np.int64)
        v = np.rint((Hinv[1, 0] * xx + Hinv[1, 1] * yy + Hinv[1, 2]) / w).astype(np.int64)
        ok = (u >= 0) & (u < pw) & (v >= 0) & (v < ph)
        self._cam_idx = (yy[ok] * self.w + xx[ok]).astype(np.int64)
        self._proj_idx = (v[ok] * pw + u[ok]).astype(np.int64)
        self._albedo = self.background.reshape(-1, 3)[self._cam_idx].astype(np.float32) / 255.0
        self.projected = None

    def set_projection(self, img):
        self.projected = img

    def set_marker_board(self, X, Y):
        self.marker = None if X is None else (X, Y)

    def read(self):
        if not hasattr(self, "_noisy"):
            # a few pre-computed noisy backgrounds, used in turn (fast)
            self._noisy = []
            for _ in range(6):
                n = self.rng.integers(-6, 7, self.background.shape, dtype=np.int16)
                self._noisy.append(np.clip(self.background.astype(np.int16) + n, 0, 255).astype(np.uint8))
        f = self._noisy[self.frame_id % len(self._noisy)].copy()
        if getattr(self, "projected", None) is not None:
            # camera = ambient light (dimmed) + projected light x surface albedo
            fv = f.reshape(-1, 3)
            amb = fv[self._cam_idx].astype(np.float32)
            lit = self.projected.reshape(-1, 3)[self._proj_idx].astype(np.float32)
            fv[self._cam_idx] = np.minimum(255.0, 0.45 * amb + 0.8 * lit * self._albedo).astype(np.uint8)
        if self.marker is not None:
            x, y = apply_homography(self.H_true, [self.marker])[0]
            r = 8.5
            x0, x1 = max(0, int(x - r - 1)), min(self.w, int(x + r + 2))
            y0, y1 = max(0, int(y - r - 1)), min(self.h, int(y + r + 2))
            if x1 > x0 and y1 > y0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                f[y0:y1, x0:x1][(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = (60, 200, 40)
        self.frame_id += 1
        return f, self.frame_id

    def release(self):
        pass
