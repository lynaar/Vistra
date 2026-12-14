"""
mp_hand.py - Optional hand detection with MediaPipe Hand Landmarker.

MediaPipe (Google) detects the hand with a pre-trained neural network and
returns 21 landmarks per hand (0 = wrist, 1-4 thumb, 5-8 index, 9-12 middle,
13-16 ring, 17-20 pinky). The pointer is landmark 8 = tip of the index finger.
Use of this library was allowed by the supervisor; our own NumPy pipeline
(colour marker / skin) stays available.

The model file (hand_landmarker.task, about 8 MB) is downloaded automatically
the first time into models/ (internet needed once). It can also be downloaded
by hand from one of MODEL_URLS and copied into the models/ folder.
"""
import os
import time
import urllib.request

import numpy as np

MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task",
]
INDEX_TIP = 8


def download_model(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    last = None
    for url in MODEL_URLS:
        try:
            tmp = path + ".part"
            with urllib.request.urlopen(url, timeout=15) as r, open(tmp, "wb") as f:   # never blocks forever
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) > 1_000_000:          # a real model, not an error page
                os.replace(tmp, path)
                return True
            os.remove(tmp)
        except Exception as e:                         # network error -> next URL
            last = e
    raise RuntimeError("could not download the MediaPipe model (%s). Download it by hand "
                       "from %s and copy it to %s" % (last, MODEL_URLS[0], path))


class MediaPipeHand:
    def __init__(self, model_path, min_conf=0.35):
        import mediapipe as mp            # optional dependency: pip install mediapipe
        if not os.path.exists(model_path):
            download_model(model_path)
        vision = mp.tasks.vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.mp = mp
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.landmarks = None             # 21 (x, y) points of the last hand, in pixels

    def detect(self, frame_bgr):
        """Return (x, y) of the index fingertip in pixels, or None."""
        rgb = np.ascontiguousarray(frame_bgr[..., ::-1])          # BGR -> RGB
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self.t0) * 1000)
        if ts <= self.last_ts:                                     # must increase strictly
            ts = self.last_ts + 1
        self.last_ts = ts
        res = self.landmarker.detect_for_video(img, ts)
        if not res.hand_landmarks:
            self.landmarks = None
            return None
        h, w = frame_bgr.shape[:2]
        self.landmarks = [(p.x * w, p.y * h) for p in res.hand_landmarks[0]]
        return self.landmarks[INDEX_TIP]
