"""
config.py - Loading / saving of the application configuration (JSON).

All tunable parameters (camera, display, board size, detection thresholds,
remote key codes, interaction options) live in config.json so that nothing
has to be changed in the source code during the demonstration.
"""
import copy
import json
import os

DEFAULTS = {
    "camera": {
        "index": 0,            # OpenCV camera index (0 = first webcam)
        "width": 640,
        "height": 480,
        "backend": "auto",     # "auto", "dshow" (Windows), "msmf", "v4l2"
        "flip_horizontal": False,
        "fps": 30,             # requested frame rate (more = fewer gaps when writing)
        "exposure": None       # None = camera auto; a number (e.g. -6 on Windows,
                               # 100 on Linux) locks the exposure: avoids white-out
                               # of the marker / hand under the bright projection
    },
    "display": {
        "width": 1280,         # resolution of the projected interface (pixels)
        "height": 720,
        "fullscreen": True,
        "brightness": 1.0,     # 0.3-1.0: dim the projection (keys [ and ]) if the camera is dazzled
        "window_x": 0,         # x offset of the projector screen (e.g. 1920 if
        "window_y": 0          # the projector is the 2nd monitor on the right)
    },
    "board": {
        # Physical size of the projected area on the whiteboard (millimetres).
        # The world frame origin is the upper-left corner of this area.
        "width_mm": 1600.0,
        "height_mm": 900.0
    },
    "detection": {
        "method": "color",     # "color" (marker), "skin" (bare hand) or "mediapipe"
        "mediapipe_model": "models/hand_landmarker.task",
        "downscale": 2,        # processing at 1/2 resolution (box filter)
        # HSV ranges in OpenCV convention (H 0..179, S,V 0..255).
        # Several ranges are OR-ed. If Hmin > Hmax the hue range wraps (red).
        "hsv_ranges": [[[40, 90, 70], [85, 255, 255]]],
        # Skin model in YCrCb (classic Chai & Ngan thresholds)
        "ycrcb_range": [[0, 135, 85], [255, 180, 135]],
        "open_size": 3,        # opening kernel (removes isolated noise)
        "close_size": 5,       # closing kernel (fills holes in the blob)
        "min_area": 15,        # in full-resolution pixels (640x480 frame)
        "max_area": 100000,
        "roi_margin": 120,     # search window around last position (pixels)
        "confirm_frames": 2,   # detections needed before pointer appears
        "lost_frames": 10,     # frames during which last position is kept
        "fingertip": "centroid"  # "centroid", "top" or "extreme" (fingertip of a hand)
    },
    "filter": {                # One Euro filter (pointer smoothing)
        "type": "kalman",      # "kalman" or "one_euro"
        "kalman_q": 4000.0,    # Kalman: random acceleration of the hand (px/s^2)
        "kalman_r": 6.0,       # Kalman: measurement noise of the detection (px)
        "min_cutoff": 1.5,
        "beta": 0.06,
        "d_cutoff": 1.0
    },
    "remote": {
        # cv2.waitKeyEx() codes. "Next" -> left click, "Previous" -> right click.
        # Windows: PageDown=2228224 PageUp=2162688 Right=2555904 Left=2424832
        # Linux Qt: PageDown=16777239 PageUp=16777238 Right=16777236 Left=16777234
        # Linux GTK: PageDown=65366 PageUp=65365 Right=65363 Left=65361
        # macOS: PageDown=63277 PageUp=63276 Right=63235 Left=63234
        "left_click_keys": [2228224, 16777239, 65366, 63277,
                            2555904, 16777236, 65363, 63235],
        "right_click_keys": [2162688, 16777238, 65365, 63276,
                             2424832, 16777234, 65361, 63234],
        "source": "opencv"     # "opencv" (window focus) or "pynput" (global)
    },
    "projector": {
        # automatic projection-area calibration: white dots projected one by
        # one at these fractions of the projector frame
        "grid_x": [0.1, 0.37, 0.63, 0.9],
        "grid_y": [0.12, 0.5, 0.88],
        "dot_radius": 14,
        "settle_s": 1.3        # waiting time per dot (camera latency)
    },
    "interaction": {
        "threaded_detection": True,   # detection in a background thread (smooth cursor)
        "mouse_click_at_pointer": True,  # no remote: the mouse buttons click AT THE
                               # camera pointer (the physical mouse position is ignored)
        "dwell_click": False,  # hover on a button to click it
        "dwell_time": 1.3,
        "operator_window": True  # show the camera window on the laptop
    },
    "os_mouse": {
        # The tracked pointer drives the real Windows mouse (cursor + clicks
        # from NEXT / PREVIOUS):
        #   "auto"   : only when the focus is outside our window (file dialog,
        #              PowerPoint, browser...)  <- default
        #   "always" : the cursor always follows the pointer
        #   "off"    : never          (key 'o' cycles the three modes)
        "mode": "auto",
        "min_move_px": 6      # the real cursor ignores moves smaller than this (anti-jitter)
    },
    "paths": {
        "calibration": "calibration.json",
        "images": "assets/images",
        "documents": "assets/documents",
        "lesson": "assets/lesson.json",
        "drawings": "drawings"
    }
}


def deep_merge(base, override):
    """Return a copy of `base` recursively updated with `override`."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path):
    """Load config.json (missing keys are taken from DEFAULTS)."""
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, json.load(f))
    cfg["_path"] = os.path.abspath(path)
    cfg["_root"] = os.path.dirname(os.path.abspath(path))
    return cfg


def save_config(cfg):
    data = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(cfg["_path"], "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def resolve(cfg, rel):
    """Resolve a path relative to the project root."""
    return rel if os.path.isabs(rel) else os.path.join(cfg["_root"], rel)