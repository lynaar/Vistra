"""
Smart Interactive Whiteboard - entry point.

Usage
    python main.py                 # camera + projector (normal use)
    python main.py --windowed      # not fullscreen (development)
    python main.py --fake-camera   # synthetic camera, the mouse plays the hand
    python main.py --sim           # no camera, pointer = mouse
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from whiteboard.app import App               # noqa: E402
from whiteboard.config import load_config    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Smart Interactive Whiteboard")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--camera", help="camera index (0, 1, ...) or phone stream URL (overrides config)")
    ap.add_argument("--sim", action="store_true", help="no camera: the mouse is the pointer")
    ap.add_argument("--fake-camera", action="store_true", help="synthetic camera for testing")
    ap.add_argument("--windowed", action="store_true", help="do not use fullscreen")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.camera is not None:
        cfg["camera"]["index"] = int(args.camera) if args.camera.isdigit() else args.camera
    app = App(cfg, sim=args.sim, fake_camera=args.fake_camera, windowed=args.windowed)
    app.run()


if __name__ == "__main__":
    main()
