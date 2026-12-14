"""
calibration_screen.py - Camera calibration and its validation.

1. CalibrationScreen
   The projector shows numbered L-shaped markers in the 4 corners of the
   projected area. In the operator (camera) window, the operator clicks the
   4 corners in the order TL, TR, BR, BL. The homography image -> board is
   estimated (DLT), a grid of the board is re-projected over the camera
   image to check it visually, and the result is saved in calibration.json.

2. ValidationScreen
   Targets are projected at known board positions. The user puts the marker
   on each target and presses NEXT: the detected position (through the full
   pipeline detection -> homography) is compared with the true position.
   Mean / max error in millimetres is displayed and stored.
"""
import numpy as np

from .. import gfx, ui
from .base import Screen

CORNER_NAMES = ["1 top-left", "2 top-right", "3 bottom-right", "4 bottom-left"]


class CalibrationScreen(Screen):
    """The camera image is shown LARGE in the main window: the operator clicks
    the 4 whiteboard corners directly on it (the small operator window still
    accepts clicks too)."""
    title = "Camera calibration"
    show_home = False
    raw_projector = True          # no pre-distortion while calibrating

    def __init__(self, app):
        super().__init__(app)
        self.points = []
        self.message = ""
        self.computed = False
        self.cam_rect = None      # where the camera image is drawn (x0, y0, x1, y1)
        self._idx = None

    def build(self):
        cx = self.W // 2
        y = self.H - ui.STATUS_H - 66
        self.buttons.append(ui.Button((cx - 340, y, cx - 120, y + 52), "Undo point", self.undo, scale=0.65))
        self.buttons.append(ui.Button((cx - 110, y, cx + 110, y + 52), "Accept", self.accept, scale=0.65,
                                      enabled=self.computed))
        self.buttons.append(ui.Button((cx + 120, y, cx + 340, y + 52), "Cancel", self.cancel, scale=0.65))

    def on_enter(self):
        super().on_enter()
        if self.app.camera is None:
            self.message = "No camera available: start without --sim to calibrate."

    def animated(self):
        return True               # live camera image

    # ------------------------------------------------------------ actions
    def undo(self):
        if self.points:
            self.points.pop()
        self.computed = False
        self.message = ""
        self.rebuild()

    def cancel(self):
        self.app.pop()

    def accept(self):
        if not self.computed:
            self.app.notify("Click the 4 corners of the board on the camera image first", 4)
            return
        self.app.calib.compute(self.points)
        self.app.calib.save(self.app.calib_path)
        self.app.pointer.lose()
        self.app.notify("Calibration saved")
        self.app.replace(ValidationScreen(self.app))

    def on_operator_click(self, x, y):
        if len(self.points) < 4:
            self.points.append((float(x), float(y)))
        if len(self.points) == 4 and not self.computed:
            # trial computation (not yet applied) to show the residual
            from ..calibration import Calibration
            c = Calibration(self.app.calib.W, self.app.calib.H, self.W, self.H)
            ok, msg = c.compute(self.points)
            self.computed = ok
            self.trial = c if ok else None
            self.message = msg if ok else "ERROR: " + msg + " - press Undo"
        self.rebuild()
        return True

    def on_projector_mouse(self, event, x, y, flags):
        """Mouse in the main window: click on the big camera image."""
        import cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            b = self.hit((x, y))
            if b is not None:
                b.action()
                return
            r = self.cam_rect
            if r is not None and r[0] <= x < r[2] and r[1] <= y < r[3] and self.app.frame is not None:
                fh, fw = self.app.frame.shape[:2]
                fx = (x - r[0]) * fw / (r[2] - r[0])
                fy = (y - r[1]) * fh / (r[3] - r[1])
                self.on_operator_click(fx, fy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.undo()

    def on_key(self, code):
        if code in (ord("u"), 8):
            self.undo()
            return True
        if code == 13:
            self.accept()
            return True
        if code == 27:
            self.cancel()
            return True
        return False

    # remote buttons: NEXT = accept, PREVIOUS = undo / cancel
    def on_click(self, kind, pos):
        b = self.hit(pos)
        if b is not None and kind == "left":
            b.action()
        elif kind == "left":
            self.accept()
        elif self.points:
            self.undo()
        else:
            self.cancel()

    # ------------------------------------------------------------ drawing
    def _scaled(self, img, w, h):
        """Nearest-neighbour resize with a cached index table (fast)."""
        key = (img.shape[0], img.shape[1], w, h)
        if self._idx is None or self._idx[0] != key:
            ys = ((np.arange(h) + 0.5) * img.shape[0] / h).astype(np.int64)
            xs = ((np.arange(w) + 0.5) * img.shape[1] / w).astype(np.int64)
            self._idx = (key, ys, xs)
        _, ys, xs = self._idx
        return img[ys][:, xs]

    def draw(self, img):
        img[:] = (25, 18, 12)
        n = len(self.points)
        cx = self.W // 2
        gfx.text(img, "CAMERA CALIBRATION", cx, 26, 0.9, (255, 255, 255), 2, "cm")
        if n < 4:
            msg = "Click corner %s of the WHITEBOARD on the camera image below" % CORNER_NAMES[n]
        else:
            msg = "Check the grid on the board, then ENTER or NEXT = accept   (right click = undo)"
        if self.message.startswith("ERROR"):
            msg = self.message
        gfx.text(img, msg, cx, 58, 0.62, (90, 90, 255) if msg.startswith("ERROR") else (0, 220, 255), 1, "cm")
        frame = self.app.frame
        if frame is None:
            gfx.text(img, self.message or "Waiting for the camera...", cx, self.H // 2, 0.8, (200, 200, 200), 1, "cm")
            self.cam_rect = None
            return
        view = frame.copy()
        self.render_operator(view, frame)          # crosses, polygon, grid
        top, bottom = 78, self.H - ui.STATUS_H - 78
        fh, fw = frame.shape[:2]
        s = min((self.W - 40) / fw, (bottom - top) / fh)
        w, h = int(fw * s), int(fh * s)
        x0, y0 = (self.W - w) // 2, top + (bottom - top - h) // 2
        img[y0:y0 + h, x0:x0 + w] = self._scaled(view, w, h)
        gfx.rect(img, x0 - 2, y0 - 2, x0 + w + 2, y0 + h + 2, ui.ACCENT, 2)
        self.cam_rect = (x0, y0, x0 + w, y0 + h)

    def draw_projector(self, out):
        np.copyto(out, self.app.canvas)            # the interface, without pre-distortion

    def draw_title(self, img):
        pass

    def render_operator(self, img, frame):
        """Overlay on the camera image: clicked points and re-projected grid."""
        for i, p in enumerate(self.points):
            gfx.cross(img, p[0], p[1], 10, (0, 0, 255), 2)
            gfx.text(img, str(i + 1), p[0] + 8, p[1] - 8, 0.6, (0, 0, 255), 2, "lb")
        if len(self.points) >= 2:
            gfx.polyline(img, self.points, (0, 200, 255), 2, closed=len(self.points) == 4)
        if self.computed and getattr(self, "trial", None) is not None:
            c = self.trial
            for k in range(1, 10):
                a = c.board_to_image([[c.W * k / 10, 0], [c.W * k / 10, c.H]])
                gfx.line(img, a[0], a[1], (255, 255, 0), 1)
                a = c.board_to_image([[0, c.H * k / 10], [c.W, c.H * k / 10]])
                gfx.line(img, a[0], a[1], (255, 255, 0), 1)
        n = len(self.points)
        txt = ("click corner %s" % CORNER_NAMES[n]) if n < 4 else "ENTER/NEXT = accept, u = undo"
        gfx.blend_rect(img, 0, 0, img.shape[1], 28, (0, 0, 0), 0.6)
        gfx.text(img, "CALIBRATION: " + txt, 8, 14, 0.55, (0, 255, 255), 1, "lm")
        return True


class ValidationScreen(Screen):
    title = "Calibration validation"
    show_home = False
    FRACTIONS = [(0.5, 0.5), (0.15, 0.18), (0.85, 0.18), (0.85, 0.82), (0.15, 0.82)]

    def __init__(self, app):
        super().__init__(app)
        c = app.calib
        self.targets = [(fx * c.W, fy * c.H) for fx, fy in self.FRACTIONS]
        self.results = []          # (target, measured or None)
        self.i = 0

    def build(self):
        if self.i >= len(self.targets):
            cx, y = self.W // 2, self.cy1 - 90
            self.buttons.append(ui.Button((cx - 230, y, cx - 10, y + 60), "Repeat", self.repeat, scale=0.7))
            self.buttons.append(ui.Button((cx + 10, y, cx + 230, y + 60), "Done", self.app.pop, scale=0.7))

    def repeat(self):
        self.results, self.i = [], 0
        self.rebuild()

    def measure(self):
        p = self.app.pointer
        if p.raw is None or not p.tracked:
            self.app.notify("Marker not detected - target skipped")
            return None
        # use the unfiltered position (filter lag must not bias the test)
        return self.app.calib.screen_to_board(*p.raw)

    def on_click(self, kind, pos):
        if self.i >= len(self.targets):
            b = self.hit(pos)
            if b is not None and kind == "left":
                b.action()
            elif kind == "right":
                self.app.pop()
            return
        if kind == "left":
            self.results.append((self.targets[self.i], self.measure()))
            self.i += 1
            if self.i >= len(self.targets):
                self.finish()
            self.rebuild()
        else:
            self.app.pop()

    def finish(self):
        errs = [np.hypot(m[0] - t[0], m[1] - t[1]) for t, m in self.results if m is not None]
        if errs:
            v = {"n": len(errs), "mean_mm": float(np.mean(errs)), "max_mm": float(np.max(errs)),
                 "rms_mm": float(np.sqrt(np.mean(np.square(errs))))}
            self.app.calib.validation = v
            self.app.calib.save(self.app.calib_path)

    def draw(self, img):
        c = self.app.calib
        img[:] = (30, 30, 30)
        if self.i < len(self.targets):
            X, Y = self.targets[self.i]
            u, v = c.board_to_screen(X, Y)
            for r in (40, 26, 12):
                gfx.ring(img, u, v, r, (0, 220, 255), 3)
            gfx.cross(img, u, v, 50, (0, 220, 255), 1)
            gfx.text(img, "Target %d / %d : place the marker on the centre and press NEXT"
                     % (self.i + 1, len(self.targets)), self.W // 2, 40, 0.75, (255, 255, 255), 1, "cm")
            gfx.text(img, "board position X = %.0f mm, Y = %.0f mm" % (X, Y),
                     self.W // 2, 75, 0.6, (200, 200, 200), 1, "cm")
        else:
            gfx.text(img, "Validation results", self.W // 2, 60, 1.0, (255, 255, 255), 2, "cm")
            y = 120
            for k, (t, m) in enumerate(self.results):
                if m is None:
                    s = "target %d  (%.0f, %.0f) mm : not detected" % (k + 1, t[0], t[1])
                else:
                    e = np.hypot(m[0] - t[0], m[1] - t[1])
                    s = "target %d  (%.0f, %.0f) mm -> measured (%.0f, %.0f) mm   error %.1f mm" % (
                        k + 1, t[0], t[1], m[0], m[1], e)
                gfx.text(img, s, self.W // 2, y, 0.62, (220, 220, 220), 1, "cm")
                y += 36
            v = c.validation
            if v:
                gfx.text(img, "mean %.1f mm   RMS %.1f mm   max %.1f mm" % (v["mean_mm"], v["rms_mm"], v["max_mm"]),
                         self.W // 2, y + 20, 0.85, (240, 200, 120), 2, "cm")
            for t, m in self.results:
                u, vv = c.board_to_screen(*t)
                gfx.ring(img, u, vv, 12, (0, 220, 255), 2)
                if m is not None:
                    mu, mv = c.board_to_screen(*m)
                    gfx.line(img, (u, vv), (mu, mv), (90, 90, 255), 2)
                    gfx.fill_circle(img, mu, mv, 5, (90, 90, 255))

    def draw_title(self, img):
        pass
