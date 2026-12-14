"""
projection_screen.py - Fit the projected interface onto the whiteboard.

ProjectorAutoScreen (automatic, uses the camera)
    1. black frame -> reference image
    2. white dots at known projector positions, one at a time; each dot is
       found in the camera image (difference with the reference)
    3. H_pc (projector -> camera) by DLT from the detected pairs
    4. board corners clicked in the camera (camera calibration) are mapped
       into the projector:  q_i = H_pc^-1 c_i
    5. the interface is pre-distorted into the quadrilateral q (projector.py)

ProjectorAdjustScreen (manual, no camera needed)
    The operator drags the 4 corners of the projected interface with the mouse
    (or moves them with the keys i, j, k, l) until they sit on the corners of
    the whiteboard.

Both screens draw directly in projector pixels (raw_projector = True): the
pre-distortion must not be applied while it is being measured.
"""
import time

import numpy as np

from .. import gfx, ui
from ..geometry import apply_homography, homography_dlt, reprojection_errors
from ..projector import ProjectorMapping, detect_dot
from .base import Screen

WHITE = (255, 255, 255)
GREY = (170, 170, 170)
YELLOW = (0, 220, 255)


def robust_homography(P, C, tol=6.0):
    """RANSAC (exhaustive on 4-point subsets, at most 495 for 12 dots): keep
    the homography explained by the largest number of dots (error < tol
    camera pixels), then refit it by least squares on those inliers. Wrong
    detections (reflections, camera delay) are rejected instead of
    distorting the result. Returns (H, inlier mask) or (None, None)."""
    from itertools import combinations
    from ..geometry import is_convex_quad
    n = len(P)
    best_inl = None
    for idx in combinations(range(n), 4):
        idx = list(idx)
        try:
            H = homography_dlt(P[idx], C[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(H)):
            continue
        inl = reprojection_errors(H, P, C) < tol
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
            if inl.sum() == n:
                break
    if best_inl is None or best_inl.sum() < max(4, n // 2):
        return None, None
    H = homography_dlt(P[best_inl], C[best_inl])
    inl = reprojection_errors(H, P, C) < tol
    if inl.sum() >= best_inl.sum():
        H = homography_dlt(P[inl], C[inl])
        best_inl = inl
    q = apply_homography(H, [[0, 0], [1000, 0], [1000, 1000], [0, 1000]])
    if not is_convex_quad(q):        # a mirrored / degenerate solution
        return None, None
    return H, best_inl


def default_corners(w, h, m=0.06):
    return np.array([[m * w, m * h], [(1 - m) * w, m * h], [(1 - m) * w, (1 - m) * h], [m * w, (1 - m) * h]])


def preview_image(w, h):
    """Test pattern shown in the board while adjusting: grid + numbered corners."""
    img = np.full((h, w, 3), 250, np.uint8)
    for x in range(0, w, 80):
        gfx.line(img, (x, 0), (x, h), (205, 195, 185), 1)
    for y in range(0, h, 80):
        gfx.line(img, (0, y), (w, y), (205, 195, 185), 1)
    gfx.rect(img, 0, 0, w, h, ui.ACCENT, 8)
    for i, (x, y) in enumerate([(40, 40), (w - 40, 40), (w - 40, h - 40), (40, h - 40)]):
        gfx.text(img, str(i + 1), x, y, 1.4, ui.ACCENT2, 3, "cm")
    gfx.text(img, "Fit this rectangle exactly on the whiteboard", w // 2, h // 2 - 20, 1.0, ui.TEXT, 2, "cm")
    gfx.text(img, "drag the corners with the mouse  |  1-4 select, i j k l move (I J K L = x5)",
             w // 2, h // 2 + 25, 0.6, ui.MUTED, 1, "cm")
    gfx.text(img, "ENTER = save    ESC = cancel    r = reset", w // 2, h // 2 + 55, 0.6, ui.MUTED, 1, "cm")
    return img


class ProjectorAutoScreen(Screen):
    title = "Projection area (automatic)"
    show_home = False
    raw_projector = True

    def __init__(self, app):
        super().__init__(app)
        pc = app.cfg["projector"]
        self.settle = float(pc.get("settle_s", 0.8))
        self.radius = int(pc.get("dot_radius", 14))
        pw, ph = app.projmap.pw, app.projmap.ph
        self.dots = [(fx * (pw - 1), fy * (ph - 1)) for fy in pc["grid_y"] for fx in pc["grid_x"]]
        self.phase = "intro"
        self.message = ""
        self.cam_pts = []

    def on_enter(self):
        super().on_enter()
        self.app.force_operator = True
        if self.app.camera is None:
            self.phase, self.message = "failed", "No camera: use the manual adjustment."
        elif not self.app.calib.valid:
            self.phase, self.message = "failed", "Do the camera calibration first (click the 4 board corners)."

    def on_exit(self):
        self.app.force_operator = False

    # ------------------------------------------------------------ sequence
    def start(self):
        self.phase, self.i = "ref", 0
        self.cam_pts = [None] * len(self.dots)
        self._wait()

    def _wait(self):
        self.t0 = time.perf_counter()
        self.frames = []
        self.last_id = self.app.frame_id

    def update(self, dt):
        if self.phase not in ("ref", "dot"):
            return
        if time.perf_counter() - self.t0 < self.settle:
            return
        if self.app.frame is None or self.app.frame_id == self.last_id:
            return
        self.last_id = self.app.frame_id
        self.frames.append(self.app.frame.astype(np.float32))
        if len(self.frames) < 2:
            return
        img = (sum(self.frames) / len(self.frames)).astype(np.uint8)
        if self.phase == "ref":
            self.ref = img
            self.phase = "dot"
        else:
            self.cam_pts[self.i] = detect_dot(img, self.ref)
            self.i += 1
            if self.i >= len(self.dots):
                self.finish()
                return
        self._wait()

    def finish(self):
        pairs = [(p, c) for p, c in zip(self.dots, self.cam_pts) if c is not None]
        self.n_found = len(pairs)
        if len(pairs) < 4:
            self.phase = "failed"
            self.message = ("Only %d/%d dots seen by the camera. Check that the camera sees the "
                            "projection, darken the room, or use the manual adjustment." % (len(pairs), len(self.dots)))
            return
        P = np.array([p for p, _ in pairs])
        C = np.array([c for _, c in pairs])
        H_pc, inl = robust_homography(P, C)               # projector -> camera
        if H_pc is None:
            self.phase = "failed"
            self.message = ("Detected dots are inconsistent (reflections, camera delay?). "
                            "Retry with less light, or use the manual adjustment.")
            return
        self.inliers = inl
        err = reprojection_errors(H_pc, P[inl], C[inl])
        bad = [k for k in range(len(pairs)) if not inl[k]]
        if bad:   # forget the rejected dots for the display
            ok_pairs = [pairs[k] for k in range(len(pairs)) if inl[k]]
            self.cam_pts = [c if any(c is q for _, q in ok_pairs) else None for c in self.cam_pts]
        q = apply_homography(np.linalg.inv(H_pc), self.app.calib.image_points)   # board corners -> projector
        tmp = ProjectorMapping(self.app.projmap.pw, self.app.projmap.ph, self.app.W, self.app.H)
        if not tmp.set_corners(q):
            self.phase = "failed"
            self.message = "The board corners do not form a valid shape in the projector. Use manual adjustment."
            return
        self.q, self.H_pc = q, H_pc
        self.err = float(err.mean())
        self.preview = tmp
        self.phase = "done"
        self.n_found = int(inl.sum())
        self.message = "%d/%d dots used (%d rejected), mean error %.1f px" % (
            int(inl.sum()), len(self.dots), len(pairs) - int(inl.sum()), self.err)

    def accept(self):
        pm = self.app.projmap
        pm.set_corners(self.q)
        pm.enabled = True
        pm.info = {"dots_found": self.n_found, "dots": len(self.dots), "mean_error_px": round(self.err, 2)}
        pm.save(self.app.proj_path)
        self.app.notify("Interface fitted to the whiteboard")
        self.app.pop()

    def manual(self):
        self.app.replace(ProjectorAdjustScreen(self.app, getattr(self, "q", None)))

    # ------------------------------------------------------------ events
    def on_click(self, kind, pos):
        if self.phase == "intro":
            self.start() if kind == "left" else self.app.pop()
        elif self.phase in ("ref", "dot"):
            if kind == "right":
                self.app.pop()
        elif self.phase == "done":
            self.accept() if kind == "left" else self.manual()
        else:   # failed
            if kind == "left" and self.app.camera is not None and self.app.calib.valid:
                self.start()
            else:
                self.manual()

    def on_key(self, code):
        if code == 13:
            self.on_click("left", None)
            return True
        if code == 27:
            self.app.pop()
            return True
        return False

    # ------------------------------------------------------------ drawing
    def draw_projector(self, out):
        out[:] = 0
        W, H = out.shape[1], out.shape[0]
        cx, cy = W // 2, H // 2
        if self.phase == "intro":
            gfx.text(out, "AUTOMATIC PROJECTION CALIBRATION", cx, cy - 90, 1.0, WHITE, 2, "cm")
            gfx.text(out, "White dots will be projected one by one and found by the camera.",
                     cx, cy - 40, 0.65, GREY, 1, "cm")
            gfx.text(out, "Do not stand in front of the board, keep the camera still.", cx, cy - 10, 0.65, GREY, 1, "cm")
            gfx.text(out, "NEXT = start      PREVIOUS = cancel", cx, cy + 40, 0.75, YELLOW, 1, "cm")
        elif self.phase == "dot":
            x, y = self.dots[self.i]
            gfx.fill_circle(out, x, y, self.radius, WHITE)
        elif self.phase == "done":
            self.preview.warp(np.full((self.app.H, self.app.W, 3), 120, np.uint8), out)
            gfx.polyline(out, self.q, YELLOW, 3, closed=True)
            for (x, y), c in zip(self.dots, self.cam_pts):
                gfx.cross(out, x, y, 8, (80, 220, 80) if c is not None else (60, 60, 230), 2)
            gfx.text(out, self.message, cx, 30, 0.6, WHITE, 1, "cm")
            gfx.text(out, "The grey area must cover exactly the whiteboard.", cx, H - 70, 0.65, WHITE, 1, "cm")
            gfx.text(out, "NEXT = accept      PREVIOUS = adjust manually", cx, H - 35, 0.7, YELLOW, 1, "cm")
        elif self.phase == "failed":
            for k, line in enumerate(gfx.wrap(self.message, W - 200, 0.65, 1)):
                gfx.text(out, line, cx, cy - 40 + 32 * k, 0.65, (120, 160, 255), 1, "cm")
            gfx.text(out, "NEXT = retry      PREVIOUS = manual adjustment", cx, cy + 80, 0.7, YELLOW, 1, "cm")
        # "ref" phase: completely black

    def render_operator(self, img, frame):
        if self.app.calib.valid:
            gfx.polyline(img, self.app.calib.image_points, (255, 0, 255), 2, closed=True)
        for c in self.cam_pts:
            if c is not None:
                gfx.cross(img, c[0], c[1], 7, (0, 255, 0), 2)
        gfx.blend_rect(img, 0, 0, img.shape[1], 28, (0, 0, 0), 0.6)
        txt = {"intro": "press NEXT to start", "ref": "measuring black reference...",
               "dot": "dot %d / %d" % (getattr(self, "i", 0) + 1, len(self.dots)),
               "done": self.message, "failed": "failed"}[self.phase]
        gfx.text(img, "PROJECTION: " + txt, 8, 14, 0.55, (0, 255, 255), 1, "lm")
        return True

    def draw_title(self, img):
        pass


class ProjectorAdjustScreen(Screen):
    title = "Projection area (manual)"
    show_home = False
    raw_projector = True

    def __init__(self, app, start=None):
        super().__init__(app)
        pm = app.projmap
        if start is not None:
            self.corners = np.array(start, float)
        elif pm.corners is not None:
            self.corners = pm.corners.copy()
        else:
            self.corners = default_corners(pm.pw, pm.ph)
        self.sel = 0
        self.drag = False
        self.preview = preview_image(app.W, app.H)
        self.tmp = ProjectorMapping(pm.pw, pm.ph, app.W, app.H)
        self.tmp.set_corners(self.corners)

    def _update(self):
        if not self.tmp.set_corners(self.corners):
            self.app.notify("Corners must form a convex shape (order 1-2-3-4 clockwise)")

    def move(self, dx, dy):
        self.corners[self.sel] += (dx, dy)
        self._update()

    def save(self):
        pm = self.app.projmap
        if not pm.set_corners(self.corners):
            self.app.notify("Invalid shape")
            return
        pm.enabled = True
        pm.info = {"manual": True}
        pm.save(self.app.proj_path)
        self.app.notify("Projection area saved")
        self.app.pop()

    def on_projector_mouse(self, event, x, y, flags):
        import cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            d = np.hypot(self.corners[:, 0] - x, self.corners[:, 1] - y)
            self.sel = int(np.argmin(d))
            self.drag = True
            self.corners[self.sel] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.corners[self.sel] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.drag = False
            self.corners[self.sel] = (x, y)
            self._update()
        if self.drag:
            self.tmp.set_corners(self.corners)

    def on_key(self, code):
        steps = {"i": (0, -2), "k": (0, 2), "j": (-2, 0), "l": (2, 0)}
        arrows = {2490368: (0, -2), 2621440: (0, 2), 16777235: (0, -2), 16777237: (0, 2),
                  65362: (0, -2), 65364: (0, 2)}
        if code in arrows:
            self.move(*arrows[code])
            return True
        if 32 <= code < 127:
            ch = chr(code)
            if ch in "1234":
                self.sel = int(ch) - 1
                return True
            if ch.lower() in steps:
                dx, dy = steps[ch.lower()]
                k = 5 if ch.isupper() else 1
                self.move(dx * k, dy * k)
                return True
            if ch == "r":
                self.corners = default_corners(self.app.projmap.pw, self.app.projmap.ph)
                self._update()
                return True
        if code == 13:
            self.save()
            return True
        if code == 27:
            self.app.pop()
            return True
        return False

    def on_click(self, kind, pos):
        # remote: NEXT = select the next corner, PREVIOUS = cancel
        if kind == "left":
            self.sel = (self.sel + 1) % 4
        else:
            self.app.pop()

    def draw_projector(self, out):
        self.tmp.warp(self.preview, out)
        for i, (x, y) in enumerate(self.corners):
            if i == self.sel:
                gfx.fill_circle(out, x, y, 14, ui.ACCENT2)
            gfx.ring(out, x, y, 16, WHITE, 3)
            gfx.text(out, str(i + 1), x + 22, y - 18, 0.8, YELLOW, 2, "lm")

    def draw_title(self, img):
        pass
