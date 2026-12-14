"""
ui.py - Theme, buttons and ink layers (free drawing / annotations).
"""
import math

import numpy as np

from . import gfx
from . import imgproc as ip
from .geometry import apply_homography

# ---------------------------------------------------------------- theme (BGR)
# "Beige" theme: light, warm, low-saturation background. A bright interface
# lights the hand and the marker much better for the camera than a dark one,
# and it keeps clear of the two colour ranges the detector looks for:
#   * marker green (H 40..85)  -> no green anywhere in the interface
#   * skin (YCrCb Cr >= 135)   -> the beige is desaturated enough (Cr ~ 131)
BG = (238, 241, 243)   # very light warm grey (RGB 243,241,238)
GRID_MINOR = (233, 237, 239)   # barely visible grid
GRID_MAJOR = (225, 230, 233)   # 
TOPBAR = (249, 250, 251)   # title / status bar: almost white
TOPBAR_TEXT = (42, 36, 32)
SIDEBAR = (247, 249, 250)   # side panels: almost white
PANEL = (245, 250, 252)       # paper cards (lesson pages, info boxes)
BTN = (240, 247, 250)         # cream button
BTN_HOVER = (250, 238, 226)   # very pale blue when pointed (S~25)
BTN_BORDER = (180, 178, 176)   # soft grey outline
BTN_TEXT = (42, 36, 32)
SHADOW = (176, 172, 170)
SEL_BORDER = (150, 120, 95)   # selected button border (soft, S~94)
HOVER_BORDER = (170, 150, 130)  # hovered button border (S~60)
SEL_FILL = (238, 244, 247)      # fill of a selected colour button (almost white, S~7)
DWELL = (175, 150, 125)       # dwell-click progress bar (S~73)
ACCENT = (190, 110, 25)       # blue
ACCENT2 = (30, 120, 235)      # orange
OK = (190, 110, 25)           # blue (never green: green = marker colour)
WARN = (0, 140, 230)
ERR = (50, 50, 200)
INK = (42, 36, 32)            # text on the beige background
INK_MUTED = (95, 88, 85)
TEXT = (42, 36, 32)           # text on light panels
MUTED = (120, 114, 110)
HEAD = (130, 70, 20)          # titles on light panels
GRID_LINE = (170, 172, 176)   # measurement grids on the background

HAIR = (222, 226, 229)         # hairline separators
LABEL = (120, 105, 92)        # section labels (muted slate)
LOGO = (135, 115, 95)
ICON = (125, 110, 95)         # menu icons (neutral slate)
BADGE = (238, 241, 243)       # round badge behind icons
TOP_H = 64
STATUS_H = 32

PEN_COLORS = [("Black", (30, 30, 30)), ("Red", (40, 40, 220)),
              ("Blue", (200, 90, 20)), ("Purple", (150, 40, 140))]
PEN_SIZES = [("Thin", 3), ("Medium", 7), ("Thick", 14)]


class Button:
    def __init__(self, rect, label, action, fill=None, text_color=None,
                 selected=False, scale=0.75, enabled=True, sub=None, icon=None):
        self.rect = tuple(int(v) for v in rect)    # x0, y0, x1, y1
        self.label = label
        self.action = action
        self.fill = fill
        self.text_color = text_color
        self.selected = selected
        self.scale = scale
        self.enabled = enabled
        self.sub = sub            # optional second line
        self.icon = icon          # optional icon name (see draw_icon)

    def contains(self, pos):
        if pos is None:
            return False
        x0, y0, x1, y1 = self.rect
        return x0 <= pos[0] < x1 and y0 <= pos[1] < y1

    def draw(self, img, hovered=False, dwell=0.0):
        """Light, soft button. A custom `fill` colour is shown only as the
        FRAME (the background stays pale: no coloured light on the hand)."""
        x0, y0, x1, y1 = self.rect
        r = min(18, (y1 - y0) // 3)
        frame = self.fill
        if self.selected and frame is not None:
            fill = SEL_FILL
        elif hovered and self.enabled:
            fill = BTN_HOVER
        else:
            fill = BTN
        for dy, c in ((6, (228, 232, 234)), (4, (218, 222, 225)), (2, (206, 210, 213))):   # soft shadow
            gfx.fill_round_rect(img, x0 + 1, y0 + dy, x1 + 1, y1 + dy, r, c)
        if frame is not None:                                  # colour frame: 3 px, 4 hovered, 6 selected
            border = frame
            t = 6 if self.selected else (4 if hovered else 3)
        elif self.selected:
            border, t = SEL_BORDER, 3
            fill = SEL_FILL
        elif hovered:
            border, t = HOVER_BORDER, 2
        else:
            border, t = BTN_BORDER, 1
        gfx.round_rect(img, x0, y0, x1, y1, r, fill, border, t)
        gfx.blend_rect(img, x0 + r, y0 + t + 1, x1 - r, y0 + (y1 - y0) // 2, (255, 255, 255), 0.18)   # top gloss
        col = BTN_TEXT if self.enabled else INK_MUTED
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if self.icon:                                          # round badge + icon on the left
            br = min(26, (y1 - y0) // 2 - 12)
            bx = x0 + r + br + 8
            gfx.fill_circle(img, bx, cy, br, BADGE)
            gfx.ring(img, bx, cy, br, HAIR, 2)
            draw_icon(img, self.icon, bx, cy, int(br * 1.25), ICON)
            cx = (bx + br + x1) // 2
        if self.sub:
            gfx.text(img, self.label, cx, cy - 4, self.scale, col, 1, "cb")
            gfx.text(img, self.sub, cx, cy + 6, self.scale * 0.65, INK_MUTED, 1, "ct")
        else:
            gfx.text(img, self.label, cx, cy, self.scale, col, 1, "cm")
        if dwell > 0:
            gfx.fill_rect(img, x0 + r, y1 - 6, x0 + r + int((x1 - x0 - 2 * r) * min(dwell, 1.0)), y1 - 2, DWELL)


_ICON_CACHE = {}


def _arc(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def draw_icon(img, kind, cx, cy, T, c):
    """Fine line icon (24x24 grid, 2 px stroke, round ends), drawn at 4x and
    box-filtered down (anti-aliased) with the project's own box_downsample.
    T = side of the icon tile in pixels. Tiles are cached."""
    T = int(T)
    key = (kind, T, tuple(c))
    tile = _ICON_CACHE.get(key)
    if tile is None:
        SS = 4
        N = T * SS
        k = N / 24.0
        cv = np.empty((N, N, 3), np.uint8)
        cv[:] = BADGE
        th = max(2, int(round(1.9 * k)))
        P = lambda pts: [(x * k, y * k) for x, y in pts]
        poly = lambda pts, closed=False: gfx.polyline(cv, P(pts), c, th, closed=closed)
        if kind == "lesson":                                    # open book
            poly([(2.5, 4.5), (9, 4.5), (12, 7), (12, 20), (9, 18), (2.5, 18)], True)
            poly([(21.5, 4.5), (15, 4.5), (12, 7), (12, 20), (15, 18), (21.5, 18)], True)
        elif kind == "draw":                                    # pencil
            poly([(16, 3.5), (20.5, 8), (8, 20.5), (3, 21), (3.5, 16)], True)
            poly([(13.5, 6), (18, 10.5)])
        elif kind == "image":                                   # picture
            gfx.round_rect(cv, 3 * k, 3.5 * k, 21 * k, 20.5 * k, 3 * k, BADGE, c, th)
            gfx.fill_circle(cv, 8.5 * k, 9 * k, 1.7 * k, c)
            poly([(3.5, 17), (9, 12), (13, 16), (16, 13), (20.5, 17.5)])
        elif kind == "doc":                                     # page with a folded corner
            poly([(5.5, 2.5), (14, 2.5), (19.5, 8), (19.5, 21.5), (5.5, 21.5)], True)
            poly([(14, 2.5), (14, 8), (19.5, 8)])
            poly([(8.5, 13), (16.5, 13)]); poly([(8.5, 17), (16.5, 17)])
        elif kind == "settings":                                # sliders
            for y, x in ((6, 8.5), (12, 15), (18, 9.5)):
                poly([(3.5, y), (20.5, y)])
                gfx.fill_circle(cv, x * k, y * k, 2.9 * k, BADGE)
                gfx.ring(cv, x * k, y * k, 2.5 * k, c, th)
        elif kind == "help":                                    # ? in a circle
            gfx.ring(cv, 12 * k, 12 * k, 9.5 * k, c, th)
            poly(_arc(12, 9.5, 2.6, 200, 410, 14) + [(12, 12.4), (12, 14)])
            gfx.fill_circle(cv, 12 * k, 17.3 * k, 1.1 * k, c)
        elif kind == "quit":                                    # power
            poly(_arc(12, 13, 8, -50, 230, 30))
            poly([(12, 3.5), (12, 12)])
        tile = ip.box_downsample(cv, SS)
        _ICON_CACHE[key] = tile
    x0, y0 = int(cx - T // 2), int(cy - T // 2)
    img[y0:y0 + T, x0:x0 + T] = tile


class InkLayer:
    """A layer of freehand strokes.

    background=None -> transparent layer (annotations over a page), else an
    opaque canvas of that colour (drawing board). Strokes are stored as point
    lists so that undo can repaint the layer from scratch.
    """

    def __init__(self, w, h, background=None):
        self.w, self.h = int(w), int(h)
        self.bg = background
        self.img = np.zeros((self.h, self.w, 3), np.uint8)
        self.mask = np.zeros((self.h, self.w), bool)
        self.clear()

    def clear(self):
        self.strokes = []
        self.actions = []          # undo history: ("stroke", None) / ("transform", snapshot)
        self.current = None
        self._reset()

    def _reset(self):
        if self.bg is not None:
            self.img[:] = self.bg
            self.mask[:] = True
        else:
            self.img[:] = 0
            self.mask[:] = False

    # ------------------------------------------------------------ strokes
    def begin(self, color, size, eraser=False):
        self.current = {"color": color, "size": size, "eraser": eraser, "pts": [], "extra": []}
        self.strokes.append(self.current)
        self.actions.append(("stroke", None))

    def add_point(self, x, y):
        s = self.current
        if s is None:
            return
        p = (float(x), float(y))
        if s["pts"]:
            q = s["pts"][-1]
            if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 2.0:
                return
            self._paint(s, q, p)
        else:
            self._paint(s, p, p)
        s["pts"].append(p)

    def end(self):
        if self.current is not None and not self.current["pts"]:
            self.strokes.remove(self.current)
            self.actions.pop()
        self.current = None

    def add_shape(self, color, size, pts, extra=()):
        """Add a geometric shape (polyline + optional extra polylines,
        e.g. the head of an arrow) as one stroke."""
        self.end()
        s = {"color": color, "size": size, "eraser": False,
             "pts": [tuple(map(float, p)) for p in pts],
             "extra": [[tuple(map(float, p)) for p in e] for e in extra]}
        self.strokes.append(s)
        self.actions.append(("stroke", None))
        self._paint_stroke(s)

    # ------------------------------------------------------------ transforms
    def targets(self, which):
        return self.strokes if which == "all" else self.strokes[-1:]

    def center(self, which):
        """Centre of the bounding box of the target strokes."""
        pts = [p for s in self.targets(which) for p in s["pts"] + [q for e in s["extra"] for q in e]]
        if not pts:
            return self.w / 2.0, self.h / 2.0
        a = np.asarray(pts)
        return (a[:, 0].min() + a[:, 0].max()) / 2.0, (a[:, 1].min() + a[:, 1].max()) / 2.0

    def transform(self, M, which="last"):
        """Apply a 3x3 homogeneous transformation (zoom, rotation...) to the
        point lists of the target strokes, then repaint. Working on the
        vector data (not on pixels) makes the transform lossless."""
        self.end()
        targets = self.targets(which)
        if not targets:
            return False
        snapshot = [dict(t, pts=list(t["pts"]), extra=[list(e) for e in t["extra"]]) for t in self.strokes]
        self.actions.append(("transform", snapshot))
        k = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))      # scale factor of M
        for t in targets:
            if t["pts"]:
                t["pts"] = [tuple(p) for p in apply_homography(M, t["pts"])]
            t["extra"] = [[tuple(p) for p in apply_homography(M, e)] for e in t["extra"] if e]
            t["size"] = max(1.0, t["size"] * k)
        self.repaint()
        return True

    # ------------------------------------------------------------ direct manipulation
    def snapshot(self):
        return [dict(t, pts=list(t["pts"]), extra=[list(e) for e in t["extra"]]) for t in self.strokes]

    def pick(self, x, y, tol=22.0):
        """Index of the stroke closest to (x, y) (distance to its segments),
        or None if none is closer than tol pixels. Eraser strokes are ignored."""
        best, best_d = None, tol
        for i, s in enumerate(self.strokes):
            if s.get("eraser"):
                continue
            for path in [s["pts"]] + s.get("extra", []):
                if not path:
                    continue
                a = np.asarray(path, float)
                if len(a) == 1:
                    d = float(np.hypot(a[0, 0] - x, a[0, 1] - y))
                else:
                    p0, p1 = a[:-1], a[1:]
                    v = p1 - p0
                    L2 = np.maximum((v ** 2).sum(1), 1e-9)
                    t = np.clip(((x - p0[:, 0]) * v[:, 0] + (y - p0[:, 1]) * v[:, 1]) / L2, 0, 1)
                    d = float(np.min(np.hypot(p0[:, 0] + t * v[:, 0] - x, p0[:, 1] + t * v[:, 1] - y)))
                d -= s["size"] / 2.0
                if d < best_d:
                    best, best_d = i, d
        return best

    def bbox(self, i):
        s = self.strokes[i]
        a = np.asarray(s["pts"] + [q for e in s["extra"] for q in e], float)
        return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()

    def begin_edit(self, i):
        """Start moving/turning stroke i: remember its original geometry and
        store an undo snapshot."""
        self.end()
        self.actions.append(("transform", self.snapshot()))
        s = self.strokes[i]
        return {"i": i, "pts": list(s["pts"]), "extra": [list(e) for e in s["extra"]], "size": s["size"]}

    def apply_edit(self, edit, M):
        """Set stroke edit['i'] to its ORIGINAL geometry transformed by M
        (so errors do not accumulate frame after frame)."""
        s = self.strokes[edit["i"]]
        s["pts"] = [tuple(p) for p in apply_homography(M, edit["pts"])] if edit["pts"] else []
        s["extra"] = [[tuple(p) for p in apply_homography(M, e)] for e in edit["extra"] if e]
        s["size"] = max(1.0, edit["size"] * float(np.sqrt(abs(np.linalg.det(M[:2, :2])))))
        self.repaint()

    def cancel_edit(self, edit):
        if self.actions and self.actions[-1][0] == "transform":
            self.strokes = self.actions.pop()[1]
            self.repaint()

    def undo(self):
        self.end()
        if not self.actions:
            return False
        kind, data = self.actions.pop()
        if kind == "transform":
            self.strokes = data
        elif self.strokes:
            self.strokes.pop()
        self.repaint()
        return True

    def repaint(self):
        self._reset()
        for s in self.strokes:
            self._paint_stroke(s)

    def _paint_stroke(self, s):
        for path in [s["pts"]] + s.get("extra", []):
            if path:
                self._paint(s, path[0], path[0])
            for a, b in zip(path[:-1], path[1:]):
                self._paint(s, a, b)

    def paint_segment(self, color, size, eraser, p0, p1):
        """Paint one segment directly (used by the document viewer, whose
        strokes are stored in image pixels and drawn in screen pixels)."""
        self._paint({"color": color, "size": size, "eraser": eraser}, p0, p1)

    def _paint(self, s, p0, p1):
        size = s["size"] * (3 if s["eraser"] else 1)
        reg = gfx.segment_mask(self.h, self.w, p0, p1, max(size / 2.0, 0.75))
        if reg is None:
            return
        x0, y0, x1, y1, m = reg
        if s["eraser"]:
            if self.bg is not None:
                self.img[y0:y1, x0:x1][m] = self.bg
            else:
                self.mask[y0:y1, x0:x1][m] = False
        else:
            self.img[y0:y1, x0:x1][m] = s["color"]
            self.mask[y0:y1, x0:x1][m] = True

    def composite(self, dst, x, y):
        reg = dst[y:y + self.h, x:x + self.w]
        if self.bg is not None:
            reg[:] = self.img
        else:
            reg[self.mask] = self.img[self.mask]