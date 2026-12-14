"""
drawing.py - Drawing board: free drawing, geometric shapes, zoom and rotation.

Left toolbar : colours, thickness, eraser, pen up/down, undo, clear, save.
Right toolbar: tool (pen, line, rectangle, circle, triangle, arrow), target
               of the transformations (last object / whole drawing),
               zoom in / out, rotate left / right (15 degrees).

Pen tool (state machine driven by the remote):
    pen UP   --left click on canvas-->  pen DOWN (a stroke starts)
    pen DOWN --left click-->            pen UP
    pen DOWN --right click-->           pen UP
    pen UP   --right click on canvas--> undo
While the pen is down, every freshly tracked position inside the canvas is
appended to the stroke. If tracking is lost the stroke is broken.

Shape tools (two clicks):
    1st left click = first corner, the shape follows the pointer (preview),
    2nd left click = second corner, the shape is added. Right click cancels.

Zoom / rotation are applied to the VECTOR data of the strokes with 3x3
homogeneous matrices  M = T(c) . R(angle) . T(-c)  or  T(c) . S(k) . T(-c),
c = centre of the target (bounding box of the last object, or of the whole
drawing). Each transformation can be undone.
"""
import math
import os
import time

import cv2

from .. import gfx, ui
from ..config import resolve
from ..filters import StrokeGuard
import math as _m

from ..geometry import about_point, rotation, scaling, translation
from .base import Screen

LEFT_W = 190
RIGHT_W = 176
TOOLS = [("Pen", "pen"), ("Line", "line"), ("Rect", "rect"),
         ("Circle", "circle"), ("Triangle", "tri"), ("Arrow", "arrow"),
         ("Move", "move"), ("Turn", "turn")]
EDIT_TOOLS = ("move", "turn")


def shape_points(tool, a, b):
    """Polyline(s) of a shape defined by two corners a and b."""
    (x0, y0), (x1, y1) = a, b
    if tool == "line":
        return [a, b], []
    if tool == "rect":
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], []
    if tool == "tri":
        xm = (x0 + x1) / 2.0
        return [(xm, y0), (x1, y1), (x0, y1), (xm, y0)], []
    if tool == "circle":          # ellipse inscribed in the rectangle a-b
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        rx, ry = abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0
        n = 64
        return [(cx + rx * math.cos(2 * math.pi * k / n),
                 cy + ry * math.sin(2 * math.pi * k / n)) for k in range(n + 1)], []
    if tool == "arrow":
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1:
            return [a, b], []
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        hl = min(40.0, max(12.0, 0.25 * L))          # head length
        heads = []
        for ang in (math.radians(25), -math.radians(25)):
            c, s = math.cos(ang), math.sin(ang)
            dx, dy = -(ux * c - uy * s), -(ux * s + uy * c)
            heads.append([b, (x1 + hl * dx, y1 + hl * dy)])
        return [a, b], heads
    return [a, b], []


class DrawingScreen(Screen):
    title = "Drawing board"

    def __init__(self, app):
        super().__init__(app)
        self.kx0, self.ky0 = LEFT_W + 10, self.cy0 + 8
        self.kx1, self.ky1 = self.W - RIGHT_W - 10, self.cy1 - 8
        w, h = self.kx1 - self.kx0, self.ky1 - self.ky0
        ink = app.state.get("drawing")
        if ink is None or (ink.w, ink.h) != (w, h):
            ink = ui.InkLayer(w, h, background=(255, 255, 255))
            app.state["drawing"] = ink
        self.ink = ink
        st = app.state
        self.color_i = st.get("pen_color", 0)
        self.size_i = st.get("pen_size", 1)
        self.tool = st.get("tool", "pen")
        self.target = st.get("target", "last")
        self.eraser = False
        self.pen_down = False
        self.anchor = None            # first corner of a shape being placed
        self.guard = StrokeGuard()
        self.grab = None              # shape being moved / turned with the hand

    # -------------------------------------------------------------- layout
    def build(self):
        # ---- left toolbar
        x0, y = 12, self.cy0 + 12
        bw = (LEFT_W - 12 - 8) // 2
        for i, (name, col) in enumerate(ui.PEN_COLORS):
            bx = x0 + (i % 2) * (bw + 8)
            by = y + (i // 2) * 58
            self.buttons.append(ui.Button((bx, by, bx + bw, by + 50), name,
                                          lambda i=i: self.set_color(i), fill=col,
                                          text_color=(255, 255, 255), scale=0.6,
                                          selected=(i == self.color_i and not self.eraser)))
        y += 2 * 58 + 10
        sw = (LEFT_W - 12 - 16) // 3
        for i, (name, size) in enumerate(ui.PEN_SIZES):
            bx = x0 + i * (sw + 8)
            self.buttons.append(ui.Button((bx, y, bx + sw, y + 50), str(size),
                                          lambda i=i: self.set_size(i), scale=0.6,
                                          selected=(i == self.size_i), sub=name[:3]))
        y += 62
        full = LEFT_W - 12
        tools = [("Eraser", self.toggle_eraser, self.eraser),
                 ("Pen up/down", self.toggle_pen, self.pen_down),
                 ("Undo", self.undo, False),
                 ("Clear", self.clear, False),
                 ("Save PNG", self.save, False)]
        for label, act, sel in tools:
            self.buttons.append(ui.Button((x0, y, x0 + full, y + 50), label, act,
                                          scale=0.65, selected=sel))
            y += 58

        # ---- right toolbar
        rx = self.W - RIGHT_W + 4
        rw = RIGHT_W - 16
        hw = (rw - 8) // 2
        y = self.cy0 + 34
        for i, (label, key) in enumerate(TOOLS):
            bx = rx + (i % 2) * (hw + 8)
            by = y + (i // 2) * 52
            self.buttons.append(ui.Button((bx, by, bx + hw, by + 44), label,
                                          lambda k=key: self.set_tool(k), scale=0.55,
                                          selected=(self.tool == key)))
        y += 4 * 52 + 34
        self.buttons.append(ui.Button((rx, y, rx + rw, y + 44),
                                      "Apply to: " + ("ALL" if self.target == "all" else "LAST"),
                                      self.toggle_target, scale=0.55))
        y += 52
        specs = [("Zoom +", lambda: self.zoom(1.25)), ("Zoom -", lambda: self.zoom(0.8)),
                 ("Rot. left", lambda: self.rotate(-15)), ("Rot. right", lambda: self.rotate(15))]
        for i, (label, act) in enumerate(specs):
            bx = rx + (i % 2) * (hw + 8)
            by = y + (i // 2) * 52
            self.buttons.append(ui.Button((bx, by, bx + hw, by + 44), label, act, scale=0.55))
        self._labels = (self.cy0 + 22, self.cy0 + 34 + 4 * 52 + 20)

    # -------------------------------------------------------------- actions
    def set_color(self, i):
        self.color_i, self.eraser = i, False
        self.app.state["pen_color"] = i
        self._restart_stroke()
        self.rebuild()

    def set_size(self, i):
        self.size_i = i
        self.app.state["pen_size"] = i
        self._restart_stroke()
        self.rebuild()

    def set_tool(self, key):
        self.tool = key
        self.app.state["tool"] = key
        self.pen_down, self.anchor = False, None
        self.ink.end()
        self._release(cancel=True)
        if key in EDIT_TOOLS:
            self.eraser = False
            self.app.notify("%s: point at a shape, NEXT = grab, move your hand, NEXT = drop" % key.capitalize(), 4)
        elif key != "pen":
            self.eraser = False
            self.app.notify("%s: NEXT = first corner, NEXT = second corner" % key.capitalize())
        self.rebuild()

    def toggle_target(self):
        self.target = "all" if self.target == "last" else "last"
        self.app.state["target"] = self.target
        self.rebuild()

    def toggle_eraser(self):
        self.eraser = not self.eraser
        if self.eraser:
            self.tool = "pen"
        self._restart_stroke()
        self.rebuild()

    def toggle_pen(self):
        self.pen_down = not self.pen_down
        if not self.pen_down:
            self.ink.end()
        self.rebuild()

    def undo(self):
        self.pen_down, self.anchor = False, None
        if not self.ink.undo():
            self.app.notify("Nothing to undo")
        self.rebuild()

    def clear(self):
        self.pen_down, self.anchor = False, None
        self.ink.clear()
        self.app.notify("Drawing cleared")
        self.rebuild()

    def save(self):
        folder = resolve(self.app.cfg, self.app.cfg["paths"]["drawings"])
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("drawing_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(path, self.ink.img)
        self.app.notify("Saved " + os.path.basename(path))

    def _transform(self, M_of_center, what):
        self.pen_down, self.anchor = False, None
        cx, cy = self.ink.center(self.target)
        if self.ink.transform(about_point(M_of_center, cx, cy), self.target):
            self.app.notify("%s (%s)" % (what, "whole drawing" if self.target == "all" else "last object"))
        else:
            self.app.notify("Nothing to transform")

    def zoom(self, k):
        self._transform(scaling(k), "Zoom x%.2f" % k)

    def rotate(self, deg):
        self._transform(rotation(deg), "Rotation %+d deg" % deg)

    def _restart_stroke(self):
        if self.ink.current is not None:
            self.ink.end()

    # -------------------------------------------------------------- events
    def in_canvas(self, pos):
        return pos is not None and self.kx0 <= pos[0] < self.kx1 and self.ky0 <= pos[1] < self.ky1

    def to_canvas(self, pos):
        x = min(max(pos[0], self.kx0), self.kx1 - 1) - self.kx0
        y = min(max(pos[1], self.ky0), self.ky1 - 1) - self.ky0
        return (x, y)

    def on_left_empty(self, pos):
        if self.pen_down:          # NEXT always lifts the pen, even off the canvas
            self.toggle_pen()
            return
        if not self.in_canvas(pos):
            return
        if self.tool in EDIT_TOOLS:
            if self.grab is not None:
                self._release()
            else:
                self._grab(self.to_canvas(pos))
        elif self.tool == "pen":
            self.toggle_pen()
        elif self.anchor is None:
            self.anchor = self.to_canvas(pos)
        else:
            b = self.to_canvas(pos)
            if abs(b[0] - self.anchor[0]) + abs(b[1] - self.anchor[1]) < 4:
                self.app.notify("Shape too small")
                return
            main, extra = shape_points(self.tool, self.anchor, b)
            self.ink.add_shape(ui.PEN_COLORS[self.color_i][1], ui.PEN_SIZES[self.size_i][1], main, extra)
            self.anchor = None
            self.rebuild()

    def on_right(self, pos, button):
        if self.grab is not None:
            self._release(cancel=True)
            self.app.notify("Cancelled")
            return
        if self.anchor is not None:
            self.anchor = None
            self.app.notify("Shape cancelled")
        elif self.pen_down:
            self.toggle_pen()
        elif self.in_canvas(pos):
            self.undo()
        else:
            self.app.pop()

    def on_exit(self):
        self._release()
        self.pen_down, self.anchor = False, None
        self.ink.end()

    # -------------------------------------------------------------- move / turn
    def _grab(self, c):
        i = self.ink.pick(*c)
        if i is None:
            self.app.notify("Point exactly at a shape, then NEXT")
            return
        edit = self.ink.begin_edit(i)
        x0, y0, x1, y1 = self.ink.bbox(i)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        d0 = max(20.0, _m.hypot(c[0] - cx, c[1] - cy))
        self.grab = dict(edit=edit, start=c, center=(cx, cy),
                         a0=_m.atan2(c[1] - cy, c[0] - cx), d0=d0)

    def _release(self, cancel=False):
        if self.grab is None:
            return
        if cancel:
            self.ink.cancel_edit(self.grab["edit"])
        self.grab = None
        self.rebuild()

    def _grab_matrix(self, c):
        g = self.grab
        if self.tool == "move":       # translation that follows the hand
            return translation(c[0] - g["start"][0], c[1] - g["start"][1])
        cx, cy = g["center"]          # turn: angle and distance to the centre
        ang = _m.degrees(_m.atan2(c[1] - cy, c[0] - cx) - g["a0"])
        k = min(5.0, max(0.2, _m.hypot(c[0] - cx, c[1] - cy) / g["d0"]))
        return about_point(rotation(ang) @ scaling(k), cx, cy)

    def update(self, dt):
        p = self.app.pointer
        if self.grab is not None:
            if p.visible:
                self.ink.apply_edit(self.grab["edit"], self._grab_matrix(self.to_canvas(p.pos)))
            return
        if not self.pen_down or self.tool != "pen":
            return
        inside = p.visible and self.in_canvas(p.pos)
        if p.tracked and inside:
            now = time.perf_counter()
            if self.ink.current is not None and self.guard.is_jump(p.x, p.y, now):
                self.ink.end()
            if self.ink.current is None:
                col = ui.PEN_COLORS[self.color_i][1]
                self.ink.begin(col, ui.PEN_SIZES[self.size_i][1], self.eraser)
            self.ink.add_point(p.x - self.kx0, p.y - self.ky0)
            self.guard.note(p.x, p.y, now)
        elif self.ink.current is not None and self.guard.should_end(p, inside):
            self.ink.end()

    def animated(self):
        return self.pen_down or self.anchor is not None or self.grab is not None or self.tool in EDIT_TOOLS

    # -------------------------------------------------------------- drawing
    def draw(self, img):
        gfx.fill_rect(img, 0, self.cy0, LEFT_W, self.cy1, ui.SIDEBAR)
        gfx.fill_rect(img, self.W - RIGHT_W, self.cy0, self.W, self.cy1, ui.SIDEBAR)
        gfx.fill_rect(img, LEFT_W - 1, self.cy0, LEFT_W, self.cy1, ui.HAIR)
        gfx.fill_rect(img, self.W - RIGHT_W, self.cy0, self.W - RIGHT_W + 1, self.cy1, ui.HAIR)
        if hasattr(self, "_labels"):
            gfx.text(img, "Shapes", self.W - RIGHT_W // 2, self._labels[0], 0.6, ui.LABEL, 1, "cm")
            gfx.text(img, "Transform", self.W - RIGHT_W // 2, self._labels[1], 0.6, ui.LABEL, 1, "cm")
        self.ink.composite(img, self.kx0, self.ky0)
        gfx.rect(img, self.kx0 - 2, self.ky0 - 2, self.kx1 + 2, self.ky1 + 2, ui.BTN_BORDER, 2)
        # live preview of the shape being placed
        p = self.app.pointer
        if self.anchor is not None and p.visible:
            b = self.to_canvas(p.pos)
            main, extra = shape_points(self.tool, self.anchor, b)
            col = ui.PEN_COLORS[self.color_i][1]
            t = ui.PEN_SIZES[self.size_i][1]
            for path in [main] + extra:
                gfx.polyline(img, [(x + self.kx0, y + self.ky0) for x, y in path], col, t)
            ax, ay = self.anchor
            gfx.cross(img, ax + self.kx0, ay + self.ky0, 8, ui.ACCENT2, 2)
        if self.tool in EDIT_TOOLS and p.visible and self.ink.strokes:
            if self.grab is not None:
                i = self.grab["edit"]["i"]
            else:
                i = self.ink.pick(*self.to_canvas(p.pos))
            if i is not None and i < len(self.ink.strokes):
                x0, y0, x1, y1 = self.ink.bbox(i)
                col = ui.ACCENT2 if self.grab is not None else ui.ACCENT
                gfx.rect(img, x0 + self.kx0 - 8, y0 + self.ky0 - 8, x1 + self.kx0 + 9, y1 + self.ky0 + 9, col, 2)
                if self.grab is not None and self.tool == "turn":
                    cx, cy = self.grab["center"]
                    gfx.cross(img, cx + self.kx0, cy + self.ky0, 10, ui.ACCENT2, 2)
                    gfx.line(img, (cx + self.kx0, cy + self.ky0), p.pos, ui.ACCENT2, 1)
        if self.tool in EDIT_TOOLS:
            state = ("NEXT = drop, PREVIOUS = cancel" if self.grab is not None
                     else "point at a shape, NEXT = grab")
            tool = self.tool
        elif self.tool == "pen":
            state = "PEN DOWN" if self.pen_down else "pen up"
            tool = "eraser" if self.eraser else ui.PEN_COLORS[self.color_i][0].lower()
        else:
            state = ("click 2nd corner" if self.anchor is not None else "click 1st corner")
            tool = self.tool
        gfx.text(img, "%s  |  %s, %d px  |  %d objects" % (
            state, tool, ui.PEN_SIZES[self.size_i][1], len(self.ink.strokes)),
            self.kx1 - 10, self.ky1 - 12, 0.55, ui.ERR if (self.pen_down or self.anchor or self.grab) else ui.MUTED, 1, "rb")

    def cursor_color(self):
        if self.pen_down:
            return (200, 200, 200) if self.eraser else ui.PEN_COLORS[self.color_i][1]
        if self.anchor is not None:
            return ui.PEN_COLORS[self.color_i][1]
        return None