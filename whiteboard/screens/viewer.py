"""
viewer.py - Image gallery (submenu) and image viewer with zoom + annotation.

View model: the visible window is defined by a centre (cx, cy) in source
image pixels and a scale s (screen pixels per image pixel). For an output
pixel (u, v) of the view area whose centre is (u0, v0):
        x_src = cx + (u - u0) / s        y_src = cy + (v - v0) / s
The view is rendered by bilinear interpolation (gfx.sample_bilinear) and
cached: it is recomputed only when the zoom or the centre changes.
    Zoom in at the pointer : the clicked point becomes the new centre, s *= 1.5
    Zoom out               : s /= 1.5 (never below the "fit" scale)
    Reset                  : fit the whole image, centred, angle 0
    Rotation (angle a)     : x_src = cx + ( cos a (u-u0) + sin a (v-v0)) / s
                             y_src = cy + (-sin a (u-u0) + cos a (v-v0)) / s
                             (inverse mapping, rendered with gfx.warp_bilinear;
                             a > 0 turns the image clockwise on the screen)

Annotation (write / draw on an image or on a PDF page):
    Strokes are stored as VECTORS in IMAGE pixels (PageInk), one list per image
    / per PDF page, kept until "Reset application". They are painted on a
    transparent layer the size of the view; the layer is repainted from the
    vectors whenever the view changes (zoom, rotation), so what you wrote stays
    glued to the page and stays sharp when you zoom.
        Write: ON    left click on the page = pen down / up
        right click  = lift the pen, or undo the last stroke
"""
import math
import os
import time

import cv2
import numpy as np

from .. import filepicker, gfx, ui
from ..filters import StrokeGuard
from ..config import resolve
from .base import Screen
from .menus import MenuScreen

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
PER_PAGE = 8
VIEW_BG = (196, 210, 218)   # area around the page (light beige, never dark)
SIDE_W = 190          # width of the pen panel (right side)


def list_images(app):
    folder = resolve(app.cfg, app.cfg["paths"]["images"])
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(EXTS))


class GalleryMenu(MenuScreen):
    def __init__(self, app, page=0):
        self.paths = list_images(app)
        self.page = page
        super().__init__(app, "Image gallery", [], cols=2,
                         subtitle="Select an image (read from assets/images) - you can write on it")

    def get_items(self):
        a = self.app
        sel = self.paths[self.page * PER_PAGE:(self.page + 1) * PER_PAGE]
        items = [("Open from my PC...", self.browse, "choose any file on the laptop")]
        for p in sel:
            name = os.path.splitext(os.path.basename(p))[0].replace("_", " ")
            items.append((name, lambda p=p: a.push(ViewerScreen(a, p))))
        npages = max(1, math.ceil(len(self.paths) / PER_PAGE))
        if npages > 1:
            items.append(("Next page (%d/%d)" % (self.page + 1, npages),
                          lambda: a.replace(GalleryMenu(a, (self.page + 1) % npages))))
        if not items:
            items.append(("(no image found)", lambda: a.notify("Put images in assets/images")))
        return items

    def browse(self):
        types = [("Images", " ".join("*" + e for e in EXTS)), ("All files", "*.*")]
        self.app.pick_file("Choose an image", types, self._browsed)

    def _browsed(self, path):
        if not path:
            self.app.notify("No file chosen (or tkinter missing: copy the image into assets/images)", 5)
        elif cv2.imread(path) is None:
            self.app.notify("Cannot read this image file", 4)
        else:
            self.app.push(ViewerScreen(self.app, path))


class PageInk:
    """Pen strokes of one image / one PDF page, in IMAGE pixel coordinates."""

    def __init__(self):
        self.strokes = []
        self.current = None

    def begin(self, color, size, eraser=False):
        self.current = {"color": color, "size": float(size), "eraser": eraser, "pts": []}
        self.strokes.append(self.current)

    def add(self, x, y):
        if self.current is not None:
            self.current["pts"].append((float(x), float(y)))

    def end(self):
        if self.current is not None and not self.current["pts"]:
            self.strokes.remove(self.current)
        self.current = None

    def undo(self):
        self.end()
        if not self.strokes:
            return False
        self.strokes.pop()
        return True

    def clear(self):
        self.end()
        self.strokes = []


class ViewerScreen(Screen):
    def __init__(self, app, path, img=None):
        super().__init__(app)
        self.path = path
        self.title = os.path.basename(path)
        self.vx0, self.vy0 = 20, self.cy0 + 10
        self.vx1, self.vy1 = self.W - SIDE_W - 20, self.cy1 - 80
        self.vw, self.vh = self.vx1 - self.vx0, self.vy1 - self.vy0
        # annotation state
        st = app.state
        self.ink_on = False
        self.pen_down = False
        self.eraser = False
        self.color_i = st.get("doc_color", 1)
        self.size_i = st.get("doc_size", 1)
        self.layer = ui.InkLayer(self.vw, self.vh)          # transparent, view-sized
        self.ink = PageInk()
        self._last = None
        self.guard = StrokeGuard()
        self.set_image(img if img is not None else cv2.imread(path))     # file decoding only

    def set_image(self, img):
        """Show a new image (also used for the pages of a PDF)."""
        self.img = img if img is not None else np.full((200, 300, 3), 80, np.uint8)
        h, w = self.img.shape[:2]
        self.fit = min(self.vw / w, self.vh / h)
        if hasattr(self, "_thumb"):
            del self._thumb
        self.pen_down = False
        self.ink.end()
        self.ink = self.app.state.setdefault("doc_ink", {}).setdefault(self.ink_key(), PageInk())
        self.reset()

    def ink_key(self):
        """Key of the annotation list (one per image; PdfScreen: one per page)."""
        return (self.path, 0)

    # ------------------------------------------------------------ buttons
    def bottom_specs(self):
        return [("Zoom +", self.zoom_in_center), ("Zoom -", self.zoom_out),
                ("Rotate left", lambda: self.rotate(-15)), ("Rotate right", lambda: self.rotate(15)),
                ("Reset view", self.reset), ("Gallery", self.app.pop)]

    def build(self):
        y0, y1 = self.cy1 - 68, self.cy1 - 12
        specs = self.bottom_specs() + [("Night: " + ("ON" if self.app.state.get("night") else "OFF"),
                                        self.toggle_night)]
        gap = 16
        bw = min(180, (self.W - 40 - gap * (len(specs) - 1)) // len(specs))
        x = (self.W - (len(specs) * bw + (len(specs) - 1) * gap)) // 2
        for label, act in specs:
            self.buttons.append(ui.Button((x, y0, x + bw, y1), label, act, scale=0.7))
            x += bw + gap
        self.build_pen_panel()

    def toggle_night(self):
        """Night mode: much less projected light, so the camera is not dazzled
        and the hand stays visible (PDF: dark page / light text; images: dimmed)."""
        self.app.state["night"] = not self.app.state.get("night")
        self.cache = None
        self.app._base_dirty = True
        self.app.notify("Night mode " + ("ON: less light on the board" if self.app.state["night"] else "OFF"))
        self.rebuild()

    def night_filter(self, view):
        return (view >> 1) + (view >> 3)          # images: about 60 % brightness

    def build_pen_panel(self):
        x0, x1 = self.vx1 + 14, self.W - 12
        w = x1 - x0
        top, bottom = self.cy0 + 10, self.cy1 - 76
        rows = 9
        step = min(54, (bottom - top) // rows)
        h = step - 8
        y = top
        self.buttons.append(ui.Button((x0, y, x1, y + h), "Write: ON" if self.ink_on else "Write: OFF",
                                      self.toggle_ink, scale=0.62, selected=self.ink_on,
                                      fill=ui.ACCENT if self.ink_on else None,
                                      text_color=(255, 255, 255) if self.ink_on else None))
        y += step
        hw = (w - 8) // 2
        for i, (name, col) in enumerate(ui.PEN_COLORS):
            bx = x0 + (i % 2) * (hw + 8)
            by = y + (i // 2) * step
            self.buttons.append(ui.Button((bx, by, bx + hw, by + h), name, lambda i=i: self.set_color(i),
                                          fill=col, text_color=(255, 255, 255), scale=0.5,
                                          selected=(i == self.color_i and not self.eraser)))
        y += 2 * step
        sw = (w - 16) // 3
        for i, (name, size) in enumerate(ui.PEN_SIZES):
            bx = x0 + i * (sw + 8)
            self.buttons.append(ui.Button((bx, y, bx + sw, y + h), str(size), lambda i=i: self.set_size(i),
                                          scale=0.55, selected=(i == self.size_i)))
        y += step
        for label, act, sel in [("Eraser", self.toggle_eraser, self.eraser),
                                ("Pen up/down", self.toggle_pen, self.pen_down),
                                ("Undo", self.undo, False),
                                ("Clear", self.clear_ink, False),
                                ("Save PNG", self.save, False)]:
            self.buttons.append(ui.Button((x0, y, x1, y + h), label, act, scale=0.58, selected=sel))
            y += step

    def _refresh(self):
        self.rebuild()
        self.app._base_dirty = True

    # ------------------------------------------------------------ pen actions
    def toggle_ink(self):
        self.ink_on = not self.ink_on
        self.set_pen(False)
        self.app.notify("WRITE ON: left-click on the page = pen down/up (zoom with the buttons)"
                        if self.ink_on else "Write OFF: left-click on the page zooms")
        self._refresh()

    def set_color(self, i):
        self.color_i, self.eraser = i, False
        self.app.state["doc_color"] = i
        self.ink.end()
        self._refresh()

    def set_size(self, i):
        self.size_i = i
        self.app.state["doc_size"] = i
        self.ink.end()
        self._refresh()

    def toggle_eraser(self):
        self.eraser = not self.eraser
        self.ink.end()
        if self.eraser and not self.ink_on:
            self.ink_on = True
        self._refresh()

    def toggle_pen(self):
        if not self.ink_on:
            self.ink_on = True
        self.set_pen(not self.pen_down)
        self._refresh()

    def set_pen(self, down):
        self.pen_down = bool(down)
        if not self.pen_down:
            self.ink.end()
            self._last = None

    def undo(self):
        self.set_pen(False)
        if self.ink.undo():
            self.layer_dirty = True
        else:
            self.app.notify("Nothing to undo")
        self._refresh()

    def clear_ink(self):
        self.set_pen(False)
        self.ink.clear()
        self.layer_dirty = True
        self.app.notify("Annotations cleared")
        self._refresh()

    def save(self):
        """Save the image (or PDF page) with its annotations as a PNG."""
        h, w = self.img.shape[:2]
        out = self.img.copy()
        lay = ui.InkLayer(w, h)
        for s in self.ink.strokes:
            pts = s["pts"]
            for a, b in (zip(pts[:-1], pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])] if pts else []):
                lay.paint_segment(s["color"], s["size"], s["eraser"], a, b)
        lay.composite(out, 0, 0)
        folder = resolve(self.app.cfg, self.app.cfg["paths"]["drawings"])
        os.makedirs(folder, exist_ok=True)
        base = os.path.splitext(os.path.basename(self.path))[0]
        path = os.path.join(folder, "%s_p%d_%s.png" % (base, self.ink_key()[1] + 1, time.strftime("%H%M%S")))
        cv2.imwrite(path, out)
        self.app.notify("Saved " + os.path.basename(path))

    def reset(self):
        h, w = self.img.shape[:2]
        self.scale = self.fit
        self.cx, self.cy = (w - 1) / 2.0, (h - 1) / 2.0
        self.angle = 0.0
        self.cache = None

    def rotate(self, deg):
        self.angle = (self.angle + deg) % 360
        self._clamp()
        self.cache = None
        self.app.notify("Rotation %d deg" % round(self.angle if self.angle <= 180 else self.angle - 360))

    def _clamp(self):
        h, w = self.img.shape[:2]
        if self.angle:          # rotated view: just keep the centre inside the image
            self.cx = min(max(self.cx, 0.0), w - 1.0)
            self.cy = min(max(self.cy, 0.0), h - 1.0)
            return
        half_w, half_h = self.vw / (2 * self.scale), self.vh / (2 * self.scale)
        # keep the image covering the view when it is larger than the view
        if half_w * 2 < w:
            self.cx = min(max(self.cx, half_w - 0.5), w - 0.5 - half_w)
        else:
            self.cx = (w - 1) / 2.0
        if half_h * 2 < h:
            self.cy = min(max(self.cy, half_h - 0.5), h - 0.5 - half_h)
        else:
            self.cy = (h - 1) / 2.0

    def image_to_view(self, x, y):
        """Image pixel(s) -> screen pixel(s) relative to the view's corner."""
        a = np.radians(self.angle)
        c, s_ = np.cos(a), np.sin(a)
        dx, dy = np.asarray(x, np.float64) - self.cx, np.asarray(y, np.float64) - self.cy
        return (self.vw / 2.0 + self.scale * (c * dx - s_ * dy),
                self.vh / 2.0 + self.scale * (s_ * dx + c * dy))

    def screen_to_image(self, u, v):
        u0, v0 = self.vx0 + self.vw / 2.0, self.vy0 + self.vh / 2.0
        a = np.radians(self.angle)
        du, dv = u - u0, v - v0
        return (self.cx + (np.cos(a) * du + np.sin(a) * dv) / self.scale,
                self.cy + (-np.sin(a) * du + np.cos(a) * dv) / self.scale)

    def zoom_at(self, pos, factor):
        if pos is not None:
            self.cx, self.cy = self.screen_to_image(*pos)
        new = min(max(self.scale * factor, self.fit), self.fit * 20)
        if abs(new - self.scale) < 1e-9 and factor < 1:
            self.app.notify("Original view")
        self.scale = new
        self._clamp()
        self.cache = None

    def zoom_in_center(self):
        self.zoom_at(None, 1.5)

    def zoom_out(self):
        self.zoom_at(None, 1 / 1.5)

    def in_view(self, pos):
        return pos is not None and self.vx0 <= pos[0] < self.vx1 and self.vy0 <= pos[1] < self.vy1

    def on_left_empty(self, pos):
        if self.pen_down:                  # NEXT always lifts the pen, even off the page
            self.set_pen(False)
            return
        if not self.in_view(pos):
            return
        if self.ink_on:
            self.set_pen(True)
        else:
            self.zoom_at(pos, 1.5)

    def on_right(self, pos, button):
        if self.pen_down:
            self.set_pen(False)
        elif self.ink_on and self.in_view(pos):
            self.undo()
        elif self.in_view(pos) and self.scale > self.fit * 1.001:
            self.zoom_at(None, 1 / 1.5)
        else:
            self.app.pop()

    def on_exit(self):
        self.set_pen(False)

    def update(self, dt):
        p = self.app.pointer
        if not (self.ink_on and self.pen_down):
            return
        inside = p.visible and self.in_view(p.pos)
        if p.tracked and inside:
            now = time.perf_counter()
            if self.ink.current is not None and self.guard.is_jump(p.x, p.y, now):
                self.ink.end()
                self._last = None
            u, v = p.x - self.vx0, p.y - self.vy0
            if self._last is not None and (u - self._last[0]) ** 2 + (v - self._last[1]) ** 2 < 2.0:
                self.guard.note(p.x, p.y, now)
                return
            size = ui.PEN_SIZES[self.size_i][1]
            col = ui.PEN_COLORS[self.color_i][1]
            if self.ink.current is None:
                self.ink.begin(col, size / self.scale, self.eraser)
                self._last = None
            ix, iy = self.screen_to_image(p.x, p.y)
            self.ink.add(ix, iy)
            self.layer.paint_segment(col, size, self.eraser, self._last or (u, v), (u, v))
            self._last = (u, v)
            self.guard.note(p.x, p.y, now)
        elif self.ink.current is not None and self.guard.should_end(p, inside):
            self.ink.end()
            self._last = None

    def animated(self):
        return self.ink_on and self.pen_down

    def cursor_color(self):
        if self.ink_on and self.pen_down:
            return (200, 200, 200) if self.eraser else ui.PEN_COLORS[self.color_i][1]
        return None

    def repaint_layer(self):
        """Redraw all strokes (stored in image pixels) for the current view."""
        self.layer._reset()
        for st in self.ink.strokes:
            if not st["pts"]:
                continue
            xs, ys = self.image_to_view(*np.asarray(st["pts"]).T)
            pts = list(zip(xs.tolist(), ys.tolist()))
            size = max(1.0, st["size"] * self.scale)
            segs = zip(pts[:-1], pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]
            for a, b in segs:
                self.layer.paint_segment(st["color"], size, st["eraser"], a, b)

    # ------------------------------------------------------------ render
    def render_view(self):
        u0, v0 = self.vw / 2.0, self.vh / 2.0
        # output pixel centre (u + 0.5) -> source coordinate (pixel centres at integers)
        du = np.arange(self.vw, dtype=np.float32) + 0.5 - u0
        dv = np.arange(self.vh, dtype=np.float32) + 0.5 - v0
        if not self.angle:      # no rotation: separable grid (fast path)
            return gfx.sample_bilinear(self.img, self.cx + du / self.scale,
                                       self.cy + dv / self.scale, bg=VIEW_BG)
        a = np.radians(self.angle)
        c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
        xs = self.cx + (c * du[None, :] + s * dv[:, None]) / self.scale
        ys = self.cy + (-s * du[None, :] + c * dv[:, None]) / self.scale
        return gfx.warp_bilinear(self.img, xs, ys, bg=VIEW_BG)

    def draw(self, img):
        gfx.fill_rect(img, self.vx1 + 8, self.cy0, self.W, self.cy1 - 76, ui.SIDEBAR)
        if self.cache is None:
            self.cache = self.render_view()
            if self.app.state.get("night"):
                self.cache = self.night_filter(self.cache)
            self.layer_dirty = True
        if getattr(self, "layer_dirty", True):
            self.repaint_layer()
            self.layer_dirty = False
        img[self.vy0:self.vy1, self.vx0:self.vx1] = self.cache
        self.layer.composite(img, self.vx0, self.vy0)
        gfx.rect(img, self.vx0 - 2, self.vy0 - 2, self.vx1 + 2, self.vy1 + 2, ui.BTN_BORDER, 2)
        h, w = self.img.shape[:2]
        gfx.blend_rect(img, self.vx0, self.vy0, self.vx0 + 400, self.vy0 + 34, ui.TOPBAR, 0.85)
        gfx.text(img, "zoom x%.2f   rot %d   (%dx%d px)" % (self.scale / self.fit, round(self.angle), w, h),
                 self.vx0 + 10, self.vy0 + 17, 0.58, ui.INK, 1, "lm")
        if self.ink_on:
            gfx.blend_rect(img, self.vx0, self.vy1 - 34, self.vx0 + 330, self.vy1, ui.TOPBAR, 0.85)
            gfx.text(img, "WRITE MODE - pen %s%s" % ("DOWN" if self.pen_down else "up",
                                                     " (eraser)" if self.eraser else ""),
                     self.vx0 + 10, self.vy1 - 17, 0.58, ui.ERR if self.pen_down else ui.INK, 1, "lm")
        # mini-map showing the visible part when zoomed
        if self.scale > self.fit * 1.001 or self.angle:
            mw = 160
            mh = int(mw * h / w)
            if mh > 120:
                mh = 120
                mw = int(mh * w / h)
            mx, my = self.vx1 - mw - 10, self.vy0 + 10
            if not hasattr(self, "_thumb") or self._thumb.shape[:2] != (mh, mw):
                self._thumb = gfx.resize(self.img, mw, mh)
            img[my:my + mh, mx:mx + mw] = self._thumb
            k = mw / w
            quad = [self.screen_to_image(x, y) for x, y in
                    ((self.vx0, self.vy0), (self.vx1, self.vy0), (self.vx1, self.vy1), (self.vx0, self.vy1))]
            mini = img[my:my + mh, mx:mx + mw]       # draw clipped to the mini-map
            gfx.polyline(mini, [(qx * k, qy * k) for qx, qy in quad], ui.ACCENT2, 2, closed=True)
            gfx.rect(img, mx - 1, my - 1, mx + mw + 1, my + mh + 1, (255, 255, 255), 1)
