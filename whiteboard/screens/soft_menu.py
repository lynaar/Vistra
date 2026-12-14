"""soft_menu.py - Main menu drawn from the images of ui_soft/ (same as the mock-up)."""
import os

import cv2
import numpy as np

from .. import ui
from . import theme

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_soft")
S = 1280 / 1190          # design -> board pixels (images are already at this scale)
MARGIN = 18 * S
TOP = 18                 # distance between the window top and the title
_cache = {}


def sprite(name, k):
    key = (name, k)
    if key not in _cache:
        im = cv2.imread(os.path.join(DIR, name + ".png"), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError("missing image: ui_soft/%s.png" % name)
        if k != 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        _cache[key] = im
    return _cache[key]


def paste(img, name, x, y, k):
    """Alpha blend; (x, y) = top-left of the shape, without its shadow margin."""
    im = sprite(name, k)
    x, y = int(round(x - MARGIN * k)), int(round(y - MARGIN * k))
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + im.shape[1], img.shape[1]), min(y + im.shape[0], img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    src = im[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = src[..., 3:] / 255.0
    dst = img[y0:y1, x0:x1]
    dst[:] = (src[..., :3] * a + dst * (1 - a) + 0.5).astype(np.uint8)


def layout(screen):
    k = min(1.0, screen.W / 1280, (screen.cy1 - 16) / (616 * S))     # shrink if too small
    s = S * k
    left = (screen.W - 1190 * s) / 2
    return k, s, left


def draw_title(screen, img):
    k, s, left = layout(screen)
    img[0:screen.cy0] = theme.SURFACE                       # repaint the top bar
    paste(img, "title", left + 347 * s, TOP, k)


def draw_background(screen, img):
    k, s, left = layout(screen)
    img[screen.cy0:screen.cy1] = theme.SURFACE
    paste(img, "hint", left + 241 * s, TOP + 88 * s, k)
    draw_title(screen, img)


class Card(ui.Button):
    def __init__(self, rect, key, label, action, k):
        super().__init__(rect, label, action)
        self.key, self.k, self.card_rect = key, k, rect

    def render(self, img, hover):
        paste(img, self.key + ("_hover" if hover else ""), self.card_rect[0], self.card_rect[1], self.k)


def _wrap(original):
    def method(self, *args, **kwargs):
        if args and isinstance(args[0], np.ndarray):          # this is the drawing method
            flags = list(args[1:]) + list(kwargs.values())
            return self.render(args[0], any(v is True for v in flags))
        return original(self, *args, **kwargs)
    return method


# replace the drawing method of ui.Button, whatever its name is
for _n, _f in list(vars(ui.Button).items()):
    if callable(_f) and not _n.startswith("__") and _n != "contains":
        setattr(Card, _n, _wrap(_f))


def build_cards(screen, items):
    k, s, left = layout(screen)
    for i, it in enumerate(items):
        col, row = divmod(i, 4)
        x = left + (90 + 539 * col) * s
        y = TOP + (170 + 107 * row) * s
        rect = (int(x), int(y), int(x + 504 * s), int(y + 91 * s))
        screen.buttons.append(Card(rect, it[3], it[0], it[1], k))