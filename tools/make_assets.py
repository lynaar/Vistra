"""
make_assets.py - Generate the illustrations of the lesson and the demo images
of the gallery (pure NumPy, using the project's own imgproc / gfx modules).

    python tools/make_assets.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from whiteboard import gfx, imgproc as ip           # noqa: E402
from whiteboard.geometry import apply_homography, homography_dlt   # noqa: E402

LES = os.path.join(ROOT, "assets", "lesson")
GAL = os.path.join(ROOT, "assets", "images")
os.makedirs(LES, exist_ok=True)
os.makedirs(GAL, exist_ok=True)


def hsv_to_bgr(h, s, v):
    """h in [0,360), s,v in [0,1] arrays -> BGR uint8 (inverse of bgr_to_hsv)."""
    c = v * s
    hp = h / 60.0
    x = c * (1 - np.abs(np.mod(hp, 2) - 1))
    z = np.zeros_like(h)
    conds = [(hp < 1), (hp < 2), (hp < 3), (hp < 4), (hp < 5), (hp >= 5)]
    rgb = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    r = np.select(conds, [t[0] for t in rgb])
    g = np.select(conds, [t[1] for t in rgb])
    b = np.select(conds, [t[2] for t in rgb])
    m = v - c
    return (np.stack([b + m, g + m, r + m], -1) * 255).astype(np.uint8)


def pixels_grid():
    img = np.full((420, 520, 3), 255, np.uint8)
    rng = np.random.default_rng(3)
    small = (rng.random((8, 10)) * 255).astype(np.uint8)
    for i in range(8):
        for j in range(10):
            g = int(small[i, j])
            x0, y0 = 10 + j * 50, 10 + i * 50
            gfx.fill_rect(img, x0, y0, x0 + 48, y0 + 48, (g, g, g))
            gfx.text(img, str(g), x0 + 24, y0 + 24, 0.45, (0, 0, 255) if g > 128 else (0, 255, 255), 1, "cm")
    gfx.text(img, "each cell = one pixel value (0..255)", 260, 412, 0.55, (60, 60, 60), 1, "cb")
    return img


def channels():
    h, w = 160, 200
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.zeros((h, w, 3), np.uint8)
    base[..., 2] = (xx * 255 / w).astype(np.uint8)
    base[..., 1] = (yy * 255 / h).astype(np.uint8)
    base[..., 0] = 128
    out = np.full((h * 2 + 60, w * 2 + 30, 3), 255, np.uint8)
    gfx.blit(out, base, 10, 10)
    for k, (name, idx) in enumerate([("B", 0), ("G", 1), ("R", 2)]):
        ch = np.repeat(base[..., idx:idx + 1], 3, 2)
        x, y = [(w + 20, 10), (10, h + 40), (w + 20, h + 40)][k]
        gfx.blit(out, ch, x, y)
        gfx.text(out, name + " channel", x + w // 2, y + h + 16, 0.5, (0, 0, 0), 1, "cm")
    gfx.text(out, "colour image", 10 + w // 2, h + 26, 0.5, (0, 0, 0), 1, "cm")
    return out


def hue_wheel(size=420):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    dx, dy = xx - c, yy - c
    r = np.sqrt(dx * dx + dy * dy) / c
    h = np.mod(np.degrees(np.arctan2(-dy, dx)), 360)
    img = hsv_to_bgr(h, np.clip(r, 0, 1), np.ones_like(r))
    img[r > 1] = 255
    for ang in range(0, 360, 60):
        a = np.radians(ang)
        gfx.text(img, "H=%d" % (ang // 2), c + 0.8 * c * np.cos(a), c - 0.8 * c * np.sin(a), 0.5, (0, 0, 0), 1, "cm")
    return img


def scene():
    """A synthetic 'camera image' with a green marker and distractors."""
    rng = np.random.default_rng(1)
    img = np.full((300, 400, 3), (205, 210, 215), np.uint8)
    gfx.fill_rect(img, 0, 220, 400, 300, (70, 110, 150))
    gfx.fill_circle(img, 250, 120, 22, (50, 190, 40))            # marker
    gfx.fill_circle(img, 90, 70, 12, (60, 60, 200))
    gfx.fill_rect(img, 300, 230, 360, 280, (120, 170, 230))
    noise = rng.integers(-18, 19, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def threshold_demo():
    s = scene()
    hsv = ip.bgr_to_hsv(s)
    m = ip.hsv_threshold(hsv, [[[40, 90, 70], [85, 255, 255]]])
    out = np.full((330, 830, 3), 255, np.uint8)
    gfx.blit(out, s, 10, 10)
    mm = np.where(m[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
    gfx.blit(out, mm, 420, 10)
    gfx.text(out, "input image", 210, 325, 0.55, (0, 0, 0), 1, "cb")
    gfx.text(out, "mask: 40<=H<=85, S>=90, V>=70", 620, 325, 0.55, (0, 0, 0), 1, "cb")
    return out


def morphology_demo():
    rng = np.random.default_rng(5)
    m = np.zeros((200, 260), bool)
    yy, xx = np.ogrid[:200, :260]
    m |= (xx - 130) ** 2 + (yy - 100) ** 2 < 55 ** 2
    m &= rng.random(m.shape) > 0.12            # holes
    m |= rng.random(m.shape) > 0.985           # salt noise
    cleaned = ip.closing(ip.opening(m, 3), 5)
    out = np.full((250, 560, 3), 255, np.uint8)
    for k, (mk, name) in enumerate([(m, "noisy mask"), (cleaned, "opening + closing")]):
        im = np.where(mk[..., None], 30, 255).astype(np.uint8).repeat(3, 2)
        gfx.blit(out, im, 10 + k * 290, 10)
        gfx.text(out, name, 140 + k * 290, 240, 0.55, (0, 0, 0), 1, "cb")
    return out


def components_demo():
    rng = np.random.default_rng(7)
    m = np.zeros((240, 360), bool)
    yy, xx = np.ogrid[:240, :360]
    for _ in range(9):
        cx, cy, r = rng.integers(30, 330), rng.integers(30, 210), rng.integers(8, 34)
        m |= (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    comps = ip.connected_components(m)
    lab = ip.label_image(m.shape, comps)
    pal = (rng.random((comps.n + 1, 3)) * 200 + 40).astype(np.uint8)
    pal[0] = 255
    img = pal[lab]
    big = int(np.argmax(comps.area))
    for i in range(comps.n):
        gfx.cross(img, comps.cx[i], comps.cy[i], 6, (0, 0, 0), 2)
    gfx.rect(img, comps.x0[big] - 2, comps.y0[big] - 2, comps.x1[big] + 3, comps.y1[big] + 3, (0, 0, 255), 2)
    gfx.text(img, "%d components, largest in red" % comps.n, 180, 232, 0.5, (0, 0, 0), 1, "cb")
    return img


def homography_demo():
    W, H = 320, 200
    out = np.full((300, 760, 3), 255, np.uint8)
    board = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    img_pts = np.array([[440, 50], [720, 80], [740, 260], [420, 240]], float)
    Hm = homography_dlt(board, img_pts)
    for k in range(0, 11):
        a = (20 + k * W / 10, 40)
        b = (20 + k * W / 10, 40 + H)
        gfx.line(out, a, b, (200, 120, 20), 1)
        p = apply_homography(Hm, [[k * W / 10, 0], [k * W / 10, H]])
        gfx.line(out, p[0], p[1], (200, 120, 20), 1)
    for k in range(0, 11):
        gfx.line(out, (20, 40 + k * H / 10), (20 + W, 40 + k * H / 10), (40, 140, 40), 1)
        p = apply_homography(Hm, [[0, k * H / 10], [W, k * H / 10]])
        gfx.line(out, p[0], p[1], (40, 140, 40), 1)
    gfx.text(out, "board plane (X, Y)", 20 + W // 2, 270, 0.55, (0, 0, 0), 1, "cb")
    gfx.text(out, "camera image (x, y)", 580, 290, 0.55, (0, 0, 0), 1, "cb")
    gfx.line(out, (350, 140), (405, 140), (0, 0, 255), 3)
    gfx.fill_circle(out, 405, 140, 6, (0, 0, 255))
    gfx.text(out, "H", 377, 128, 0.8, (0, 0, 255), 2, "cb")
    return out


def mandelbrot(w=1600, h=1000, iters=80):
    x = np.linspace(-2.3, 0.9, w)
    y = np.linspace(-1.0, 1.0, h)
    c = x[None, :] + 1j * y[:, None]
    z = np.zeros_like(c)
    count = np.zeros(c.shape, np.float32)
    alive = np.ones(c.shape, bool)
    for i in range(iters):
        z[alive] = z[alive] ** 2 + c[alive]
        esc = alive & (np.abs(z) > 2)
        count[esc] = i
        alive &= ~esc
    t = count / iters
    img = hsv_to_bgr(np.mod(360 * t * 3 + 200, 360), np.full_like(t, 0.85), np.sqrt(t))
    img[alive] = 0
    return img


def test_pattern(w=1600, h=1000):
    img = np.full((h, w, 3), 255, np.uint8)
    for x in range(0, w, 50):
        gfx.line(img, (x, 0), (x, h), (200, 200, 200) if x % 250 else (120, 120, 120), 1)
    for y in range(0, h, 50):
        gfx.line(img, (0, y), (w, y), (200, 200, 200) if y % 250 else (120, 120, 120), 1)
    for x in range(0, w, 250):
        for y in range(0, h, 250):
            gfx.text(img, "(%d,%d)" % (x, y), x + 6, y + 6, 0.5, (90, 60, 30), 1)
    gfx.text(img, "zoom in to read the small text", w // 2, h // 2 - 60, 1.5, (40, 40, 200), 2, "cm")
    for k, s in enumerate([0.6, 0.45, 0.35, 0.3]):
        gfx.text(img, "Computer Vision - USTHB 2026/2027 (scale %.2f)" % s, w // 2, h // 2 + k * 30, s, (0, 0, 0), 1, "cm")
    for i in range(8):
        r = 40 + i * 6
        gfx.ring(img, 1350, 750, r, (200, 90, 20), 2)
    return img


def board_diagram():
    img = np.full((600, 900, 3), 250, np.uint8)
    gfx.fill_rect(img, 100, 80, 800, 480, (255, 255, 255))
    gfx.rect(img, 100, 80, 800, 480, (60, 60, 60), 3)
    gfx.line(img, (100, 80), (300, 80), (0, 0, 220), 5)
    gfx.line(img, (100, 80), (100, 250), (0, 160, 0), 5)
    gfx.text(img, "X (mm)", 310, 70, 0.8, (0, 0, 220), 2, "lb")
    gfx.text(img, "Y (mm)", 110, 270, 0.8, (0, 160, 0), 2, "lt")
    gfx.text(img, "O = (0,0) upper-left corner", 110, 40, 0.7, (40, 40, 40), 1, "lm")
    gfx.text(img, "(W, H)", 800, 500, 0.7, (40, 40, 40), 1, "rt")
    gfx.fill_circle(img, 560, 300, 14, (50, 190, 40))
    gfx.text(img, "marker", 580, 300, 0.7, (50, 120, 40), 1, "lm")
    gfx.text(img, "projected area = board coordinate system", 450, 560, 0.8, (90, 60, 30), 1, "cm")
    return img


if __name__ == "__main__":
    lesson_imgs = {"pixels.png": pixels_grid(), "channels.png": channels(), "hue_wheel.png": hue_wheel(),
                   "threshold.png": threshold_demo(), "morphology.png": morphology_demo(),
                   "components.png": components_demo(), "homography.png": homography_demo(),
                   "board_frame.png": board_diagram()}
    for name, im in lesson_imgs.items():
        cv2.imwrite(os.path.join(LES, name), im)
    gallery = {"mandelbrot_set.png": mandelbrot(), "zoom_test_pattern.png": test_pattern(),
               "hsv_colour_wheel.png": hue_wheel(900), "board_coordinates.png": board_diagram(),
               "homography_grid.png": homography_demo()}
    for name, im in gallery.items():
        cv2.imwrite(os.path.join(GAL, name), im)
    print("assets written to", LES, "and", GAL)
