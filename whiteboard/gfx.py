"""
gfx.py - Drawing primitives implemented with NumPy.

Images are H x W x 3 uint8 BGR arrays. All primitives clip to the image.
    fill_rect / rect / blend_rect     axis-aligned rectangles (array slicing)
    fill_circle / ring                implicit equation (x-cx)^2+(y-cy)^2 <= r^2
    line / segment_mask               thick anti-gap line: distance from each
                                      pixel centre to the segment <= t/2
    sample_view / resize              bilinear resampling (image display, zoom)
Only text uses OpenCV (cv2.putText): rasterising font glyphs is outside the
scope of the project (justified use of a predefined function).
"""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX


def _clip(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))


def fill_rect(img, x0, y0, x1, y1, color):
    x0, y0, x1, y1 = _clip(img, x0, y0, x1, y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    x0, y0, x1, y1 = _clip(img, x0, y0, x1, y1)
    if x1 > x0 and y1 > y0:
        reg = img[y0:y1, x0:x1].astype(np.float32)
        reg = reg * (1.0 - alpha) + np.asarray(color, np.float32) * alpha
        img[y0:y1, x0:x1] = reg.astype(np.uint8)


def rect(img, x0, y0, x1, y1, color, t=1):
    fill_rect(img, x0, y0, x1, y0 + t, color)
    fill_rect(img, x0, y1 - t, x1, y1, color)
    fill_rect(img, x0, y0, x0 + t, y1, color)
    fill_rect(img, x1 - t, y0, x1, y1, color)


def fill_round_rect(img, x0, y0, x1, y1, r, color):
    """Filled rectangle with rounded corners of radius r."""
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    fill_rect(img, x0 + r, y0, x1 - r, y1, color)
    fill_rect(img, x0, y0 + r, x0 + r, y1 - r, color)
    fill_rect(img, x1 - r, y0 + r, x1, y1 - r, color)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r - 1, y0 + r), (x0 + r, y1 - r - 1), (x1 - r - 1, y1 - r - 1)):
        fill_circle(img, cx, cy, r, color)


def round_rect(img, x0, y0, x1, y1, r, fill, border=None, t=2):
    """Rounded rectangle with an optional border of thickness t."""
    if border is not None and t > 0:
        fill_round_rect(img, x0, y0, x1, y1, r, border)
        fill_round_rect(img, x0 + t, y0 + t, x1 - t, y1 - t, max(0, r - t), fill)
    else:
        fill_round_rect(img, x0, y0, x1, y1, r, fill)


def _disc_region(img, cx, cy, r):
    x0, y0, x1, y1 = _clip(img, np.floor(cx - r), np.floor(cy - r),
                           np.ceil(cx + r) + 1, np.ceil(cy + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return x0, y0, x1, y1, d2


def fill_circle(img, cx, cy, r, color):
    reg = _disc_region(img, cx, cy, r)
    if reg is not None:
        x0, y0, x1, y1, d2 = reg
        img[y0:y1, x0:x1][d2 <= r * r] = color


def ring(img, cx, cy, r, color, t=2):
    reg = _disc_region(img, cx, cy, r + t)
    if reg is not None:
        x0, y0, x1, y1, d2 = reg
        d = np.sqrt(d2)
        img[y0:y1, x0:x1][np.abs(d - r) <= t / 2.0] = color


def segment_mask(h, w, p0, p1, radius):
    """Local mask of the pixels whose distance to segment [p0,p1] <= radius.
    Returns (x0, y0, x1, y1, mask) or None if outside the image."""
    (ax, ay), (bx, by) = p0, p1
    x0 = max(0, int(np.floor(min(ax, bx) - radius)))
    y0 = max(0, int(np.floor(min(ay, by) - radius)))
    x1 = min(w, int(np.ceil(max(ax, bx) + radius)) + 1)
    y1 = min(h, int(np.ceil(max(ay, by) + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.ogrid[y0:y1, x0:x1]
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-9:
        d2 = (xx - ax) ** 2 + (yy - ay) ** 2
    else:
        # projection parameter t of each pixel on the segment, clamped [0,1]
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0.0, 1.0)
        d2 = (xx - (ax + t * vx)) ** 2 + (yy - (ay + t * vy)) ** 2
    return x0, y0, x1, y1, d2 <= radius * radius


def line(img, p0, p1, color, t=1):
    r = max(t / 2.0, 0.75)
    reg = segment_mask(img.shape[0], img.shape[1], p0, p1, r)
    if reg is not None:
        x0, y0, x1, y1, m = reg
        img[y0:y1, x0:x1][m] = color


def polyline(img, pts, color, t=1, closed=False):
    pts = [tuple(p) for p in pts]
    n = len(pts)
    for i in range(n - 1 + (1 if closed and n > 2 else 0)):
        line(img, pts[i], pts[(i + 1) % n], color, t)


def cross(img, x, y, size, color, t=2):
    line(img, (x - size, y), (x + size, y), color, t)
    line(img, (x, y - size), (x, y + size), color, t)


# --------------------------------------------------------------------------
# Text (OpenCV used for glyph rendering only)
# --------------------------------------------------------------------------
def text_size(s, scale=0.7, thick=1):
    (tw, th), base = cv2.getTextSize(s, FONT, scale, thick)
    return tw, th, base


def text(img, s, x, y, scale=0.7, color=(0, 0, 0), thick=1, anchor="lt"):
    """Draw text. anchor: 2 letters, horizontal l/c/r + vertical t/m/b."""
    tw, th, _ = text_size(s, scale, thick)
    if anchor[0] == "c":
        x -= tw // 2
    elif anchor[0] == "r":
        x -= tw
    if anchor[1] == "t":
        y += th
    elif anchor[1] == "m":
        y += th // 2
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)
    return tw, th


def wrap(s, max_w, scale=0.7, thick=1):
    """Greedy word wrapping."""
    lines = []
    for para in s.split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = word if not cur else cur + " " + word
            if text_size(trial, scale, thick)[0] <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def text_box(img, s, x, y, w, scale=0.7, color=(0, 0, 0), thick=1, spacing=1.55):
    """Wrapped paragraph; returns the y coordinate below the text."""
    lh = int(text_size("Ag", scale, thick)[1] * spacing) + 4
    for ln in wrap(s, w, scale, thick):
        text(img, ln, x, y, scale, color, thick)
        y += lh
    return y


# --------------------------------------------------------------------------
# Resampling (image display and zoom)
# --------------------------------------------------------------------------
def sample_bilinear(src, xs, ys, bg=(40, 40, 40)):
    """Bilinear sampling of `src` on the separable grid ys x xs.

    xs (W,), ys (H,) are source coordinates (pixel centres) for each output
    column / row. Since zoom involves no rotation the grid is separable,
    which keeps the computation fully vectorised.
        out = (1-fx)(1-fy) I00 + fx(1-fy) I01 + (1-fx)fy I10 + fx fy I11
    """
    h, w = src.shape[:2]
    xs = np.asarray(xs, np.float32)
    ys = np.asarray(ys, np.float32)
    vx = (xs >= -0.5) & (xs <= w - 0.5)
    vy = (ys >= -0.5) & (ys <= h - 0.5)
    xc = np.clip(xs, 0, w - 1)
    yc = np.clip(ys, 0, h - 1)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xc - x0)[None, :, None]
    fy = (yc - y0)[:, None, None]
    s = src.astype(np.float32)
    top = s[y0][:, x0] * (1 - fx) + s[y0][:, x1] * fx
    bot = s[y1][:, x0] * (1 - fx) + s[y1][:, x1] * fx
    out = (top * (1 - fy) + bot * fy + 0.5).astype(np.uint8)
    valid = vy[:, None] & vx[None, :]
    out[~valid] = bg
    return out


def warp_bilinear(src, xs, ys, bg=(40, 40, 40)):
    """Bilinear sampling of `src` at arbitrary source coordinates.

    xs, ys (H x W): source position of every output pixel (inverse mapping,
    so that every output pixel receives exactly one value - no holes).
    Used for the rotated view of the image viewer."""
    h, w = src.shape[:2]
    valid = (xs >= -0.5) & (xs <= w - 0.5) & (ys >= -0.5) & (ys <= h - 0.5)
    xc = np.clip(xs, 0, w - 1).astype(np.float32)
    yc = np.clip(ys, 0, h - 1).astype(np.float32)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xc - x0)[..., None]
    fy = (yc - y0)[..., None]
    top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx
    bot = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
    out = (top * (1 - fy) + bot * fy + 0.5).astype(np.uint8)
    out[~valid] = bg
    return out


def resize(src, out_w, out_h):
    h, w = src.shape[:2]
    xs = (np.arange(out_w) + 0.5) * (w / out_w) - 0.5
    ys = (np.arange(out_h) + 0.5) * (h / out_h) - 0.5
    return sample_bilinear(src, xs, ys)


def fit_size(w, h, max_w, max_h):
    s = min(max_w / w, max_h / h)
    return max(1, int(w * s)), max(1, int(h * s))


def blit(dst, src, x, y):
    """Copy src into dst at (x, y) with clipping."""
    h, w = src.shape[:2]
    X0, Y0, X1, Y1 = _clip(dst, x, y, x + w, y + h)
    if X1 > X0 and Y1 > Y0:
        dst[Y0:Y1, X0:X1] = src[Y0 - y:Y1 - y, X0 - x:X1 - x]
