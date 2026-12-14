"""
test_core.py - Validation of our own implementations against OpenCV
(OpenCV is used here ONLY as a reference to check the results).

    python tools/test_core.py
"""
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from whiteboard import imgproc as ip                              # noqa: E402
from whiteboard.calibration import Calibration                    # noqa: E402
from whiteboard.camera import FakeCamera                          # noqa: E402
from whiteboard.config import DEFAULTS                            # noqa: E402
from whiteboard.detection import PointerDetector                  # noqa: E402
from whiteboard.geometry import apply_homography, homography_dlt  # noqa: E402

rng = np.random.default_rng(42)
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("[%s] %-38s %s" % ("PASS" if ok else "FAIL", name, detail))


def timeit(f, n=20):
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1000


img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)

# --- HSV --------------------------------------------------------------
ours, ref = ip.bgr_to_hsv(img).astype(int), cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
dh = np.abs(ours[..., 0] - ref[..., 0])
dh = np.minimum(dh, 180 - dh)                     # hue is circular
d_sv = np.abs(ours[..., 1:] - ref[..., 1:]).max()
check("BGR->HSV vs cv2.cvtColor", dh.max() <= 1 and d_sv <= 1,
      "max |dH|=%d |dS,dV|=%d  (%.1f ms)" % (dh.max(), d_sv, timeit(lambda: ip.bgr_to_hsv(img), 5)))

# --- YCrCb ------------------------------------------------------------
d = np.abs(ip.bgr_to_ycrcb(img).astype(int) - cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(int)).max()
check("BGR->YCrCb vs cv2.cvtColor", d <= 1, "max diff=%d" % d)

# --- inRange ------------------------------------------------------------
lo, hi = (30, 50, 60), (90, 255, 220)
ok = np.array_equal(ip.in_range(img, lo, hi), cv2.inRange(img, lo, hi) > 0)
check("in_range vs cv2.inRange", ok)

# --- morphology -----------------------------------------------------------
mask = rng.random((240, 320)) > 0.7
k = np.ones((5, 5), np.uint8)
m8 = mask.astype(np.uint8)
ok_d = np.array_equal(ip.dilate(mask, 5), cv2.dilate(m8, k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
ref_e = cv2.erode(m8, k, borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
ok_e = np.array_equal(ip.erode(mask, 5), ref_e)
check("dilate 5x5 vs cv2.dilate", ok_d, "(%.2f ms)" % timeit(lambda: ip.dilate(mask, 5)))
check("erode 5x5 vs cv2.erode", ok_e, "(%.2f ms)" % timeit(lambda: ip.erode(mask, 5)))

# --- connected components ---------------------------------------------------
blobs = ip.opening(rng.random((240, 320)) > 0.55, 3)
comps = ip.connected_components(blobs, 8)
n_ref, lab_ref, stats, cent = cv2.connectedComponentsWithStats(blobs.astype(np.uint8), connectivity=8)
ours_area = np.sort(comps.area.astype(int))
ref_area = np.sort(stats[1:, cv2.CC_STAT_AREA])
ok = comps.n == n_ref - 1 and np.array_equal(ours_area, ref_area)
# centroid of the largest component
i, j = int(np.argmax(comps.area)), 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
dc = np.hypot(comps.cx[i] - cent[j][0], comps.cy[i] - cent[j][1])
check("connected components vs cv2", ok and dc < 1e-6,
      "%d blobs, centroid diff %.1e  (%.1f ms)" % (comps.n, dc, timeit(lambda: ip.connected_components(blobs), 5)))
comps4 = ip.connected_components(blobs, 4)
n4 = cv2.connectedComponents(blobs.astype(np.uint8), connectivity=4)[0] - 1
check("4-connectivity count vs cv2", comps4.n == n4, "%d blobs" % comps4.n)

# --- homography ---------------------------------------------------------------
board = np.array([[0, 0], [1600, 0], [1600, 900], [0, 900]], float)
image_pts = np.array([[118, 74], [548, 98], [584, 404], [86, 386]], float)
H = homography_dlt(image_pts, board)
Href, _ = cv2.findHomography(image_pts, board, 0)
test = rng.random((50, 2)) * [640, 480]
diff = np.abs(apply_homography(H, test) - apply_homography(Href, test)).max()
check("homography DLT vs cv2.findHomography", diff < 1e-6, "max diff %.2e mm" % diff)
# least squares with noise and 9 points
grid = np.array([[x, y] for x in (0, 800, 1600) for y in (0, 450, 900)], float)
Htrue = np.linalg.inv(H)
noisy = apply_homography(Htrue, grid) + rng.normal(0, 0.5, (9, 2))
H9 = homography_dlt(noisy, grid)
err = np.sqrt(((apply_homography(H9, apply_homography(Htrue, grid)) - grid) ** 2).sum(1)).max()
check("DLT with 9 noisy points (0.5 px)", err < 10, "max error %.2f mm" % err)

# --- rotation / zoom (geometric transformations) -----------------------------
from whiteboard import gfx                                        # noqa: E402
from whiteboard.geometry import about_point, rotation, scaling    # noqa: E402
from whiteboard.ui import InkLayer                                # noqa: E402
src = cv2.resize(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8), (320, 240), interpolation=cv2.INTER_CUBIC)
M = about_point(rotation(30), 160, 120) @ about_point(scaling(1.3), 160, 120)   # forward: src -> out
Minv = np.linalg.inv(M)
yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
xs = Minv[0, 0] * xx + Minv[0, 1] * yy + Minv[0, 2]
ys = Minv[1, 0] * xx + Minv[1, 1] * yy + Minv[1, 2]
ours = gfx.warp_bilinear(src, xs, ys, bg=(0, 0, 0)).astype(int)
ref = cv2.warpAffine(src, M[:2].astype(np.float32), (320, 240), flags=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(int)
inner = np.zeros((240, 320), bool)
inner[40:200, 60:260] = True                     # away from the image border
d = np.abs(ours - ref)[inner]
check("rotation+zoom warp vs cv2.warpAffine", d.mean() < 1.0 and np.percentile(d, 99) <= 3,
      "mean diff %.2f levels, 99%% <= %d" % (d.mean(), np.percentile(d, 99)))
ink = InkLayer(400, 300, background=(255, 255, 255))
ink.add_shape((0, 0, 0), 4, [(100, 100), (200, 100)])
ink.transform(about_point(rotation(90), 150, 100), "last")
p0, p1 = ink.strokes[0]["pts"]
ok = np.allclose(p0, (150, 50)) and np.allclose(p1, (150, 150))
ink.transform(about_point(scaling(2), 150, 100), "all")
ok = ok and np.allclose(ink.strokes[0]["pts"][0], (150, 0)) and ink.strokes[0]["size"] == 8
ink.undo(); ink.undo()
ok = ok and np.allclose(ink.strokes[0]["pts"], [(100, 100), (200, 100)])
check("shape rotate 90 / zoom x2 / undo", ok, "segment endpoints exact")

# --- projection area: projected dots -> H_pc -> board corners in the projector
from whiteboard.projector import ProjectorMapping, detect_dot    # noqa: E402
fc = FakeCamera(1600, 900)
fc.set_projector(1280, 720)
black = np.zeros((720, 1280, 3), np.uint8)
fc.set_projection(black)
ref = fc.read()[0]
P, C = [], []
for fy in (0.12, 0.5, 0.88):
    for fx in (0.1, 0.37, 0.63, 0.9):
        dot = black.copy()
        gfx.fill_circle(dot, fx * 1279, fy * 719, 14, (255, 255, 255))
        fc.set_projection(dot)
        c = detect_dot(fc.read()[0], ref)
        if c is not None:
            P.append((fx * 1279, fy * 719))
            C.append(c)
H_pc = homography_dlt(P, C)
q = apply_homography(np.linalg.inv(H_pc), fc.true_corners)          # estimated
q_true = apply_homography(np.linalg.inv(fc.H_pc_true), fc.true_corners)
e = np.sqrt(((q - q_true) ** 2).sum(1))
check("projection area from projected dots", len(P) == 12 and e.max() < 4,
      "%d/12 dots, board corners in projector: max error %.1f px" % (len(P), e.max()))
pm = ProjectorMapping(1280, 720, 1280, 720)
pm.set_corners(q_true)
uiimg = np.full((720, 1280, 3), 200, np.uint8)
out = np.zeros_like(uiimg)
pm.warp(uiimg, out)
inside = sum(np.all(out[int(y) + dy, int(x) + dx] == 200) for (x, y), (dx, dy) in
             zip(q_true, [(3, 3), (-3, 3), (-3, -3), (3, -3)]))
outside_black = np.all(out[2, 2] == 0) and np.all(out[717, 1277] == 0)
back = pm.proj_to_ui(*q_true[2])
check("interface warped into the board only", inside == 4 and outside_black and abs(back[0] - 1279) < 1,
      "UI corners on the board corners, black outside")

# --- Kalman filter of the cursor ---------------------------------------------
from whiteboard.filters import KalmanFilter2D                    # noqa: E402
T = np.arange(0, 6, 1 / 25)
X = np.array([[640 + 250 * np.sin(np.pi * max(0, t - 2)), 360.0] if t < 5 else
              [640 + 250 * np.sin(np.pi * 3), 360.0] for t in T])
Z = X + rng.normal(0, 5, X.shape)
kf = KalmanFilter2D(4000, 6)
P = np.array([kf.update(z[0], z[1], t) for t, z in zip(T, Z)])
still = T < 2
jit_raw = np.sqrt(np.mean(np.sum((Z[still] - X[still]) ** 2, 1)))
jit_kf = np.sqrt(np.mean(np.sum((P[still][10:] - X[still][10:]) ** 2, 1)))
moving = (T > 2.3) & (T < 4.9)
err_kf = np.sqrt(np.mean(np.sum((P[moving] - X[moving]) ** 2, 1)))
check("Kalman filter (cursor smoothing)", jit_kf < 0.8 * jit_raw and err_kf < 12,
      "jitter %.1f -> %.1f px when still, %.1f px RMS when moving" % (jit_raw, jit_kf, err_kf))

# --- move / turn a shape (hand manipulation) ---------------------------------------
from whiteboard.ui import InkLayer as _Ink                         # noqa: E402
from whiteboard.geometry import translation as _tr                # noqa: E402
ink2 = _Ink(400, 300, background=(255, 255, 255))
ink2.add_shape((0, 0, 0), 4, [(100, 100), (200, 100), (200, 150), (100, 150), (100, 100)])
i = ink2.pick(150, 101)
ed = ink2.begin_edit(i)
ink2.apply_edit(ed, _tr(30, 20))
ok = i == 0 and np.allclose(ink2.strokes[0]["pts"][0], (130, 120))
ink2.undo()
ok = ok and np.allclose(ink2.strokes[0]["pts"][0], (100, 100)) and ink2.pick(300, 250) is None
check("pick / move a shape / undo", ok, "shape found under the finger, moved, restored")

# --- full pipeline on the synthetic camera -------------------------------------
cam = FakeCamera(1600, 900)
cal = Calibration(1600, 900, 1280, 720)
cal.compute(cam.true_corners)
det = PointerDetector(dict(DEFAULTS["detection"]))
errs, ms = [], []
for X, Y in rng.random((40, 2)) * [1500, 800] + [50, 50]:
    cam.set_marker_board(X, Y)
    for _ in range(2):                      # confirmation frames
        f, _ = cam.read()
        t = time.perf_counter()
        d = det.detect(f)
        ms.append((time.perf_counter() - t) * 1000)
    if d.found:
        bx, by = cal.image_to_board(d.x, d.y)
        errs.append(np.hypot(bx - X, by - Y))
check("pipeline: detection + mapping", len(errs) == 40 and np.mean(errs) < 8,
      "mean error %.1f mm, max %.1f mm, detect %.1f ms/frame" % (np.mean(errs), np.max(errs), np.median(ms)))

print("\n%d / %d tests passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
