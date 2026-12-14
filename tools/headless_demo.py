"""
headless_demo.py - Scripted run of the whole application without any window,
using the synthetic camera. Saves a screenshot of each screen in
tools/screenshots/ (useful for the report and as a regression test).

    python tools/headless_demo.py
"""
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from whiteboard.app import App                      # noqa: E402
from whiteboard.config import load_config            # noqa: E402

OUT = os.path.join(ROOT, "tools", "screenshots")
os.makedirs(OUT, exist_ok=True)

cfg = load_config(os.path.join(ROOT, "config.json"))
cfg["paths"]["calibration"] = "tools/screenshots/calib_demo.json"
cfg["paths"]["drawings"] = "tools/screenshots"
for f in ("calib_demo_fake.json", "projector_calib_demo_fake.json"):    # start from scratch
    if os.path.exists(os.path.join(OUT, f)):
        os.remove(os.path.join(OUT, f))
app = App(cfg, fake_camera=True, headless=True)


def frames(n=3):
    img = None
    for _ in range(n):
        img = app.step()
        time.sleep(0.005)
    return img


def move(x, y, n=4):
    app.mouse_pos = (int(x), int(y))
    return frames(n)


def click(kind="left", x=None, y=None):
    if x is not None:
        move(x, y, 6)
    app.events.append(("click", kind, "remote"))
    return frames(2)


def shot(name, img=None):
    img = app.canvas if img is None else img
    cv2.imwrite(os.path.join(OUT, name + ".png"), img)
    print("saved", name, "| screen:", type(app.screen).__name__, "| pointer:", app.pointer.status)


def button(label):
    for b in app.screen.buttons:
        if b.label.startswith(label):
            x0, y0, x1, y1 = b.rect
            return (x0 + x1) // 2, (y0 + y1) // 2
    raise KeyError(label)


def press(label, kind="left"):
    return click(kind, *button(label))


# before calibration the camera pointer is not aligned: navigate with the mouse
app.mouse_pointer = True
# 1. main menu (not calibrated yet)
move(640, 360)
shot("01_main_menu")

# 2. calibration: operator clicks the 4 corners in the camera image
press("Settings")
shot("02_settings")
press("Camera calibration")
for (x, y) in app.fake.true_corners + np.random.default_rng(0).normal(0, 0.7, (4, 2)):
    app.events.append(("opclick", x, y))
    frames(1)
shot("03_calibration_projector")
app.frame = app.fake.read()[0]
shot("04_calibration_operator", app.render_operator())
click("left")                                     # NEXT = accept
app.mouse_pointer = False                         # from now on: camera pointer
# 3. validation: put the marker on each target and press NEXT
for _ in range(5):
    c = app.calib
    u, v = c.board_to_screen(*app.screen.targets[app.screen.i])
    move(u, v, 8)
    app.events.append(("click", "left", "remote"))
    frames(2)
shot("05_validation_results")
print("validation:", app.calib.validation)
press("Done")

# 4. pointer test
press("Pointer test")
for k in range(30):
    move(300 + k * 20, 300 + 120 * np.sin(k / 4), 2)
app.detector.detect(app.fake.read()[0], want_mask=True)
shot("06_pointer_test")
app.frame = app.fake.read()[0]
app.last_det = app.detector.detect(app.frame, want_mask=True)
shot("07_operator_view", app.render_operator())
press("< Back")

# 5. remote test with real key codes
press("Remote buttons test")
app.events.append(("key", 2228224)); frames(1)
app.events.append(("key", 2162688)); frames(1)
app.events.append(("key", 16777239)); frames(1)
shot("08_remote_test")
app.home(); frames()

# 6. drawing
press("Drawing board")
press("Red")
press("7")
click("left", 400, 250)                            # pen down
for t in np.linspace(0, 2 * np.pi, 40):
    move(560 + 150 * np.cos(t), 360 + 120 * np.sin(t), 2)
click("left")                                      # pen up
press("Blue")
click("left", 300, 550)
for x in range(300, 1060, 25):
    move(x, 550 - 80 * np.sin(x / 60), 2)
click("left")
shot("09_drawing")
# shapes: rectangle, circle, arrow (two clicks each), then rotate / zoom
press("Black")
press("Rect")
click("left", 330, 160); move(520, 260, 6); shot("09b_shape_preview"); click("left")
press("Circle")
click("left", 620, 140); click("left", 760, 280)
press("Arrow")
click("left", 330, 420); click("left", 560, 320)
press("Rot. right"); press("Rot. right")          # rotates the last object (arrow)
press("Apply to")                                 # -> ALL
press("Zoom -")
shot("09c_shapes_transformed")
press("Undo"); press("Apply to")
press("Save PNG")
app.home(); frames()

# 7. gallery + zoom
press("Image gallery")
shot("10_gallery")
press("mandelbrot")
shot("11_viewer_fit")
click("left", 700, 330)
click("left", 700, 330)
shot("12_viewer_zoom")
click("right", 700, 330)
press("Rotate right"); press("Rotate right")
shot("12b_viewer_rotated")
press("Reset view")
app.home(); frames()

# 8. lesson
press("Lesson")
shot("13_lesson_menu")
press("2. Segmentation")
shot("14_chapter_menu")
press("2.1")
press("Annotate")
click("left", 330, 300)
for t in np.linspace(0, 2 * np.pi, 30):
    move(330 + 70 * np.cos(t), 300 + 50 * np.sin(t), 2)
click("left")
shot("15_lesson_page_annotated")
press("Next >")
shot("16_lesson_page")
app.home(); frames()
press("Help")
shot("17_help")
app.home(); frames()
press("Documents")
shot("17b_documents")
press("Projet Vision")
shot("17c_pdf_page1")
press("Page >")
click("left", 640, 300)
shot("17d_pdf_page2_zoom")
print("done, fps (headless):", round(app.fps, 1))

# 9. projection area: the interface must be displayed ONLY on the whiteboard
app.cfg["projector"]["settle_s"] = 0.02
app.home(); frames()
press("Settings")
press("Projection area: AUTO")
app.mouse_pos = None                       # nobody in front of the board
frames(3)
app.events.append(("click", "left", "remote"))   # NEXT = start
for _ in range(4000):
    app.step()
    time.sleep(0.002)
    if app.screen.phase in ("done", "failed"):
        break
print("projection:", app.screen.phase, app.screen.message)
shot("18_projection_auto_result", app.step())
app.frame = app.fake.read()[0]
shot("19_projection_auto_camera", app.render_operator())
app.events.append(("click", "left", "remote"))   # NEXT = accept
frames(3)
app.home()
move(640, 380)
out = app.step()
shot("20_projector_output_main_menu", out)
app.frame = app.fake.read()[0]
shot("21_camera_view_interface_on_board", app.render_operator())
# validation again, through the pre-distorted projection
press("Settings")
press("Validate calibration")
for _ in range(5):
    u, v = app.calib.board_to_screen(*app.screen.targets[app.screen.i])
    move(u, v, 8)
    app.events.append(("click", "left", "remote"))
    frames(2)
print("validation with projection area:", app.calib.validation)
shot("22_validation_projected", app.step())
press("Done")
press("Projection area: MANUAL")
shot("23_projection_manual", app.step())
app.events.append(("key", 27)); frames()
print("end screen:", type(app.screen).__name__)
