"""test_annotation.py - scripted test: write on an image and on PDF pages (headless).
    python tools/test_annotation.py   -> screenshots in tools/screenshots/annotation/
"""
import os, sys, time, math
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from whiteboard.app import App
from whiteboard.config import load_config
OUT = os.path.join(ROOT, "tools", "screenshots", "annotation"); os.makedirs(OUT, exist_ok=True)
cfg = load_config(os.path.join(ROOT, "config.json"))
cfg["paths"]["drawings"] = OUT
app = App(cfg, fake_camera=True, headless=True)
app.mouse_pointer = True
def frames(n=3):
    for _ in range(n): app.step(); time.sleep(0.003)
def move(x, y, n=2): app.mouse_pos = (int(x), int(y)); frames(n)
def click(kind="left", x=None, y=None):
    if x is not None: move(x, y, 4)
    app.events.append(("click", kind, "remote")); frames(2)
def btn(label):
    for b in app.screen.buttons:
        if b.label.startswith(label):
            x0,y0,x1,y1 = b.rect; return (x0+x1)//2, (y0+y1)//2
    raise KeyError(label)
def press(label, kind="left"): click(kind, *btn(label))
def shot(n): cv2.imwrite(os.path.join(OUT, n+".png"), app.canvas); print("saved", n, type(app.screen).__name__)
def stroke(pts):
    click("left", *pts[0])
    for p in pts[1:]: move(*p, 2)
    click("left")   # pen up

move(640,360)
# ---- image
press("Image gallery"); press("board coordinates") if any(b.label.startswith("board") for b in app.screen.buttons) else click("left", *btn(app.screen.buttons[2].label))
print(type(app.screen).__name__)
press("Write")
shot("a1_write_on")
stroke([(300+i*8, 250+40*math.sin(i/3)) for i in range(40)])
press("Blue" if False else "Purple"); stroke([(300+i*6, 420) for i in range(30)])
shot("a2_written")
# zoom in with buttons : ink must follow
press("Zoom +"); press("Zoom +")
shot("a3_zoomed")
press("Rotate right")
shot("a4_rotated")
press("Reset view")
press("Undo")
shot("a5_undo")
press("Save PNG"); print(os.listdir(OUT))
# write OFF -> click zooms
press("Write"); click("left", 500, 300); shot("a6_zoom_when_off")
# ---- PDF
while type(app.screen).__name__ != "MainMenu": app.home(); frames(3)
press("Documents"); press("Project"); print(type(app.screen).__name__)
press("Write")
stroke([(300+i*10, 300+30*math.sin(i/2)) for i in range(35)])
shot("b1_pdf_p1")
press("Page >"); shot("b2_pdf_p2_clean")
stroke([(350+i*9, 380) for i in range(30)])
press("< Page"); shot("b3_pdf_p1_again")
press("Zoom +"); press("Zoom +"); shot("b4_pdf_zoom")
