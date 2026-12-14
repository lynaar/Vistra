"""test_stroke_continuity.py - the pen must not cut the writing when the camera
misses the finger for a few frames.   python tools/test_stroke_continuity.py"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from whiteboard.app import App
from whiteboard.config import load_config
from whiteboard.screens.viewer import ViewerScreen

app = App(load_config(os.path.join(ROOT, "config.json")), fake_camera=True, headless=True)
app.mouse_pointer = True
for _ in range(3): app.step()
scr = ViewerScreen(app, os.path.join(ROOT, "assets/images/board_coordinates.png"))
app.push(scr); app.step()
scr.ink_on = True; scr.set_pen(True)
P = app.pointer

def track(x, y):
    P.update(x, y, time.perf_counter(), direct=True); scr.update(0.01)
def miss(n):                      # camera misses the finger: "holding"
    for _ in range(n): P.hold(); scr.update(0.01)

for i in range(10): track(300 + 8 * i, 300)
miss(4)                           # ~130 ms without detection
for i in range(10, 20): track(300 + 8 * i, 300)
n1 = len(scr.ink.strokes)
print("short loss (4 frames)       -> strokes:", n1, "(expected 1)")

P.lose(); time.sleep(0.8); scr.update(0.01)          # long loss
n2 = len(scr.ink.strokes); open2 = scr.ink.current is not None
print("long loss (0.8 s)           -> stroke closed:", not open2, "(expected True)")

track(300, 500); track(310, 500); time.sleep(0.4); track(900, 200)   # reappears far away
print("jump after a pause          -> strokes:", len(scr.ink.strokes), "(expected 3)")
ok = n1 == 1 and not open2 and len(scr.ink.strokes) == 3
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
