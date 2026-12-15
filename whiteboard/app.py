"""
app.py - Application core: main loop and interaction logic.

Each iteration of the main loop:
    1. acquisition   : latest camera frame                      (camera.py)
    2. detection     : marker position in the image             (detection.py)
    3. mapping       : image -> board (mm) -> screen (px)        (calibration.py)
    4. smoothing     : One Euro filter                           (filters.py)
    5. input         : remote key codes -> left/right clicks     (remote.py)
    6. interaction   : click dispatched to the current screen    (screens/*)
    7. rendering     : interface + pointer drawn with NumPy      (gfx.py, ui.py)
    8. display       : cv2.imshow on the projector window
"""
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

from . import gfx, ui
from .calibration import Calibration
from .camera import Camera, FakeCamera
from .config import resolve
from .detection import Detection, PointerDetector
from .filters import Pointer2D
from .imgproc import upsample_nearest
from .projector import ProjectorMapping
from . import filepicker
from .os_mouse import MouseHook, OSMouse
from .remote import (GlobalKeyListener, PollKeyListener, RemoteMapper,
                     codes_to_vks, key_name)

MAIN_WIN = "Smart Whiteboard"
OP_WIN = "Operator - camera view"


class App:
    def __init__(self, cfg, sim=False, fake_camera=False, windowed=False, headless=False):
        self.cfg = cfg
        d = cfg["display"]
        self.W, self.H = int(d["width"]), int(d["height"])
        self.headless = headless
        self.fullscreen = bool(d["fullscreen"]) and not windowed
        self.canvas = np.zeros((self.H, self.W, 3), np.uint8)
        self.state = {}               # persistent user data (drawings, ink)
        self.running = True
        self.messages = []

        # ---- calibration
        b = cfg["board"]
        self.calib = Calibration(b["width_mm"], b["height_mm"], self.W, self.H)
        self.calib_path = resolve(cfg, cfg["paths"]["calibration"])
        if fake_camera:   # keep the real calibration untouched while testing
            self.calib_path = self.calib_path.replace(".json", "_fake.json")
        if self.calib.load(self.calib_path):
            self.log("calibration loaded")

        # ---- projection area (interface displayed only on the whiteboard)
        self.projmap = ProjectorMapping(self.W, self.H, self.W, self.H)
        folder, base = os.path.split(self.calib_path)
        base = base.replace("calibration", "projector") if "calibration" in base else "projector_" + base
        self.proj_path = os.path.join(folder, base)
        if self.projmap.load(self.proj_path):
            self.log("projection area loaded")
        self.proj_canvas = np.zeros((self.H, self.W, 3), np.uint8)

        # ---- camera
        self.fake = None
        self.camera = None
        if fake_camera:
            self.fake = FakeCamera(b["width_mm"], b["height_mm"])
            self.fake.set_projector(self.W, self.H)
            self.camera = self.fake
        elif not sim:
            cam = Camera(cfg["camera"])
            if cam.ok:
                self.camera = cam
            else:
                self.log("camera not available -> mouse simulation mode")
        self.mouse_pointer = self.camera is None
        self.frame, self.frame_id = None, -1

        # ---- detection, pointer, remote
        mp_model = cfg["detection"].get("mediapipe_model", "models/hand_landmarker.task")
        cfg["detection"]["mediapipe_model"] = resolve(cfg, mp_model) if not os.path.isabs(mp_model) else mp_model
        self.detector = PointerDetector(cfg["detection"])
        self.last_det = Detection()
        self.pointer = Pointer2D(cfg["filter"])
        self.remote = RemoteMapper(cfg["remote"])
        self.global_keys = None
        self.key_capture = None
        self._key_seen = {}

        # ---- Windows control. Whenever the keyboard focus is NOT in our own
        # window (a file dialog, PowerPoint, a browser... is in front) the
        # tracked pointer drives the real Windows mouse and the remote keys
        # become real clicks. mode: "auto" (default), "always", "off".
        oc = cfg["os_mouse"]
        mode = str(oc.get("mode", "always" if oc.get("enabled") else "auto")).lower()
        self.os_mode = mode if mode in ("auto", "always", "off") else "auto"
        self.os_mouse = None
        self.external = False          # focus is outside our window
        self.os_move = False           # the real cursor follows the pointer
        self.native_dialog = False     # a Windows file dialog is open
        self._dialog_q = queue.Queue()
        self._fg_ours, self._fg_t = True, 0.0
        self.mouse_hook = None
        if not headless:
            try:
                self.os_mouse = OSMouse([MAIN_WIN, OP_WIN], self.W, self.H,
                                        d["window_x"], d["window_y"], self.projmap)
            except Exception as e:
                self.log("os mouse unavailable: %s" % e)
            if self.os_mouse is not None and self.os_mode != "off":
                try:
                    self.mouse_hook = MouseHook()
                except Exception as e:           # not Windows: no hook
                    self.log("mouse hook unavailable: %s" % e)
            if cfg["remote"].get("source") == "pynput" or (self.os_mouse and self.os_mode != "off"):
                self._start_global_keys()

        # ---- interaction state
        self.mouse_pos = None
        self.events = []
        self.effects = []
        self.toast = ("", 0.0)
        self.dwell_btn, self.dwell_t, self.dwell_done = None, 0.0, False
        self.fps = 0.0
        self.t_prev = time.perf_counter()
        self.show_operator = bool(cfg["interaction"].get("operator_window", True)) and self.camera is not None
        self.force_operator = False
        self._op_open = False
        self._op_front = False
        self._base, self._base_key, self._base_dirty, self._base_time = None, None, True, 0.0
        self._frame_no = 0
        self.timing = {"detect": 0.0, "ui": 0.0, "show": 0.0, "wait": 0.0}
        self.show_perf = False

        # ---- screens
        from .screens.menus import MainMenu
        self.MainMenu = MainMenu
        self.stack = []
        self.push(MainMenu(self))
        if not headless:
            self._create_windows()

        # ---- detection in a background thread: the interface no longer waits
        # for the (slow) hand detector, so the display stays fluid and the
        # Kalman filter moves the cursor smoothly between two detections.
        self._det_lock = threading.Lock()
        self._det_result = None
        self._want_mask = False
        self.threaded = (bool(cfg["interaction"].get("threaded_detection", True))
                         and not headless and self.camera is not None)
        if self.threaded:
            threading.Thread(target=self._detect_loop, daemon=True).start()

    # ================================================================ utils
    def log(self, msg):
        print("[whiteboard] " + msg)
        self.messages.append(msg)

    def notify(self, text, secs=2.5):
        self.toast = (text, time.perf_counter() + secs)

    @property
    def screen(self):
        return self.stack[-1]

    # ============================================================ navigation
    def push(self, s):
        self._base_dirty = True
        if self.stack:
            self.stack[-1].on_exit()
        self.stack.append(s)
        s.on_enter()

    def pop(self):
        self._base_dirty = True
        if len(self.stack) > 1:
            self.stack.pop().on_exit()
            self.screen.on_enter()

    def replace(self, s):
        self._base_dirty = True
        self.stack.pop().on_exit()
        self.stack.append(s)
        s.on_enter()

    def home(self):
        self._base_dirty = True
        while len(self.stack) > 1:
            self.stack.pop().on_exit()
        self.screen.on_enter()

    def reset_app(self):
        self.state.clear()
        self.pointer.lose()
        self.detector.reset()
        self.home()
        self.notify("Application reset")

    def quit(self):
        self.running = False

    # ============================================================== windows
    def _create_windows(self):
        cv2.namedWindow(MAIN_WIN, cv2.WINDOW_NORMAL)
        d = self.cfg["display"]
        cv2.moveWindow(MAIN_WIN, int(d["window_x"]), int(d["window_y"]))
        if self.fullscreen:
            cv2.setWindowProperty(MAIN_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(MAIN_WIN, self.W, self.H)
        cv2.setMouseCallback(MAIN_WIN, self._on_mouse_main)

    def toggle_operator(self):
        self.show_operator = not self.show_operator

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        cv2.setWindowProperty(MAIN_WIN, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    def _on_mouse_main(self, event, x, y, flags, param):
        # the window shows the PROJECTOR frame: convert to interface coordinates
        if getattr(self.screen, "raw_projector", False):
            self.events.append(("projmouse", event, x, y, flags))
            return
        is_click = event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
        kind = "left" if event == cv2.EVENT_LBUTTONDOWN else "right"
        # No remote: with the camera pointer, a mouse button acts like the
        # remote buttons: the click happens AT THE POINTER, wherever the
        # physical mouse is. When the hand is not tracked, the mouse clicks
        # at its own position (operator navigation).
        if (is_click and self.cfg["interaction"].get("mouse_click_at_pointer", True)
                and self.camera is not None and not self.mouse_pointer
                and self.pointer.tracked and self.pointer.pos is not None):
            self.events.append(("click", kind, "mouse"))
            return
        if self.projmap.active:
            p = self.projmap.proj_to_ui(x, y)
            self.mouse_pos = None if p is None else (int(p[0]), int(p[1]))
            if p is None:
                return            # outside the whiteboard
            x, y = self.mouse_pos
        else:
            self.mouse_pos = (x, y)
        if is_click:
            self.events.append(("mouseclick", kind, x, y))

    def _on_mouse_operator(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.events.append(("opclick", x, y))

    # ======================================================= Windows control
    def _start_global_keys(self):
        if self.global_keys is not None:
            return
        vks = codes_to_vks(self.remote.left_keys | self.remote.right_keys)
        try:
            self.global_keys = GlobalKeyListener(vks)
        except Exception as e:          # pynput not installed
            self.log("pynput unavailable (%s)" % e)
            if sys.platform == "win32":
                self.global_keys = PollKeyListener(vks)
                self.log("remote keys outside the board: polling fallback")

    def _update_os_control(self, t):
        om = self.os_mouse
        ext = move = False
        if om is not None and self.os_mode != "off":
            if t - self._fg_t > 0.1:                  # focus checked 10x/s
                self._fg_t = t
                self._fg_ours = om.foreground_is_ours()
            ext = self.native_dialog or not self._fg_ours
            move = ext or self.os_mode == "always"
        if ext != self.external:
            self.external = ext
            self._base_dirty = True
            self.dwell_btn = None
            self.notify("Windows mode: the pointer drives the PC" if ext else "Back on the board", 3)
        self.os_move = move
        if self.global_keys is not None:
            self.global_keys.suppress_active = ext
        if self.mouse_hook is not None:
            # physical mouse = remote: only while the hand is tracked
            self.mouse_hook.beat()
            self.mouse_hook.active = bool(ext and self.pointer.visible and not self.mouse_pointer
                                          and self.cfg["interaction"].get("mouse_click_at_pointer", True))

    def _drive_os_mouse(self):
        if (not self.os_move or self.mouse_pointer or self.camera is None
                or not self.pointer.visible):
            return
        # the real cursor ignores tiny moves (extra anti-jitter for Windows)
        px, py = self.pointer.x, self.pointer.y
        last = getattr(self, "_os_last", None)
        if last is not None and (px - last[0]) ** 2 + (py - last[1]) ** 2 < self.cfg["os_mouse"].get("min_move_px", 6) ** 2:
            return
        self._os_last = (px, py)
        try:
            self.os_mouse.move(px, py)
        except Exception as e:
            self.os_move = False
            self.log("os mouse error: %s" % e)

    def cycle_os_mode(self):
        modes = ["auto", "always", "off"]
        self.os_mode = modes[(modes.index(self.os_mode) + 1) % 3]
        self.cfg["os_mouse"]["mode"] = self.os_mode
        if self.os_mode != "off":
            self._start_global_keys()
        txt = {"auto": "Windows control: AUTO (when focus leaves the board)",
               "always": "Windows control: ALWAYS (cursor follows the pointer)",
               "off": "Windows control: OFF"}[self.os_mode]
        self.notify(txt, 3)

    def pick_file(self, title, filetypes, callback):
        """Open the Windows file dialog WITHOUT freezing the application:
        tracking, remote and pointer keep running so the pointer can drive
        the dialog. `callback(path_or_None)` is called from the main loop."""
        if self.native_dialog:
            self.notify("A file dialog is already open", 3)
            return
        center = None
        if self.os_mouse is not None:
            try:
                center = self.os_mouse.center()
            except Exception:
                center = None
        self.native_dialog = True

        def work():
            try:
                path = filepicker.pick_file(title, filetypes, center)
            except Exception:
                path = None
            self._dialog_q.put((callback, path))

        threading.Thread(target=work, daemon=True).start()

    def _poll_dialog(self):
        while True:
            try:
                cb, path = self._dialog_q.get_nowait()
            except queue.Empty:
                return
            self.native_dialog = False
            self._base_dirty = True
            cb(path)

    def _accept_key(self, code, src):
        """The same physical key can arrive from the OpenCV window and from
        the global hook: keep only one of the two."""
        now = time.perf_counter()
        prev = self._key_seen.get(code)
        if prev is not None and prev[1] != src and now - prev[0] < 0.25:
            self._key_seen[code] = None
            return False
        self._key_seen[code] = (now, src)
        return True

    # ============================================================== input
    def click(self, kind, source):
        pos = self.pointer.pos
        self.effects.append((pos, kind, time.perf_counter()))
        if self.external:
            # focus is in another program: a real Windows click at the
            # pointer position (never click the interface hidden behind)
            if self.os_mouse is not None and pos is not None:
                self.os_mouse.move(pos[0], pos[1])
                self.os_mouse.click(kind)
            return
        self.screen.on_click(kind, pos)

    def handle_key(self, code):
        if self.key_capture is not None:
            self.remote.feed(code)
            self.key_capture(code)
            return
        action = self.remote.feed(code)
        if action:
            self.click(action, "remote")
            return
        if self.screen.on_key(code):
            return
        ch = chr(code).lower() if 32 <= code < 127 else None
        if code == 27:
            if len(self.stack) > 1:
                self.pop()
        elif ch == "q":
            from .screens.menus import ConfirmScreen
            self.push(ConfirmScreen(self, "Quit the application?", self.quit))
        elif ch == "h":
            self.home()
        elif ch == "c":
            from .screens.calibration_screen import CalibrationScreen
            self.home()
            self.push(CalibrationScreen(self))
        elif ch == "d":
            self.toggle_operator()
        elif ch == "m" and self.camera is not None:
            self.mouse_pointer = not self.mouse_pointer
            self.pointer.lose()
            self.notify("Pointer source: " + ("MOUSE" if self.mouse_pointer else "CAMERA"))
        elif ch == "o" and self.os_mouse is not None:
            self.cycle_os_mode()
        elif ch == "f" and not self.headless:
            self.toggle_fullscreen()
        elif ch == "p":
            self.show_perf = not self.show_perf
        elif ch in ("[", "]"):
            d = self.cfg["display"]
            b = float(d.get("brightness", 1.0)) + (-0.1 if ch == "[" else 0.1)
            d["brightness"] = round(min(1.0, max(0.3, b)), 2)
            self.notify("Projection brightness %d %%  ([ darker, ] brighter, Save settings to keep)"
                        % (d["brightness"] * 100), 3)
        elif ch == "l":
            self.click("left", "keyboard")
        elif ch == "r":
            self.click("right", "keyboard")

    def handle_operator_click(self, x, y):
        if self.screen.on_operator_click(x, y):
            return
        if self.frame is not None:
            h, s, v = self.detector.sample_color(self.frame, x, y)
            if s < 70:
                self.notify("Colour too pale (S=%d): use a more vivid object" % s, 5)
            else:
                self.notify("Marker colour learned: H=%d S=%d V=%d (Settings > Save)" % (h, s, v), 4)

    # ============================================================ pipeline
    def _poll_detector_messages(self):
        """Outcome of the background MediaPipe loading (toast + fallback)."""
        msg = self.detector.pop_message()
        if msg is None:
            return
        kind, text = msg
        if kind == "error":
            d = self.cfg["detection"]
            back = self.detector.fallback_method or "color"
            if d["method"] == "mediapipe":
                d["method"] = back
                d["fingertip"] = "extreme" if back == "skin" else "centroid"
                self.detector.configure(d)
                self.detector.reset()
                text += "  ->  back to '%s'" % back
            self.detector.mp_error = None
            self.notify(text, 9)
            self._base_dirty = True
        else:
            self.notify(text, 4)

    def _full_frame(self, fid):
        """Full-resolution version of frame `fid` (None if not available or
        if the camera has already moved on to a newer frame)."""
        reader = getattr(self.camera, "read_full", None)
        if reader is None:
            return None
        full, full_id = reader()
        return full if full_id == fid else None

    def _board_box(self):
        """Bounding box of the calibrated board in the camera image (or None)."""
        if not self.calib.valid:
            return None
        p = self.calib.image_points
        return (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())

    def _detect_loop(self):
        """Background thread: latest camera frame -> detector -> result."""
        last = -1
        while self.running:
            frame, fid = self.camera.read()
            if frame is None or fid == last:
                time.sleep(0.003)
                continue
            last = fid
            t_frame = time.perf_counter()        # when the image was received
            try:
                det = self.detector.detect(frame, want_mask=self._want_mask,
                                           full=self._full_frame(fid), roi_board=self._board_box())
            except Exception as e:               # never kill the thread
                print("[whiteboard] detection error:", e)
                time.sleep(0.05)
                continue
            with self._det_lock:
                self._det_result = (frame, fid, det, t_frame)
            if self.fake is not None:
                time.sleep(1 / 30.0)             # synthetic camera: ~30 fps

    def update_pointer(self, t):
        self._poll_detector_messages()
        if self.fake is not None and not self.mouse_pointer:
            # the mouse plays the role of the user's hand on the board
            if self.mouse_pos is not None:
                X = self.mouse_pos[0] * self.calib.W / self.W
                Y = self.mouse_pos[1] * self.calib.H / self.H
                self.fake.set_marker_board(X, Y)
            else:
                self.fake.set_marker_board(None, None)

        if self.mouse_pointer:
            if self.mouse_pos is not None:
                self.pointer.update(self.mouse_pos[0], self.mouse_pos[1], t, "mouse", direct=True)
            else:
                self.pointer.lose()
            if self.camera is None:
                return

        want_mask = self.operator_visible() and self._frame_no % 2 == 0
        if self.threaded:
            self._want_mask = want_mask
            with self._det_lock:
                res, self._det_result = self._det_result, None
            if res is None:                       # no new detection yet:
                if not self.mouse_pointer:
                    self.pointer.coast(t)         # glide with the Kalman velocity
                return
            frame, fid, det, t_meas = res
            self.frame, self.frame_id = frame, fid
        else:
            frame, fid = self.camera.read()
            if frame is None or fid == self.frame_id:
                return
            self.frame, self.frame_id = frame, fid
            t_meas = t
            det = self.detector.detect(frame, want_mask=want_mask,
                                       full=self._full_frame(fid), roi_board=self._board_box())
        self.last_det = det
        if self.mouse_pointer:
            return
        if det.found:
            if self.calib.valid:
                u, v = self.calib.image_to_screen(det.x, det.y)
            else:   # not calibrated: plain scaling of the camera image
                u = det.x * self.W / frame.shape[1]
                v = det.y * self.H / frame.shape[0]
            u = min(max(u, -20), self.W + 20)
            v = min(max(v, -20), self.H + 20)
            if det.fresh:
                # the measurement is dated when the image was taken, then the
                # Kalman filter extrapolates it to "now": this compensates the
                # time spent in the detector (latency compensation)
                self.pointer.update(u, v, t_meas)
                self.pointer.coast(time.perf_counter())
            else:
                self.pointer.hold(t_meas)
        else:
            self.pointer.lose()

    def update_dwell(self, dt):
        if not self.cfg["interaction"].get("dwell_click") or self.external:
            self.dwell_btn = None
            return
        b = self.screen.hit(self.pointer.pos) if self.pointer.tracked else None
        if b is not self.dwell_btn:
            self.dwell_btn, self.dwell_t, self.dwell_done = b, 0.0, False
        elif b is not None and not self.dwell_done:
            self.dwell_t += dt
            if self.dwell_t >= float(self.cfg["interaction"]["dwell_time"]):
                self.dwell_done = True
                self.click("left", "dwell")

    def operator_visible(self):
        return (self.show_operator or self.force_operator) and self.camera is not None and not self.headless

    # ============================================================ rendering
    def render(self):
        """Interface image -> projector frame.
        * calibration screens draw directly in projector pixels;
        * if a projection area is calibrated, the interface is pre-distorted
          into the whiteboard quadrilateral, black elsewhere (projector.py);
        * otherwise the interface fills the whole projector frame."""
        ui_img = self.render_ui()
        scr = self.screen
        if getattr(scr, "raw_projector", False):
            scr.draw_projector(self.proj_canvas)
            out = self.proj_canvas
        elif self.projmap.active:
            out = self.projmap.warp(ui_img, self.proj_canvas)
        else:
            out = ui_img
        b = float(self.cfg["display"].get("brightness", 1.0))
        if b < 0.999:                         # dimmed projection (less light on the board)
            if getattr(self, "_dim_buf", None) is None or self._dim_buf.shape != out.shape:
                self._dim_buf = np.empty_like(out)
            cv2.convertScaleAbs(out, self._dim_buf, alpha=b)
            out = self._dim_buf
        if self.fake is not None:
            self.fake.set_projection(out)     # the synthetic camera "sees" the projection
        return out

    def _background(self):
        """Beige background (cached): light, with a fine grid."""
        if getattr(self, "_bg", None) is None:
            bg = np.empty_like(self.canvas)
            bg[:] = ui.BG
            for x in range(0, self.W, 32):
                bg[:, x] = ui.GRID_MAJOR if x % 160 == 0 else ui.GRID_MINOR
            for y in range(0, self.H, 32):
                bg[y, :] = ui.GRID_MAJOR if y % 160 == 0 else ui.GRID_MINOR
            # soft light in the centre (radial blend) for depth
            yy, xx = np.ogrid[:self.H, :self.W]
            d = np.sqrt(((xx - self.W / 2) / (self.W / 2)) ** 2 + ((yy - self.H / 2) / (self.H / 2)) ** 2)
            k = np.clip(1.0 - d, 0, 1)[..., None] * 0.35
            bg = (bg * (1 - k) + np.array([250, 252, 253]) * k).astype(np.uint8)
            self._bg = bg
        return self._bg

    def render_ui(self):
        """Draw the interface. The static part (background, content, buttons)
        is cached and redrawn only when something changed; the status bar,
        messages, click effects and the cursor are drawn on top every frame.
        This divides the drawing work per frame by about 5."""
        scr = self.screen
        p = self.pointer
        hover = scr.hit(p.pos) if p.visible else None
        now = time.perf_counter()
        dwell_active = self.dwell_btn is not None and not self.dwell_done
        key = (id(scr), id(hover) if hover is not None else None, len(scr.buttons))
        if (self._base is None or self._base_dirty or key != self._base_key or dwell_active
                or scr.animated() or now - self._base_time > 1.0):
            base = self._base if self._base is not None else np.empty_like(self.canvas)
            np.copyto(base, self._background())
            scr.draw(base)
            scr.draw_title(base)
            T = float(self.cfg["interaction"]["dwell_time"])
            for b in scr.buttons:
                dw = (self.dwell_t / T) if (b is self.dwell_btn and not self.dwell_done) else 0.0
                b.draw(base, b is hover, dw)
            self._base, self._base_key = base, key
            self._base_dirty, self._base_time = False, now
        img = self.canvas
        np.copyto(img, self._base)

        # status bar
        y0 = self.H - ui.STATUS_H
        gfx.fill_rect(img, 0, y0, self.W, self.H, ui.TOPBAR)
        gfx.fill_rect(img, 0, y0, self.W, y0 + 2, ui.ACCENT)
        src = "MOUSE" if self.mouse_pointer else ("FAKE CAM" if self.fake else "CAMERA")
        col = {"tracking": ui.OK, "mouse": ui.OK, "holding": ui.WARN}.get(p.status, ui.ERR)
        gfx.fill_circle(img, 16, y0 + ui.STATUS_H // 2, 6, col)
        r = self.remote
        last = "-" if r.last_code is None else "%s -> %s" % (key_name(r.last_code), r.last_action or "none")
        if self.show_perf:   # 'p' key: time spent in each step (ms per frame)
            tm = self.timing
            last = "detect %.0f  ui %.0f  display %.0f  wait %.0f ms" % (
                tm["detect"], tm["ui"], tm["show"], tm["wait"])
            gfx.text(img, "%s  pointer: %s   |   %s" % (src, p.status, last),
                     30, y0 + ui.STATUS_H // 2, 0.5, ui.ACCENT, 1, "lm")
        else:
            gfx.text(img, "%s  pointer: %s   |   last key: %s" % (src, p.status, last),
                     30, y0 + ui.STATUS_H // 2, 0.5, ui.INK, 1, "lm")
        cal = "calibrated" if self.calib.valid else "NOT CALIBRATED"
        gfx.text(img, "%s   %4.0f fps" % (cal, self.fps), self.W - 12, y0 + ui.STATUS_H // 2, 0.5,
                 ui.INK if self.calib.valid else ui.ERR, 1, "rm")

        # toast message
        now = time.perf_counter()
        if self.toast[0] and now < self.toast[1]:
            tw, th, _ = gfx.text_size(self.toast[0], 0.7, 1)
            x0 = (self.W - tw) // 2 - 20
            ty = ui.TOP_H + 8          # just below the title bar, never over buttons
            gfx.round_rect(img, x0, ty, x0 + tw + 40, ty + 44, 14, (30, 16, 6), ui.ACCENT2, 2)
            gfx.text(img, self.toast[0], self.W // 2, ty + 22, 0.7, (255, 255, 255), 1, "cm")

        # click effects: expanding ring (green = left, orange = right)
        keep = []
        for pos, kind, t0 in self.effects:
            a = (now - t0) / 0.35
            if a < 1.0 and pos is not None:
                gfx.ring(img, pos[0], pos[1], 14 + 30 * a, ui.OK if kind == "left" else ui.ACCENT2, 4)
                keep.append((pos, kind, t0))
        self.effects = keep

        # pointer
        if p.visible:
            pc = scr.cursor_color()
            ring_col = {"tracking": ui.ACCENT, "mouse": ui.ACCENT, "holding": ui.ACCENT2}.get(p.status, (150, 150, 150))
            if pc is not None:
                gfx.fill_circle(img, p.x, p.y, 9, pc)
            gfx.ring(img, p.x, p.y, 21, (25, 12, 4), 2)          # dark outline: visible on white too
            gfx.ring(img, p.x, p.y, 18, (255, 255, 255), 5)
            gfx.ring(img, p.x, p.y, 18, ring_col, 3)
            gfx.fill_circle(img, p.x, p.y, 3, ring_col)
        return img

    def render_operator(self):
        if self.frame is None:
            img = np.full((480, 640, 3), 40, np.uint8)
            gfx.text(img, "no camera frame", 320, 240, 0.8, (255, 255, 255), 1, "cm")
            return img
        img = self.frame.copy()
        det = self.last_det
        if det.mask is not None:
            m = upsample_nearest(det.mask, self.detector.ds, img.shape)
            img[m] = (img[m] // 2 + np.array([0, 127, 0], np.uint8))
        if det.roi is not None:
            gfx.rect(img, *det.roi, (255, 200, 0), 1)
        hand = getattr(self.detector, "_mp", None)
        if self.cfg["detection"]["method"] == "mediapipe" and hand is not None and hand.landmarks:
            lm = hand.landmarks          # 21 landmarks: draw the hand skeleton, index tip in red
            chains = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12), (9, 13, 14, 15, 16),
                      (13, 17, 18, 19, 20), (0, 17)]
            for ch in chains:
                gfx.polyline(img, [lm[i] for i in ch], (255, 255, 255), 2)
            for i, (x, y) in enumerate(lm):
                gfx.fill_circle(img, x, y, 6 if i == 8 else 3, (0, 0, 255) if i == 8 else (0, 200, 255))
        if det.found and det.bbox is not None:
            x0, y0, x1, y1 = det.bbox
            gfx.rect(img, x0, y0, x1 + 1, y1 + 1, (0, 255, 255), 1)
            gfx.cross(img, det.x, det.y, 12, (0, 0, 255), 2)
        if self.calib.valid and not isinstance(self.screen, _calib_screen_types()):
            gfx.polyline(img, self.calib.image_points, (255, 0, 255), 2, closed=True)
        self.screen.render_operator(img, self.frame)
        gfx.blend_rect(img, 0, img.shape[0] - 26, img.shape[1], img.shape[0], (0, 0, 0), 0.6)
        info = "%s | %s | area %d | click = learn marker colour | d = hide" % (
            self.cfg["detection"]["method"], det.state, det.area)
        gfx.text(img, info, 6, img.shape[0] - 13, 0.45, (255, 255, 255), 1, "lm")
        return img

    # ============================================================ main loop
    def step(self):
        t = time.perf_counter()
        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t
        self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

        self._update_os_control(t)
        self.update_pointer(t)
        self._drive_os_mouse()
        if self.mouse_hook is not None:
            for kind in self.mouse_hook.poll():
                self.events.append(("click", kind, "mouse"))
        self._poll_dialog()
        t1 = time.perf_counter()
        events, self.events = self.events, []
        if events:
            self._base_dirty = True
        for ev in events:
            if ev[0] == "click":
                self.click(ev[1], ev[2])
            elif ev[0] == "key":
                self.handle_key(ev[1])
            elif ev[0] == "mouseclick":
                pos = (ev[2], ev[3])
                self.effects.append((pos, ev[1], time.perf_counter()))
                self.screen.on_click(ev[1], pos)
            elif ev[0] == "opclick":
                self.handle_operator_click(ev[1], ev[2])
            elif ev[0] == "projmouse" and hasattr(self.screen, "on_projector_mouse"):
                self.screen.on_projector_mouse(*ev[1:])
        self.update_dwell(dt)
        self.screen.update(dt)
        img = self.render()
        t2 = time.perf_counter()
        self._ema("detect", (t1 - t) * 1000)
        self._ema("ui", (t2 - t1) * 1000)
        return img

    def _ema(self, k, v):
        self.timing[k] = 0.9 * self.timing[k] + 0.1 * v

    def run(self):
        while self.running:
            img = self.step()
            t0 = time.perf_counter()
            cv2.imshow(MAIN_WIN, img)
            self._frame_no += 1
            # the operator window is refreshed less often (every 3rd frame,
            # every 2nd during calibration): it is only a monitoring view
            op_now = self._frame_no % (2 if self.force_operator else 3) == 0
            if self.operator_visible() and (op_now or not self._op_open):
                if not self._op_open:
                    cv2.namedWindow(OP_WIN, cv2.WINDOW_AUTOSIZE)
                    cv2.setMouseCallback(OP_WIN, self._on_mouse_operator)
                    self._op_open = True
                if self.force_operator and not self._op_front:
                    # calibration: bring the camera window in front of the main one
                    try:
                        cv2.setWindowProperty(OP_WIN, cv2.WND_PROP_TOPMOST, 1)
                    except (cv2.error, AttributeError):
                        pass
                    self._op_front = True
                elif not self.force_operator and self._op_front:
                    try:
                        cv2.setWindowProperty(OP_WIN, cv2.WND_PROP_TOPMOST, 0)
                    except (cv2.error, AttributeError):
                        pass
                    self._op_front = False
                cv2.imshow(OP_WIN, self.render_operator())
            elif self._op_open and not self.operator_visible():
                cv2.destroyWindow(OP_WIN)
                self._op_open = False
            t1 = time.perf_counter()
            code = cv2.waitKeyEx(1)
            t2 = time.perf_counter()
            self._ema("show", (t1 - t0) * 1000)
            self._ema("wait", (t2 - t1) * 1000)
            if code != -1 and (self.global_keys is None or self._accept_key(code, "cv")):
                self.events.append(("key", code))
            if self.global_keys is not None:
                for c in self.global_keys.poll():
                    if self._accept_key(c, "gk"):
                        self.events.append(("key", c))
            try:
                if cv2.getWindowProperty(MAIN_WIN, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False
            except cv2.error:
                self.running = False
        if self.camera is not None:
            self.camera.release()
        cv2.destroyAllWindows()


def _calib_screen_types():
    from .screens.calibration_screen import CalibrationScreen
    return (CalibrationScreen,)