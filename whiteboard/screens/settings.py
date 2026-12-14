"""
settings.py - Settings submenu and diagnostic screens
(pointer test with board coordinates, remote buttons test / learning).
"""
import collections

from .. import gfx, ui
from ..config import save_config
from ..remote import key_name
from .base import Screen
from .calibration_screen import CalibrationScreen, ValidationScreen
from .menus import ConfirmScreen, MenuScreen
from .projection_screen import ProjectorAdjustScreen, ProjectorAutoScreen


class SettingsMenu(MenuScreen):
    def __init__(self, app):
        super().__init__(app, "Settings & tools", [], cols=2)

    def get_items(self):
        a = self.app
        d = a.cfg["detection"]
        it = a.cfg["interaction"]
        cal = "calibrated" if a.calib.valid else "NOT calibrated"
        if a.calib.validation:
            cal = "mean error %.1f mm" % a.calib.validation["mean_mm"]
        return [
            ("Camera calibration", lambda: a.push(CalibrationScreen(a)), cal),
            ("Validate calibration", self.validate, "projected targets"),
            ("Projection area: AUTO", lambda: a.push(ProjectorAutoScreen(a)),
             self.proj_status()),
            ("Projection area: MANUAL", lambda: a.push(ProjectorAdjustScreen(a)), "drag the 4 corners"),
            ("Projection: " + ("ON" if a.projmap.enabled else "OFF"), self.toggle_projection,
             "interface only on the board"),
            ("Pointer test", lambda: a.push(PointerTestScreen(a)), "coordinates & tracking"),
            ("Remote buttons test", lambda: a.push(RemoteTestScreen(a)), "key codes"),
            ("Pointer: " + ("FINGERTIP" if d.get("fingertip") == "extreme" else "MARKER CENTRE"),
             self.toggle_tip, "where the pointer is placed on the blob"),
            ("Detection: " + d["method"], self.toggle_method,
             "marker / bare hand / MediaPipe"),
            ("Dwell click: " + ("ON" if it["dwell_click"] else "OFF"), self.toggle_dwell,
             "hover %.1f s = click" % it["dwell_time"]),
            ("Camera window: " + ("ON" if a.show_operator else "OFF"), self.toggle_operator, "operator view"),
            ("Save settings", self.save, "write config.json"),
            ("Reset application", lambda: a.push(ConfirmScreen(
                a, "Erase drawings and annotations?", a.reset_app)), "clear drawings, back home"),
        ]

    def proj_status(self):
        pm = self.app.projmap
        if pm.corners is None:
            return "not calibrated (full frame)"
        if pm.info and "mean_error_px" in pm.info:
            return "%d dots, error %.1f px" % (pm.info["dots_found"], pm.info["mean_error_px"])
        return "calibrated"

    def toggle_projection(self):
        pm = self.app.projmap
        pm.enabled = not pm.enabled
        if pm.corners is not None:
            pm.save(self.app.proj_path)
        self.rebuild()

    def validate(self):
        if not self.app.calib.valid:
            self.app.notify("Calibrate first")
            return
        self.app.push(ValidationScreen(self.app))

    def toggle_method(self):
        d = self.app.cfg["detection"]
        order = ["color", "skin", "mediapipe"]
        previous = d["method"] if d["method"] in order else "color"
        d["method"] = order[(order.index(previous) + 1) % 3]
        # skin = bare hand: the pointer is the fingertip (farthest point)
        d["fingertip"] = "extreme" if d["method"] == "skin" else "centroid"
        det = self.app.detector
        det.configure(d)
        det.reset()
        if d["method"] == "mediapipe":
            det.fallback_method = previous
            det.mp_error = None                     # allow a new attempt
            det.mp_hand()                           # starts loading in the background
            if det.mp_loading:
                self.app.notify("Loading MediaPipe in the background (first time: downloading "
                                "the model, needs internet)...", 6)
        self.rebuild()

    def toggle_tip(self):
        d = self.app.cfg["detection"]
        d["fingertip"] = "centroid" if d.get("fingertip") == "extreme" else "extreme"
        self.app.detector.configure(d)
        self.rebuild()

    def toggle_dwell(self):
        it = self.app.cfg["interaction"]
        it["dwell_click"] = not it["dwell_click"]
        self.rebuild()

    def toggle_operator(self):
        self.app.toggle_operator()
        self.rebuild()

    def save(self):
        save_config(self.app.cfg)
        self.app.notify("Settings saved to config.json")


class PointerTestScreen(Screen):
    """Shows the board coordinate grid and the mapped pointer position."""
    title = "Pointer test - board coordinates"

    def __init__(self, app):
        super().__init__(app)
        self.trail = collections.deque(maxlen=60)

    def update(self, dt):
        p = self.app.pointer
        if p.tracked:
            self.trail.append((p.x, p.y))

    def on_left_empty(self, pos):
        self.trail.clear()

    def animated(self):
        return True

    def draw(self, img):
        c = self.app.calib
        step = 100.0 if c.W <= 2500 else 200.0
        X = 0.0
        while X <= c.W + 1e-6:
            u, _ = c.board_to_screen(X, 0)
            gfx.line(img, (u, self.cy0), (u, self.cy1), ui.GRID_LINE, 2 if X % 500 == 0 else 1)
            if X % 500 == 0:
                gfx.text(img, "%d" % X, u + 4, self.cy1 - 8, 0.45, ui.INK_MUTED, 1, "lb")
            X += step
        Y = 0.0
        while Y <= c.H + 1e-6:
            _, v = c.board_to_screen(0, Y)
            if self.cy0 <= v <= self.cy1:
                gfx.line(img, (0, v), (self.W, v), ui.GRID_LINE, 2 if Y % 500 == 0 else 1)
                if Y % 500 == 0:
                    gfx.text(img, "%d" % Y, 4, v - 4, 0.45, ui.INK_MUTED, 1, "lb")
            Y += step
        pts = list(self.trail)
        for a, b in zip(pts[:-1], pts[1:]):
            gfx.line(img, a, b, ui.ACCENT2, 3)
        p = self.app.pointer
        d = self.app.last_det
        lines = ["status: %s" % p.status]
        if p.visible:
            bx, by = c.screen_to_board(p.x, p.y)
            lines.append("screen: (%.0f, %.0f) px" % (p.x, p.y))
            lines.append("board : (%.0f, %.0f) mm" % (bx, by))
        if d is not None and d.found:
            lines.append("image : (%.1f, %.1f) px" % (d.x, d.y))
            lines.append("blob area: %d px" % d.area)
        lines.append("calibration: " + ("OK" if c.valid else "NONE (identity scaling)"))
        lines.append("grid: %d mm, origin = top-left corner" % step)
        x0, y0 = 160, self.cy0 + 20
        gfx.blend_rect(img, x0, y0, x0 + 420, y0 + 30 + 30 * len(lines), (255, 255, 255), 0.85)
        gfx.rect(img, x0, y0, x0 + 420, y0 + 30 + 30 * len(lines), ui.BTN_BORDER, 1)
        for i, s in enumerate(lines):
            gfx.text(img, s, x0 + 14, y0 + 18 + 30 * i, 0.62, ui.TEXT, 1)
        gfx.text(img, "left click: clear trail", self.W - 20, self.cy1 - 10, 0.5, ui.INK_MUTED, 1, "rb")


class RemoteTestScreen(Screen):
    """Displays raw key codes and lets the operator teach the two buttons."""
    title = "Remote buttons test"

    def __init__(self, app):
        super().__init__(app)
        self.learning = None
        self.flash = {"left": 0.0, "right": 0.0}

    def build(self):
        y = self.cy1 - 80
        self.buttons.append(ui.Button((150, y, 520, y + 60), "Learn NEXT -> left click",
                                      lambda: self.learn("left"), scale=0.65,
                                      selected=self.learning == "left"))
        self.buttons.append(ui.Button((self.W - 520, y, self.W - 150, y + 60),
                                      "Learn PREVIOUS -> right click",
                                      lambda: self.learn("right"), scale=0.65,
                                      selected=self.learning == "right"))

    def learn(self, action):
        self.learning = action
        self.app.key_capture = self.capture
        self.app.notify("Press the remote button to assign to the %s click" % action, 4)
        self.rebuild()

    def capture(self, code):
        self.app.remote.learn(code, self.learning)
        self.app.notify("%s assigned to %s click (Save settings to keep)" % (key_name(code), self.learning), 4)
        self.learning = None
        self.app.key_capture = None
        self.rebuild()

    def on_exit(self):
        self.app.key_capture = None

    def on_click(self, kind, pos):
        self.flash[kind] = 0.4
        b = self.hit(pos)
        if kind == "left" and b is not None:
            b.action()
        # in this screen right click does NOT go back, so both buttons can be tested

    def animated(self):
        return any(v > 0 for v in self.flash.values()) or self.learning is not None

    def update(self, dt):
        for k in self.flash:
            self.flash[k] = max(0.0, self.flash[k] - dt)

    def draw(self, img):
        r = self.app.remote
        pads = [("left", "NEXT  ->  LEFT CLICK", 150), ("right", "PREVIOUS  ->  RIGHT CLICK", self.W // 2 + 30)]
        for kind, label, x in pads:
            on = self.flash[kind] > 0
            col = (ui.OK if kind == "left" else ui.ACCENT2) if on else ui.BTN
            gfx.fill_rect(img, x, self.cy0 + 30, x + self.W // 2 - 180, self.cy0 + 170, col)
            gfx.text(img, label, x + (self.W // 2 - 180) // 2, self.cy0 + 100, 0.8,
                     (255, 255, 255) if on else ui.INK, 2, "cm")
        y = self.cy0 + 205
        gfx.text(img, "Left-click codes : " + ", ".join(str(k) for k in r.cfg["left_click_keys"][:4]) + " ...",
                 150, y, 0.55, ui.INK_MUTED, 1)
        gfx.text(img, "Right-click codes: " + ", ".join(str(k) for k in r.cfg["right_click_keys"][:4]) + " ...",
                 150, y + 26, 0.55, ui.INK_MUTED, 1)
        y += 70
        gfx.text(img, "Last key events (cv2.waitKeyEx codes):", 150, y, 0.65, ui.ACCENT, 1)
        y += 34
        for t, code, name, action in list(r.history)[:6]:
            gfx.text(img, "%s   code %-9d  %-18s ->  %s" % (t, code, name, action or "(not mapped)"),
                     170, y, 0.6, ui.INK, 1)
            y += 28
