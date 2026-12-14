"""
menus.py - Main menu, generic submenus, confirmation dialog, help page.
"""
import math

from .. import gfx, ui
from . import soft_menu, theme
from .base import Screen


class MenuScreen(Screen):
    """Generic menu: a grid of large buttons.

    items: list of (label, action[, sublabel]). `action` is a callable.
    """

    def __init__(self, app, title, items, subtitle=None, cols=None):
        super().__init__(app)
        self.title = title
        self.items = items
        self.subtitle = subtitle
        self.cols = cols

    def get_items(self):
        return self.items

    def build(self):
        items = self.get_items()
        n = len(items)
        cols = self.cols or (1 if n <= 4 else 2)
        rows = math.ceil(n / cols)
        top = self.cy0 + (95 if self.subtitle else 50)
        avail = self.cy1 - 30 - top
        gap = 18
        bh = int(min(92, (avail - (rows - 1) * gap) / rows))
        bw = 520 if cols == 1 else 430
        total_w = cols * bw + (cols - 1) * 30
        x_start = (self.W - total_w) // 2
        total_h = rows * bh + (rows - 1) * gap
        y_start = top + max(0, (avail - total_h) // 2)
        for i, it in enumerate(items):
            label, action = it[0], it[1]
            sub = it[2] if len(it) > 2 else None
            icon = it[3] if len(it) > 3 else None
            r, c = (i % rows, i // rows) if cols > 1 else (i, 0)
            x = x_start + c * (bw + 30)
            y = y_start + r * (bh + gap)
            self.buttons.append(ui.Button((x, y, x + bw, y + bh), label, action,
                                          scale=0.85, sub=sub, icon=icon))

    def draw(self, img):
        theme.background(img, self.W, self.cy0, self.cy1)
        if self.subtitle:
            cx, cy = self.W // 2, self.cy0 + 48
            half = gfx.text_size(self.subtitle, 0.7, 1)[0] // 2 + 30
            theme.pill(img, cx - half, cy - 24, cx + half, cy + 24, theme.PILL)
            for side in (-1, 1):                              # "gesture" strokes
                x = cx + side * (half + 16)
                for dy, dx in ((-12, 10), (0, 14), (12, 10)):
                    gfx.line(img, (x, cy + dy // 2), (x + side * dx, cy + dy), theme.PRIMARY, 3)
            gfx.text(img, self.subtitle, cx, cy, 0.7, theme.INK, 1, "cm")


class MainMenu(MenuScreen):
    show_home = False

    def __init__(self, app):
        from .lesson import LessonMenu
        from .drawing import DrawingScreen
        from .viewer import GalleryMenu
        from .settings import SettingsMenu
        from .documents import DocumentsMenu
        a = app
        items = [
            ("Lesson", lambda: a.push(LessonMenu(a)), "teaching sequence", "lesson"),
            ("Drawing board", lambda: a.push(DrawingScreen(a)), "free drawing", "draw"),
            ("Image gallery", lambda: a.push(GalleryMenu(a)), "display, zoom & write on them", "image"),
            ("Documents (PDF)", lambda: a.push(DocumentsMenu(a)), "read, zoom & write on PDF pages", "doc"),
            ("Settings & tools", lambda: a.push(SettingsMenu(a)), "calibration, tests", "settings"),
            ("Help", lambda: a.push(HelpScreen(a)), "how to use", "help"),
            ("Quit", lambda: a.push(ConfirmScreen(a, "Quit the application?", a.quit)), None, "quit"),
        ]
        super().__init__(app, "Smart Interactive Whiteboard", items,
                         subtitle="Point with your index finger, press NEXT to select, PREVIOUS to go back",
                         cols=2)

    def build(self):
        soft_menu.build_cards(self, self.items)

    def draw(self, img):
        soft_menu.draw_background(self, img)

    def draw_title(self, img):
        soft_menu.draw_title(self, img)

    def on_right(self, pos, button):
        self.app.notify("Main menu (use Quit to exit)")


class ConfirmScreen(Screen):
    def __init__(self, app, question, on_yes):
        super().__init__(app)
        self.title = "Confirmation"
        self.question = question
        self.on_yes = on_yes

    def build(self):
        cx, cy = self.W // 2, (self.cy0 + self.cy1) // 2
        self.buttons.append(ui.Button((cx - 260, cy + 10, cx - 30, cy + 100), "Yes",
                                      self.on_yes, fill=ui.ERR, text_color=(255, 255, 255)))
        self.buttons.append(ui.Button((cx + 30, cy + 10, cx + 260, cy + 100), "No", self.app.pop))

    def draw(self, img):
        gfx.text(img, self.question, self.W // 2, (self.cy0 + self.cy1) // 2 - 50, 1.1, ui.INK, 2, "cm")


HELP_TEXT = [
    ("Pointer", "Wear the coloured marker on your index finger (or use the pointer stick). "
                "The ring cursor follows it: blue = tracked, orange = briefly lost."),
    ("Remote", "NEXT button = left click (select, pen down/up). "
               "PREVIOUS button = right click (back, lift pen / undo, zoom out)."),
    ("Navigation", "Every screen has Home (main menu) and Back buttons in the top bar."),
    ("Drawing", "Left-click on the white area to put the pen down, move, left-click again "
                "to lift it. Choose colour and thickness in the toolbar."),
    ("Images / PDF", "Left-click on the image zooms in around the pointer, right-click zooms out. "
                    "Press Write: ON (right panel): left-click on the page = pen down/up, "
                    "right-click = lift pen / undo. Notes stay on each image / PDF page."),
    ("Operator keys", "h home  c calibration  d camera window  m mouse pointer  "
                      "f fullscreen  q quit  (keyboard of the laptop)"),
]


class HelpScreen(Screen):
    title = "Help"

    def draw(self, img):
        y = self.cy0 + 40
        for head, body in HELP_TEXT:
            gfx.text(img, head, 90, y, 0.8, ui.ACCENT2, 1)
            y = gfx.text_box(img, body, 330, y, self.W - 420, 0.68, ui.INK) + 18