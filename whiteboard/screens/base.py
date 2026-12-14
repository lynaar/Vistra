"""
base.py - Base class of all screens (state machine of the interface).

The application keeps a stack of screens: push() opens a submenu or a
page, pop() goes back, home() returns to the main menu.

Click semantics (same everywhere, so the remote is predictable):
    LEFT  click (remote "Next")     : activate the button under the pointer;
                                      on a drawing surface: pen down / up.
    RIGHT click (remote "Previous") : back / cancel (on a drawing surface:
                                      lift the pen, or undo the last stroke;
                                      in the image viewer: zoom out).
"""
from .. import gfx, ui
from . import theme


class Screen:
    title = ""
    show_home = True
    raw_projector = False     # True: the screen draws directly in projector pixels

    def __init__(self, app):
        self.app = app
        self.W, self.H = app.W, app.H
        self.cx0, self.cy0 = 0, ui.TOP_H                       # content area
        self.cx1, self.cy1 = self.W, self.H - ui.STATUS_H
        self.buttons = []

    # --------------------------------------------------------- lifecycle
    def on_enter(self):
        self.rebuild()

    def on_exit(self):
        pass

    def rebuild(self):
        self.buttons = []
        if self.show_home:
            self.buttons.append(ui.Button((12, 10, 132, ui.TOP_H - 10), "Home",
                                          self.app.home, scale=0.7))
            self.buttons.append(ui.Button((self.W - 132, 10, self.W - 12, ui.TOP_H - 10),
                                          "< Back", self.app.pop, scale=0.7))
        self.build()

    def build(self):
        """Create the screen-specific buttons (override)."""

    # --------------------------------------------------------- events
    def hit(self, pos):
        for b in reversed(self.buttons):
            if b.enabled and b.contains(pos):
                return b
        return None

    def on_click(self, kind, pos):
        b = self.hit(pos)
        if kind == "left":
            if b is not None:
                b.action()
            else:
                self.on_left_empty(pos)
        else:
            self.on_right(pos, b)

    def on_left_empty(self, pos):
        pass

    def on_right(self, pos, button):
        self.app.pop()

    def on_key(self, code):
        """Screen-specific keyboard handling; return True if consumed."""
        return False

    def update(self, dt):
        pass

    # --------------------------------------------------------- drawing
    def draw(self, img):
        """Draw the content area (override)."""

    def draw_title(self, img):
        gfx.fill_rect(img, 0, 0, self.W, ui.TOP_H, theme.SURFACE)
        tw = gfx.text_size(self.title, 0.9, 2)[0]
        half = min(tw // 2 + 55, self.W // 2 - 150)                          # stay clear of Home / Back
        x0, x1 = self.W // 2 - half, self.W // 2 + half
        y0, y1 = 12, ui.TOP_H - 6
        theme.pill(img, x0, y0, x1, y1)
        cy = (y0 + y1) // 2
        lx = x0 + 14                                                         # logo: blue square + pen
        gfx.round_rect(img, lx, cy - 15, lx + 30, cy + 15, 9, theme.PRIMARY, theme.PRIMARY, 1)
        gfx.line(img, (lx + 9, cy + 6), (lx + 21, cy - 6), theme.CARD, 4)
        gfx.line(img, (lx + 48, cy - 11), (lx + 48, cy + 11), theme.OUTLINE, 1)
        gfx.text(img, self.title, self.W // 2 + 26, cy, 0.9, theme.INK, 2, "cm")

    def cursor_color(self):
        return None

    def draw_projector(self, out):
        """Draw directly in the projector frame (raw_projector screens)."""

    def animated(self):
        """True when the content changes every frame (cache disabled)."""
        return False

    # operator (camera) window hooks
    def render_operator(self, img, frame):
        return False

    def on_operator_click(self, x, y):
        return False

    def in_content(self, pos):
        return pos is not None and self.cx0 <= pos[0] < self.cx1 and self.cy0 <= pos[1] < self.cy1