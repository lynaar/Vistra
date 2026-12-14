"""
lesson.py - Teaching content: lesson menu -> chapter menu -> pages.

The lesson is described in assets/lesson.json:
    {"title": ..., "chapters": [{"title": ..., "pages": [
        {"title": ..., "text": "...", "image": "lesson/xxx.png"}, ...]}]}
Pages can be annotated with the pen (a transparent ink layer per page,
kept until "Reset application").
"""
import json
import os
import time

import cv2

from .. import gfx, ui
from ..config import resolve
from ..filters import StrokeGuard
from .base import Screen
from .menus import MenuScreen


def load_lesson(app):
    path = resolve(app.cfg, app.cfg["paths"]["lesson"])
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {"title": "Lesson", "chapters": [{"title": "Empty", "pages": [
            {"title": "No lesson file", "text": "assets/lesson.json was not found."}]}]}
    data["_dir"] = os.path.dirname(path)
    pages = []
    for ci, ch in enumerate(data["chapters"]):
        for pi, pg in enumerate(ch["pages"]):
            pages.append(dict(pg, chapter=ch["title"], ci=ci, pi=pi))
    data["_pages"] = pages
    return data


class LessonMenu(MenuScreen):
    def __init__(self, app):
        self.lesson = load_lesson(app)
        a = app
        items = [("Start the lesson", lambda: a.push(LessonPage(a, self.lesson, 0)),
                  "%d pages" % len(self.lesson["_pages"]))]
        for ci, ch in enumerate(self.lesson["chapters"]):
            items.append(("%d. %s" % (ci + 1, ch["title"]),
                          lambda ci=ci: a.push(ChapterMenu(a, self.lesson, ci)),
                          "%d pages" % len(ch["pages"])))
        super().__init__(app, self.lesson.get("title", "Lesson"), items,
                         subtitle="Choose a chapter")


class ChapterMenu(MenuScreen):
    def __init__(self, app, lesson, ci):
        a = app
        ch = lesson["chapters"][ci]
        items = []
        for gi, pg in enumerate(lesson["_pages"]):
            if pg["ci"] == ci:
                items.append(("%d.%d  %s" % (ci + 1, pg["pi"] + 1, pg["title"]),
                              lambda gi=gi: a.push(LessonPage(a, lesson, gi))))
        super().__init__(app, "Chapter %d: %s" % (ci + 1, ch["title"]), items,
                         subtitle="Choose a page")


class LessonPage(Screen):
    def __init__(self, app, lesson, index):
        super().__init__(app)
        self.lesson = lesson
        self.pages = lesson["_pages"]
        self.annotate = False
        self.pen_down = False
        self.color_i = 1
        self.guard = StrokeGuard()
        # page area (everything above the navigation bar)
        self.px0, self.py0 = 20, self.cy0 + 10
        self.px1, self.py1 = self.W - 20, self.cy1 - 78
        self.inks = app.state.setdefault("lesson_ink", {})
        self._img_cache = {}
        self.goto(index)

    # ------------------------------------------------------------ pages
    def goto(self, index):
        self.index = max(0, min(len(self.pages) - 1, index))
        self.page = self.pages[self.index]
        self.title = "%s  -  %s" % (self.page["chapter"], self.page["title"])
        self.pen_down = False
        if self.index not in self.inks:
            self.inks[self.index] = ui.InkLayer(self.px1 - self.px0, self.py1 - self.py0)
        self.ink = self.inks[self.index]
        self.ink.end()
        if self.buttons:
            self.rebuild()

    def next(self):
        if self.index < len(self.pages) - 1:
            self.goto(self.index + 1)
        else:
            self.app.notify("End of the lesson")

    def prev(self):
        if self.index > 0:
            self.goto(self.index - 1)
        else:
            self.app.notify("First page")

    def build(self):
        y0, y1 = self.cy1 - 66, self.cy1 - 10
        specs = [("< Prev", self.prev, False), ("Next >", self.next, False),
                 ("Annotate", self.toggle_annotate, self.annotate),
                 ("Ink: " + ui.PEN_COLORS[self.color_i][0], self.cycle_color, False),
                 ("Clear ink", self.clear_ink, False),
                 ("Contents", self.app.pop, False)]
        bw, gap = 180, 16
        x = (self.W - (len(specs) * bw + (len(specs) - 1) * gap)) // 2
        for label, act, sel in specs:
            fill = ui.PEN_COLORS[self.color_i][1] if label.startswith("Ink") else None
            self.buttons.append(ui.Button((x, y0, x + bw, y1), label, act, scale=0.65,
                                          selected=sel, fill=fill,
                                          text_color=(255, 255, 255) if fill else None))
            x += bw + gap

    def toggle_annotate(self):
        self.annotate = not self.annotate
        self.pen_down = False
        self.ink.end()
        self.app.notify("Annotation %s: left-click on the page = pen down/up"
                        % ("ON" if self.annotate else "OFF"))
        self.rebuild()

    def cycle_color(self):
        self.color_i = (self.color_i + 1) % len(ui.PEN_COLORS)
        self.ink.end()
        self.rebuild()

    def clear_ink(self):
        self.ink.clear()
        self.pen_down = False

    # ------------------------------------------------------------ events
    def in_page(self, pos):
        return pos is not None and self.px0 <= pos[0] < self.px1 and self.py0 <= pos[1] < self.py1

    def on_left_empty(self, pos):
        if self.annotate and self.in_page(pos):
            self.pen_down = not self.pen_down
            if not self.pen_down:
                self.ink.end()
        elif self.in_page(pos):
            self.next()       # without annotation, a click on the page turns it

    def on_right(self, pos, button):
        if self.pen_down:
            self.pen_down = False
            self.ink.end()
        elif self.annotate and self.in_page(pos):
            self.ink.undo()
        elif self.in_page(pos):
            self.prev()
        else:
            self.app.pop()

    def update(self, dt):
        p = self.app.pointer
        if not (self.annotate and self.pen_down):
            return
        inside = p.visible and self.in_page(p.pos)
        if p.tracked and inside:
            now = time.perf_counter()
            if self.ink.current is not None and self.guard.is_jump(p.x, p.y, now):
                self.ink.end()
            if self.ink.current is None:
                self.ink.begin(ui.PEN_COLORS[self.color_i][1], 5)
            self.ink.add_point(p.x - self.px0, p.y - self.py0)
            self.guard.note(p.x, p.y, now)
        elif self.ink.current is not None and self.guard.should_end(p, inside):
            self.ink.end()

    def animated(self):
        return self.annotate and self.pen_down

    def cursor_color(self):
        return ui.PEN_COLORS[self.color_i][1] if (self.annotate and self.pen_down) else None

    # ------------------------------------------------------------ render
    def _image(self, rel, max_w, max_h):
        key = (rel, max_w, max_h)
        if key not in self._img_cache:
            im = cv2.imread(os.path.join(self.lesson["_dir"], rel)) if rel else None
            if im is not None:
                w, h = gfx.fit_size(im.shape[1], im.shape[0], max_w, max_h)
                im = gfx.resize(im, w, h)
            self._img_cache[key] = im
        return self._img_cache[key]

    def draw(self, img):
        gfx.fill_rect(img, self.px0, self.py0, self.px1, self.py1, ui.PANEL)
        gfx.rect(img, self.px0, self.py0, self.px1, self.py1, ui.BTN_BORDER, 1)
        pg = self.page
        x, y = self.px0 + 30, self.py0 + 26
        gfx.text(img, pg["title"], x, y, 1.05, ui.HEAD, 2)
        y += 52
        has_img = bool(pg.get("image"))
        text_w = (self.px1 - self.px0) * (0.5 if has_img else 0.9)
        for para in pg.get("text", "").split("\n"):
            bullet = para.startswith("- ")
            if bullet:
                gfx.fill_circle(img, x + 6, y + 10, 4, ui.ACCENT2)
                y = gfx.text_box(img, para[2:], x + 22, y, text_w - 22, 0.66, ui.TEXT) + 6
            else:
                y = gfx.text_box(img, para, x, y, text_w, 0.66, ui.TEXT) + 6
        if has_img:
            iw = int((self.px1 - self.px0) * 0.44)
            ih = self.py1 - self.py0 - 60
            im = self._image(pg["image"], iw, ih)
            if im is not None:
                ix = self.px1 - 25 - im.shape[1]
                iy = self.py0 + 30 + (ih - im.shape[0]) // 2
                gfx.blit(img, im, ix, iy)
                gfx.rect(img, ix - 1, iy - 1, ix + im.shape[1] + 1, iy + im.shape[0] + 1, ui.BTN_BORDER, 1)
        gfx.text(img, "page %d / %d" % (self.index + 1, len(self.pages)),
                 self.px1 - 14, self.py1 - 10, 0.55, ui.MUTED, 1, "rb")
        if self.annotate:
            gfx.text(img, "ANNOTATION MODE - pen %s" % ("DOWN" if self.pen_down else "up"),
                     self.px0 + 14, self.py1 - 10, 0.55, ui.ERR, 1, "lb")
        self.ink.composite(img, self.px0, self.py0)
