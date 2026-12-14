"""
documents.py - PDF reader: document list (submenu) and page viewer.

PDF pages are rasterised with PyMuPDF (`pip install pymupdf`): decoding the
PDF format and rendering its fonts and vector graphics is file decoding, like
cv2.imread for images (justified predefined function). Everything after that
is our own code: the page image is shown with the viewer of viewer.py
(bilinear zoom around the pointer, rotation, mini-map).

    NEXT on the page   = zoom in around the finger    PREVIOUS = zoom out / back
    < Page / Page >    = previous / next page
"""
import math
import os

import numpy as np

from .. import filepicker, ui
from ..config import resolve
from .menus import MenuScreen
from .viewer import ViewerScreen

PER_PAGE = 8
DPI = 130          # rendering resolution (pages ~1075 x 1520 px for A4)


def open_pdf(path):
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf              # older PyMuPDF versions
    return pymupdf.open(path)


def documents_folder(app):
    return resolve(app.cfg, app.cfg["paths"].get("documents", "assets/documents"))


def list_pdfs(app):
    folder = documents_folder(app)
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".pdf"))


class DocumentsMenu(MenuScreen):
    def __init__(self, app, page=0):
        self.paths = list_pdfs(app)
        self.page = page
        super().__init__(app, "Documents (PDF)", [], cols=2,
                         subtitle="Select a PDF (read from assets/documents) - you can write on every page")

    def get_items(self):
        a = self.app
        sel = self.paths[self.page * PER_PAGE:(self.page + 1) * PER_PAGE]
        items = [("Open from my PC...", self.browse, "choose any file on the laptop")]
        for p in sel:
            name = os.path.splitext(os.path.basename(p))[0].replace("_", " ")
            items.append((name[:34], lambda p=p: self.open_doc(p)))
        npages = max(1, math.ceil(len(self.paths) / PER_PAGE))
        if npages > 1:
            items.append(("Next page (%d/%d)" % (self.page + 1, npages),
                          lambda: a.replace(DocumentsMenu(a, (self.page + 1) % npages))))
        if not items:
            items.append(("(no PDF found)", lambda: a.notify("Put PDF files in assets/documents")))
        return items


    def browse(self):
        self.app.pick_file("Choose a PDF", [("PDF files", "*.pdf"), ("All files", "*.*")],
                           self._browsed)

    def _browsed(self, path):
        if path:
            self.open_doc(path)
        else:
            self.app.notify("No file chosen (or tkinter missing: copy the PDF into assets/documents)", 5)

    def open_doc(self, path):
        scr = PdfScreen.open(self.app, path)
        if scr is not None:
            self.app.push(scr)


class PdfScreen(ViewerScreen):
    _cache = {}

    @classmethod
    def open(cls, app, path):
        """Open a PDF; returns the screen, or None (with a message) on error."""
        try:
            doc = cls._cache.get(path) or open_pdf(path)
        except Exception as e:
            app.notify("Cannot open PDF (pip install pymupdf): %s" % str(e)[:60], 6)
            return None
        cls._cache[path] = doc
        return cls(app, path, doc)

    def __init__(self, app, path, doc):
        self.doc = doc
        self.path = path
        self.n = doc.page_count
        self.page_i = 0
        self.pages = {}
        self.name = os.path.basename(path)
        super().__init__(app, path, self.render_page(0))
        self.title = "%s  -  page 1 / %d" % (self.name, self.n)

    def render_page(self, i):
        if i not in self.pages:
            pix = self.doc[i].get_pixmap(dpi=DPI)
            a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            self.pages[i] = np.ascontiguousarray(a[..., 2::-1] if pix.n >= 3 else np.repeat(a, 3, 2))  # RGB -> BGR
        return self.pages[i]

    def goto(self, i):
        if not 0 <= i < self.n:
            self.app.notify("First page" if i < 0 else "Last page")
            return
        self.page_i = i
        self.set_image(self.render_page(i))
        self.title = "%s  -  page %d / %d" % (self.name, i + 1, self.n)
        self.app._base_dirty = True

    def ink_key(self):
        return (self.path, self.page_i)          # one annotation list per PDF page

    def night_filter(self, view):
        # PDF in night mode: inverted page (dark background, light text),
        # slightly dimmed - a white page no longer floods the camera
        inv = 255 - view
        return inv - (inv >> 3)

    def bottom_specs(self):
        return [("< Page", lambda: self.goto(self.page_i - 1)), ("Page >", lambda: self.goto(self.page_i + 1)),
                ("Zoom +", self.zoom_in_center), ("Zoom -", self.zoom_out),
                ("Reset view", self.reset), ("Documents", self.app.pop)]
