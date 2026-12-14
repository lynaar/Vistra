"""theme.py - Soft-blue design (colours in BGR). Import once: it overrides ui colours."""
from .. import gfx, ui

PRIMARY = (235, 99, 37)           # #2563EB
PRIMARY_SOFT = (255, 240, 230)    # #E6F0FF
SURFACE = (255, 250, 247)         # #F7FAFF
CARD = (255, 255, 255)
PILL = (255, 246, 241)            # #F1F6FF
OUTLINE = (248, 221, 203)         # #CBDDF8
OUTLINE_SOFT = (252, 236, 226)    # #E2ECFC
INK = (42, 23, 15)                # #0F172A
MUTED = (105, 85, 71)             # #475569

for _name, _value in {
    "ACCENT": PRIMARY, "ACCENT2": (216, 78, 29), "BADGE": PRIMARY_SOFT, "LOGO": PRIMARY,
    "HAIR": OUTLINE_SOFT, "TOPBAR": SURFACE, "TOPBAR_TEXT": INK,
    "BTN": CARD, "BTN_BORDER": OUTLINE, "INK": INK, "TEXT": INK, "HEAD": INK,
    "INK_MUTED": MUTED, "MUTED": MUTED, "LABEL": MUTED,
    "PANEL": CARD, "SIDEBAR": PILL, "GRID_LINE": OUTLINE,
}.items():
    setattr(ui, _name, _value)


def pill(img, x0, y0, x1, y1, fill=CARD):
    r = (y1 - y0) // 2
    gfx.round_rect(img, x0, y0 + 4, x1, y1 + 4, r, OUTLINE_SOFT, OUTLINE_SOFT, 1)   # soft shadow
    gfx.round_rect(img, x0, y0, x1, y1, r, fill, OUTLINE, 1)


def _dots(img, x, y):
    for i in range(3):
        for j in range(4):
            gfx.fill_circle(img, x + 14 * i, y + 14 * j, 3, (245, 190, 150))


def background(img, W, y0, y1):
    """Surface + decorations: two soft corner shapes and two dot grids."""
    gfx.fill_rect(img, 0, y0, W, y1, SURFACE)
    for i in range(0, 150, 2):                       # top-left wedge
        gfx.fill_rect(img, 0, y0 + i, int(210 * (1 - i / 150) ** 0.7), y0 + i + 2, PRIMARY_SOFT)
    for i in range(0, 140, 2):                       # bottom-right wedge
        gfx.fill_rect(img, W - int(300 * (1 - i / 140) ** 0.8), y1 - i - 2, W, y1 - i, PRIMARY_SOFT)
    _dots(img, W - 60, y0 + 60)
    _dots(img, 32, y1 - 70)