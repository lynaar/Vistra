"""
os_mouse.py - Drive the real Windows mouse with the tracked pointer.

The hand pointer is computed in INTERFACE pixels (1280x720). To move the real
cursor we convert it to SCREEN pixels:

    UI pixel --(projector homography H_up, if the projection area is
                calibrated)--> projector frame pixel
             --(position / size of our window on the desktop)--> screen pixel

so the cursor lands exactly where the finger is, whatever program is shown
by the projector (file dialog, PowerPoint, browser...).

No extra package is needed on Windows (ctypes only). On other systems the
class falls back to pynput if it is installed.
"""
import sys
import time

import numpy as np

from .geometry import apply_homography

IS_WIN = sys.platform == "win32"

if IS_WIN:
    import ctypes
    from ctypes import wintypes

    _u32 = ctypes.windll.user32
    _u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    _u32.FindWindowW.restype = wintypes.HWND
    _u32.GetForegroundWindow.restype = wintypes.HWND
    _u32.IsIconic.argtypes = [wintypes.HWND]
    _u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _u32.mouse_event.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.DWORD, ctypes.c_size_t]
    _LEFT = (0x0002, 0x0004)       # MOUSEEVENTF_LEFTDOWN / LEFTUP
    _RIGHT = (0x0008, 0x0010)      # MOUSEEVENTF_RIGHTDOWN / RIGHTUP


class OSMouse:
    def __init__(self, window_titles, proj_w, proj_h, window_x=0, window_y=0, projmap=None):
        self.titles = list(window_titles)      # first = main window
        self.pw, self.ph = int(proj_w), int(proj_h)
        self.projmap = projmap
        self._fallback = (int(window_x), int(window_y), self.pw, self.ph)
        self._rect = None                      # last valid client rect on screen
        self._rect_t = 0.0
        self._pn = None
        if not IS_WIN:
            from pynput.mouse import Button, Controller      # raises if missing
            self._pn = (Controller(), Button)

    # ------------------------------------------------------------ windows
    def _hwnd(self, title):
        return _u32.FindWindowW(None, title) if IS_WIN else None

    def foreground_is_ours(self):
        """True if the window that has the keyboard focus is one of ours
        (the projector window or the camera window). A tkinter dialog is NOT
        ours here: the pointer must then drive the real mouse."""
        if not IS_WIN:
            return True
        fg = _u32.GetForegroundWindow()
        if not fg:
            return False
        return any(self._hwnd(t) == fg for t in self.titles)

    def client_rect(self):
        """(left, top, width, height) of the projector window's drawing area
        on the Windows desktop. Refreshed ~4x/s; the last valid value is kept
        while the window is minimised."""
        now = time.perf_counter()
        if self._rect is not None and now - self._rect_t < 0.25:
            return self._rect
        self._rect_t = now
        if IS_WIN:
            hwnd = self._hwnd(self.titles[0])
            if hwnd and not _u32.IsIconic(hwnd):
                r = wintypes.RECT()
                p = wintypes.POINT(0, 0)
                if _u32.GetClientRect(hwnd, ctypes.byref(r)) and _u32.ClientToScreen(hwnd, ctypes.byref(p)):
                    w, h = r.right - r.left, r.bottom - r.top
                    if w > 50 and h > 50:
                        self._rect = (p.x, p.y, w, h)
        return self._rect or self._fallback

    def center(self):
        x, y, w, h = self.client_rect()
        return int(x + w / 2), int(y + h / 2)

    # ------------------------------------------------------------ mapping
    def to_screen(self, u, v):
        pm = self.projmap
        if pm is not None and pm.active:
            px, py = apply_homography(pm.H_up, np.array([[u, v]], float))[0]
        else:
            px, py = u, v
        px = min(max(px, 0.0), self.pw - 1.0)
        py = min(max(py, 0.0), self.ph - 1.0)
        x, y, w, h = self.client_rect()
        return int(round(x + px * (w - 1) / max(self.pw - 1, 1))), \
               int(round(y + py * (h - 1) / max(self.ph - 1, 1)))

    # ------------------------------------------------------------ actions
    def move(self, u, v):
        sx, sy = self.to_screen(u, v)
        if IS_WIN:
            _u32.SetCursorPos(sx, sy)
        else:
            self._pn[0].position = (sx, sy)

    def click(self, kind):
        if IS_WIN:
            down, up = _LEFT if kind == "left" else _RIGHT
            _u32.mouse_event(down, 0, 0, 0, 0)
            _u32.mouse_event(up, 0, 0, 0, 0)
        else:
            ctl, Button = self._pn
            ctl.click(Button.left if kind == "left" else Button.right, 1)