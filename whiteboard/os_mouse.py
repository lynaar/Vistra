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


class MouseHook:
    """Windows only (ctypes, no package). While `active`, the PHYSICAL mouse
    no longer moves the cursor and its buttons no longer click where the
    mouse is: the cursor belongs to the camera pointer, and each physical
    left / right button press is turned into a 'left' / 'right' event that
    the application replays as a click AT THE POINTER (the mouse is used
    like the presentation remote).

    Safety: the hook only blocks the mouse while the main loop keeps calling
    beat() (a frozen application never locks your mouse), and `active` is
    only True while the hand is tracked."""

    def __init__(self):
        if not IS_WIN:
            raise RuntimeError("mouse hook is Windows only")
        import queue
        import threading
        self.q = queue.Queue()
        self.active = False
        self.beat_t = 0.0
        self._ready = threading.Event()
        self._ok = False
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(2.0)
        if not self._ok:
            raise RuntimeError("cannot install the mouse hook")

    def beat(self):
        self.beat_t = time.perf_counter()

    def poll(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out

    def _run(self):
        u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [("pt", wintypes.POINT), ("mouseData", wintypes.DWORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_size_t)]

        u32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        u32.CallNextHookEx.restype = LRESULT
        u32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        u32.SetWindowsHookExW.restype = wintypes.HHOOK
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HMODULE

        def proc(n, wp, lp):
            if (n >= 0 and self.active and time.perf_counter() - self.beat_t < 0.5):
                info = ctypes.cast(lp, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                if not (info.flags & 0x01):                 # not injected: a real mouse event
                    if wp == 0x0201:                        # left button down
                        self.q.put("left")
                        return 1
                    if wp == 0x0204:                        # right button down
                        self.q.put("right")
                        return 1
                    if wp in (0x0202, 0x0205, 0x0200):      # button up, mouse move: swallow
                        return 1
            return u32.CallNextHookEx(None, n, wp, lp)

        self._proc = HOOKPROC(proc)                          # keep a reference
        hook = u32.SetWindowsHookExW(14, self._proc, k32.GetModuleHandleW(None), 0)   # WH_MOUSE_LL
        self._ok = bool(hook)
        self._ready.set()
        if not hook:
            return
        msg = wintypes.MSG()
        while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u32.TranslateMessage(ctypes.byref(msg))
            u32.DispatchMessageW(ctypes.byref(msg))