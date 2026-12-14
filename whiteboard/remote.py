"""
remote.py - Presentation remote input.

How the remote is seen by the OS
--------------------------------
A USB presentation remote (2.4 GHz dongle) enumerates as a standard USB HID
*keyboard*. No driver is needed: each button simply sends a key press.
Most models send  Next = Page Down,  Previous = Page Up  (some send the
Right / Left arrow keys, or B / F5 / Esc on extra buttons).

With OpenCV, key presses reach the application through cv2.waitKeyEx(),
which returns the full key code (waitKey() would truncate it to 8 bits and
make PageUp/PageDown indistinguishable). The code depends on the GUI
backend of OpenCV, hence the table below. Use tools/key_sniffer.py, or the
"Remote buttons test" screen of the application, to observe the codes
of your own remote; the screen can also learn them and save them in
config.json.

Event -> click mapping
    Next     (e.g. PageDown) -> LEFT click  at the current pointer position
    Previous (e.g. PageUp)   -> RIGHT click at the current pointer position
"""
import collections
import queue
import sys
import time

KNOWN_KEYS = {
    # Windows (Win32 backend of OpenCV): virtual-key code << 16
    2162688: "PageUp (Win)", 2228224: "PageDown (Win)",
    2424832: "Left (Win)", 2555904: "Right (Win)",
    2490368: "Up (Win)", 2621440: "Down (Win)", 7340032: "F5 (Win)",
    # Linux, Qt backend (pip opencv-python): Qt::Key values
    16777238: "PageUp (Qt)", 16777239: "PageDown (Qt)",
    16777234: "Left (Qt)", 16777236: "Right (Qt)",
    16777235: "Up (Qt)", 16777237: "Down (Qt)", 16777268: "F5 (Qt)",
    # Linux, GTK backend: X11 keysyms
    65365: "PageUp (GTK)", 65366: "PageDown (GTK)",
    65361: "Left (GTK)", 65363: "Right (GTK)", 65474: "F5 (GTK)",
    # macOS (Cocoa)
    63276: "PageUp (mac)", 63277: "PageDown (mac)",
    63234: "Left (mac)", 63235: "Right (mac)",
    13: "Enter", 32: "Space", 27: "Esc", 8: "Backspace", 9: "Tab",
}


def key_name(code):
    if code in KNOWN_KEYS:
        return KNOWN_KEYS[code]
    if 32 < code < 127:
        return "'%s'" % chr(code)
    return "code %d" % code


class RemoteMapper:
    """Translate raw key codes into 'left' / 'right' click actions."""

    def __init__(self, rcfg):
        self.cfg = rcfg
        self.history = collections.deque(maxlen=12)
        self.last_code = None
        self.last_action = None
        self.last_time = 0.0

    @property
    def left_keys(self):
        return set(int(k) for k in self.cfg["left_click_keys"])

    @property
    def right_keys(self):
        return set(int(k) for k in self.cfg["right_click_keys"])

    def feed(self, code):
        """Record a key code and return 'left', 'right' or None."""
        action = None
        if code in self.left_keys:
            action = "left"
        elif code in self.right_keys:
            action = "right"
        self.last_code, self.last_action, self.last_time = code, action, time.time()
        self.history.appendleft((time.strftime("%H:%M:%S"), code, key_name(code), action))
        return action

    def learn(self, code, action):
        """Assign `code` to the given action (and remove it from the other)."""
        mine = "left_click_keys" if action == "left" else "right_click_keys"
        other = "right_click_keys" if action == "left" else "left_click_keys"
        self.cfg[other] = [k for k in self.cfg[other] if int(k) != code]
        if code not in [int(k) for k in self.cfg[mine]]:
            self.cfg[mine].insert(0, code)


def codes_to_vks(codes):
    """OpenCV/Windows key codes (vk << 16) -> raw Windows virtual-key codes."""
    return {c >> 16 for c in codes if c % 65536 == 0 and 0 < (c >> 16) < 256}


class GlobalKeyListener:
    """System-wide keyboard hook with pynput. Works even if the OpenCV window
    does not have the focus (e.g. a Windows dialog or PowerPoint is in front).
    Codes are the Windows virtual-key codes (PageUp=33, PageDown=34,
    Left=37, Right=39) shifted the same way OpenCV does (<<16) so the same
    configuration can be used.

    While `suppress_active` is True, the remote keys (`suppress_vks`) are
    swallowed on Windows: they make a click on the board but are NOT also
    delivered to the program in front (no scrolling of the file dialog...)."""

    def __init__(self, suppress_vks=()):
        from pynput import keyboard   # imported lazily (optional dependency)
        self.q = queue.Queue()
        self.suppress_active = False
        self.suppress_vks = set(suppress_vks)
        kw = {}
        if sys.platform == "win32":
            def win_filter(msg, data):
                if self.suppress_active and data.vkCode in self.suppress_vks:
                    if msg in (0x100, 0x104):             # WM_KEYDOWN / WM_SYSKEYDOWN
                        self.q.put(int(data.vkCode) << 16)
                    self.listener.suppress_event()
                return True
            kw["win32_event_filter"] = win_filter

        def on_press(key):
            vk = getattr(key, "vk", None)
            if vk is None and hasattr(key, "value"):
                vk = getattr(key.value, "vk", None)
            if vk is not None:
                self.q.put(int(vk) << 16)

        self.listener = keyboard.Listener(on_press=on_press, **kw)
        self.listener.daemon = True
        self.listener.start()

    def poll(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out

    def stop(self):
        self.listener.stop()


class PollKeyListener:
    """Windows fallback without pynput: polls GetAsyncKeyState for the remote
    keys (no suppression: the key also reaches the program in front)."""

    def __init__(self, vks):
        import ctypes
        self._get = ctypes.windll.user32.GetAsyncKeyState
        self.vks = sorted(vks)
        self.down = set()
        self.suppress_active = False

    def poll(self):
        out = []
        for vk in self.vks:
            pressed = bool(self._get(vk) & 0x8000)
            if pressed and vk not in self.down:
                out.append(vk << 16)
            if pressed:
                self.down.add(vk)
            else:
                self.down.discard(vk)
        return out

    def stop(self):
        pass