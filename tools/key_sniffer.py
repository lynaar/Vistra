"""
key_sniffer.py - Identify the key codes produced by the presentation remote.

Plug the remote's USB dongle, run this script, give the focus to the small
window and press each button of the remote. The code returned by
cv2.waitKeyEx() is printed, together with its usual name. Copy the codes
into config.json ("left_click_keys" for NEXT, "right_click_keys" for
PREVIOUS) - or use Settings > Remote buttons test > Learn in the application.

    python tools/key_sniffer.py            (Esc twice to quit)
    python tools/key_sniffer.py --pynput   (also show global pynput events)
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from whiteboard.remote import key_name   # noqa: E402


def main():
    listener = None
    if "--pynput" in sys.argv:
        from pynput import keyboard

        def on_press(key):
            print("   pynput:", key, "vk =", getattr(key, "vk", getattr(getattr(key, "value", None), "vk", None)))
        listener = keyboard.Listener(on_press=on_press)
        listener.start()

    img = np.full((220, 620, 3), 40, np.uint8)
    lines = ["Press the remote buttons (window must have focus)", "Esc twice = quit", ""]
    last_esc = False
    print("cv2 GUI backend codes - press the remote buttons:")
    while True:
        view = img.copy()
        for i, s in enumerate(lines[-6:]):
            cv2.putText(view, s, (12, 30 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Key sniffer", view)
        code = cv2.waitKeyEx(30)
        if code == -1:
            continue
        msg = "code %d  (0x%X)  %s" % (code, code, key_name(code))
        print(msg)
        lines.append(msg)
        if code == 27:
            if last_esc:
                break
            last_esc = True
        else:
            last_esc = False
    cv2.destroyAllWindows()
    if listener:
        listener.stop()


if __name__ == "__main__":
    main()
