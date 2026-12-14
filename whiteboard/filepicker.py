"""
filepicker.py - "Open a file from my computer" dialog (tkinter, standard library).

pick_file() is blocking, so the application calls it from a worker thread
(App.pick_file): the main loop, the hand tracking and the remote keep running
while the dialog is open, which lets the pointer drive the dialog.
"""
import os

_last_dir = [None]


def pick_file(title, filetypes, center=None):
    """Return the chosen path, or None (cancelled / tkinter unavailable).
    `center` = (x, y) desktop position where the dialog should appear
    (the middle of the projector window)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    try:
        root = tk.Tk()
    except Exception:
        return None
    try:
        # invisible 1x1 owner window placed on the projector window: Windows
        # opens the dialog centred on its owner, i.e. on the board
        root.overrideredirect(True)
        cx, cy = center if center else (root.winfo_screenwidth() // 2,
                                        root.winfo_screenheight() // 2)
        root.geometry("1x1+%d+%d" % (cx, cy))
        root.attributes("-alpha", 0.0)
        root.attributes("-topmost", True)
        root.update()
    except Exception:
        pass
    try:
        path = filedialog.askopenfilename(parent=root, title=title, filetypes=filetypes,
                                          initialdir=_last_dir[0] or os.path.expanduser("~"))
    finally:
        root.destroy()
    if path:
        _last_dir[0] = os.path.dirname(path)
        return path
    return None