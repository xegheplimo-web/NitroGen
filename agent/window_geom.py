"""Window geometry helpers: where the *client area* sits inside a captured frame.

WGC captures the whole window (title bar + borders), while the game's own
rendering lives in the client area. Every radar coordinate in this project is a
fraction of the game view, so the chrome has to be cropped off first — otherwise
the minimap crop drifts by the title-bar height and the ball/marker are never
found (this is exactly what happened with a 2119x1398 windowed game).

Call SetProcessDpiAware first: without it GetWindowRect reports logical pixels
while the captured frame is physical, and the crop is off by the scale factor.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as wt


def set_dpi_aware() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor v2
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def client_crop(frame_shape: tuple, hwnd: int) -> tuple:
    """Return the (y0, y1, x0, x1) slice of a captured window frame that holds
    the game client area."""
    u = ctypes.windll.user32
    wr = wt.RECT()
    u.GetWindowRect(hwnd, ctypes.byref(wr))
    cr = wt.RECT()
    u.GetClientRect(hwnd, ctypes.byref(cr))
    org = wt.POINT(0, 0)
    u.ClientToScreen(hwnd, ctypes.byref(org))

    win_w = max(1, wr.right - wr.left)
    win_h = max(1, wr.bottom - wr.top)
    fh, fw = frame_shape[0], frame_shape[1]
    sx, sy = fw / win_w, fh / win_h                 # frame px per screen px

    x0 = int(round((org.x - wr.left) * sx))
    y0 = int(round((org.y - wr.top) * sy))
    x1 = int(round(x0 + cr.right * sx))
    y1 = int(round(y0 + cr.bottom * sy))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, x1), min(fh, y1)
    if x1 - x0 < 64 or y1 - y0 < 64:                # geometry hiccup -> full frame
        return (0, fh, 0, fw)
    return (y0, y1, x0, x1)


def crop_client(frame, hwnd: int):
    y0, y1, x0, x1 = client_crop(frame.shape, hwnd)
    return frame[y0:y1, x0:x1]
