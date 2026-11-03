"""Window capture via Windows.Graphics.Capture (WGC).

Why: DXGI desktop duplication can only see what is *visible on the monitor*, so
the bot goes blind the moment the game window is covered, moved off-screen or
Sếp switches to another window. WGC captures a specific window's own surface —
it keeps working while the window is behind others.

The frame comes back as BGRA (WGC's native order); we convert to BGR once per
frame so the rest of the pipeline (radar.extract wants RGB, the policy wants BGR)
is unchanged.

    cap = WgcCapture(hwnd)
    cap.start()
    frame = cap.grab()      # numpy (H, W, 3) BGR or None
    cap.stop()
"""
from __future__ import annotations

import threading
import time

import numpy as np

try:
    from windows_capture import WindowsCapture
except Exception:  # pragma: no cover - optional dependency
    WindowsCapture = None


class WgcCapture:
    def __init__(self, hwnd: int, window_name: str | None = None,
                 fps: int = 30, timeout_s: float = 3.0):
        if WindowsCapture is None:
            raise RuntimeError("windows-capture is not installed")
        self.fps = max(1, int(fps))
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()
        self._frames = 0
        self._closed = threading.Event()
        kw = {"cursor_capture": False, "draw_border": False,
              "minimum_update_interval": max(0, int(1000 / self.fps))}
        if hwnd:
            kw["window_hwnd"] = int(hwnd)
        elif window_name:
            kw["window_name"] = window_name
        else:
            raise ValueError("need hwnd or window_name")
        self._cap = WindowsCapture(**kw)
        self._timeout_s = timeout_s
        self._thread = None

        @self._cap.event
        def on_frame_arrived(frame, capture_control):  # noqa: ANN001
            buf = np.asarray(frame.frame_buffer)
            if buf.ndim == 3 and buf.shape[2] == 4:
                bgr = np.ascontiguousarray(buf[:, :, :3])
            else:
                bgr = np.ascontiguousarray(buf)
            with self._lock:
                self._latest = bgr
                self._frames += 1

        @self._cap.event
        def on_closed():  # noqa: ANN001
            self._closed.set()

    # ------------------------------------------------------------------ api
    def start(self) -> "WgcCapture":
        self._thread = threading.Thread(target=self._cap.start, daemon=True)
        self._thread.start()
        deadline = time.time() + self._timeout_s
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None:
                    return self
            time.sleep(0.02)
        raise RuntimeError("WGC produced no frame within the timeout "
                           "(window minimised or closed?)")

    def grab(self):
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    @property
    def frames(self) -> int:
        with self._lock:
            return self._frames

    def stop(self) -> None:
        try:
            self._cap.stop()
        except Exception:
            pass
