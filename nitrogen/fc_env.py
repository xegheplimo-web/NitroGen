"""FC Online environment: OS-level keyboard (SendInput scancode) + DXGI capture.

Deliberately contains **no** process handle, no DLL injection, no speedhack: the game is driven the
same way a physical keyboard drives it, and pixels are read from the desktop compositor. That still
carries ban risk with XIGNCODE3 -- Sếp accepted it explicitly on 2026-10-17; do not enable this path
without that decision on record.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time

import numpy as np

user32 = ctypes.windll.user32

# The game runs at a different DPI scale than the Python process; without this, GetWindowRect returns
# logical pixels (2575x1457) while GetClientRect returns physical ones (3840x2160) and DXGI regions miss.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
except Exception:  # pragma: no cover - older Windows
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

# --- SendInput -------------------------------------------------------------------------------

INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

PUL = ctypes.POINTER(ctypes.c_ulong)


class _KBD(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", PUL)]


class _MOUSE(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", PUL)]


class _UNION(ctypes.Union):
    _fields_ = [("ki", _KBD), ("mi", _MOUSE)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("ii", _UNION)]


# Scancodes from the game's own config (buttonDataKeyBoardMouse.ini -> START_OF_CUSTOM_KEYBOARD_SETTING).
# Names match the codes used by nitrogen.soccer_env.KeyboardAdapter so the same adapter drives both envs.
SCANCODES: dict[str, tuple[int, bool]] = {
    "ArrowUp": (0x48, True), "ArrowDown": (0x50, True),
    "ArrowLeft": (0x4B, True), "ArrowRight": (0x4D, True),
    "KeyW": (0x11, False), "KeyA": (0x1E, False), "KeyS": (0x1F, False), "KeyD": (0x20, False),
    "KeyQ": (0x10, False), "KeyE": (0x12, False), "KeyC": (0x2E, False), "KeyZ": (0x2C, False),
    "Space": (0x39, False), "Enter": (0x1C, False), "Escape": (0x01, False),
    "ShiftLeft": (0x2A, False), "Tab": (0x0F, False),
}

# FC Online in-game actions (custom keyboard setting): A=lob, S=pass, D=shoot, W=through, Q=switch,
# C=LT modifier, E=RT sprint, arrows=left stick.
DEFAULT_KEYMAP = {
    "SOUTH": "KeyS",          # VB_AI_A -> pass
    "EAST": "KeyD",           # VB_AI_B -> shoot
    "WEST": "KeyA",           # VB_AI_X -> lob / cross
    "NORTH": "KeyW",          # VB_AI_Y -> through ball
    "LEFT_SHOULDER": "KeyQ",  # VB_AI_LB -> switch player
    "RIGHT_SHOULDER": "KeyZ", # VB_AI_RB
    "LEFT_TRIGGER": "KeyC",   # VB_AI_LT
    "RIGHT_TRIGGER": "KeyE",  # VB_AI_RT -> sprint
}


class Win32Keyboard:
    """Same interface as CDPPage's key_down/key_up so KeyboardAdapter can target it unchanged."""

    def __init__(self) -> None:
        self._held: set[str] = set()
        self.events = 0

    def _send(self, code: str, up: bool) -> bool:
        entry = SCANCODES.get(code)
        if entry is None:
            return False
        scan, extended = entry
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_EXTENDEDKEY if extended else 0) | (KEYEVENTF_KEYUP if up else 0)
        inp = _INPUT(type=INPUT_KEYBOARD, ii=_UNION(ki=_KBD(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=None)))
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        self.events += 1
        return sent == 1

    def key_down(self, code: str) -> bool:
        ok = self._send(code, up=False)
        if ok:
            self._held.add(code)
        return ok

    def key_up(self, code: str) -> bool:
        ok = self._send(code, up=True)
        self._held.discard(code)
        return ok

    def press(self, code: str, hold_ms: float = 40) -> None:
        self.key_down(code)
        time.sleep(hold_ms / 1000)
        self.key_up(code)

    def release_all(self) -> None:
        for code in list(self._held):
            try:
                self._send(code, up=True)
            except Exception:
                pass
        self._held.clear()


# --- window / capture -------------------------------------------------------------------------

def find_window(title_substr: str = "FC ONLINE") -> int | None:
    """Return the hwnd of the first visible top-level window whose title contains the substring."""
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def _cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if title_substr.lower() in buf.value.lower():
                found.append(hwnd)
                return False
        return True

    user32.EnumWindows(_cb, 0)
    return found[0] if found else None


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def client_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Screen-space rect of the client area (excludes title bar / borders)."""
    r = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = r.right - r.left, r.bottom - r.top
    return pt.x, pt.y, pt.x + w, pt.y + h


def foreground_title() -> str:
    hwnd = user32.GetForegroundWindow()
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def focus_window(hwnd: int) -> bool:
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.25)
    return user32.GetForegroundWindow() == hwnd


class DxgiCapture:
    """DXGI Desktop Duplication via dxcam, clamped to the virtual desktop."""

    def __init__(self, hwnd: int, size: int = 256, target_fps: int = 30):
        import dxcam

        self.hwnd = hwnd
        self.size = size
        self.cam = dxcam.create(output_color="RGB")
        if self.cam is None:
            raise RuntimeError("dxcam.create() returned None")
        self._last: np.ndarray | None = None
        self._rect = self._clamp(client_rect(hwnd))

    def _clamp(self, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        l, t, r, b = rect
        sw = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
        sh = user32.GetSystemMetrics(79)
        off_x = user32.GetSystemMetrics(76)
        off_y = user32.GetSystemMetrics(77)
        l = max(off_x, min(l, off_x + sw - 2))
        t = max(off_y, min(t, off_y + sh - 2))
        r = max(l + 2, min(r, off_x + sw))
        b = max(t + 2, min(b, off_y + sh))
        return l, t, r, b

    def refresh_rect(self) -> None:
        self._rect = self._clamp(client_rect(self.hwnd))

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return self._rect

    def grab(self) -> np.ndarray | None:
        try:
            frame = self.cam.grab(region=self._rect)
        except Exception:
            self.refresh_rect()
            frame = None
        if frame is None:
            frame = self._last
        if frame is None:
            return None
        self._last = frame
        return frame

    def obs(self) -> np.ndarray | None:
        """256x256 RGB, ready for NitroGen."""
        import cv2

        frame = self.grab()
        if frame is None:
            return None
        return cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        try:
            self.cam.release()
        except Exception:
            pass


# --- weak oracle ------------------------------------------------------------------------------

class PixelOracle:
    """FC Online exposes no state API, so 'progress' can only be inferred from pixels.

    score_region is a normalised crop (x0, y0, x1, y1) of the client area where the scoreboard lives;
    hud_change is the fraction of pixels that moved since the previous sample -- a cheap, honest
    signal that the game is rendering and reacting, not a measurement of play quality.
    """

    def __init__(self, score_region: tuple[float, float, float, float] = (0.36, 0.02, 0.64, 0.10)):
        self.region = score_region
        self._prev: np.ndarray | None = None

    def sample(self, frame: np.ndarray) -> dict:
        import cv2

        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.region
        crop = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        small = cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
        change = None
        if self._prev is not None and self._prev.shape == small.shape:
            change = float(np.abs(small - self._prev).mean())
        self._prev = small
        return {"hud_change": change, "frame_mean": float(frame.mean())}
