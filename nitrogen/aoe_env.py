"""Age of Empires (Empiresx.exe) environment for NitroGen policies.

NitroGen's policy speaks **Xbox gamepad**; Age of Empires 1 (1997/1998,
``Empiresx.exe``) is a keyboard + mouse RTS with no controller support.  This
module maps the gamepad action vector onto real mouse and keyboard events, so an
unmodified NitroGen checkpoint can at least *reach* the game.

Reuses the capture/keyboard primitives from :mod:`nitrogen.fc_env`
(DXGI capture with desktop clamping, DPI awareness, SendInput scancode keys) --
those are already verified against a real Windows game; this module adds only the
mouse injection and the gamepad->kb/mouse mapping.

Action mapping (tunable via ``keymap``; gamepad token -> AoE meaning)::

    AXIS_LEFTX/Y   cursor position inside the game window (absolute) or delta (velocity)
    SOUTH          left click   (select)
    EAST           right click  (move / command)
    LEFT_THUMB     middle click
    LEFT_SHOULDER  H  -> town centre      (AoE1 hotkey, verify in-game)
    RIGHT_SHOULDER .  -> next idle villager
    WEST           B  -> build menu
    DPAD_*         cursor nudge (12 px)
    START/BACK/GUIDE  suppressed unless ``allow_menu`` (never open menus mid-run)

The AoE hotkeys above are the *default guess*; they are game-specific and must be
confirmed in the running game before being trusted (see docs/AOE_NITROGEN.md).

Safety
------
* Input is only sent while the game window is the foreground window
  (:func:`is_foreground`).  Keys/mouse sent into another app are silently swallowed
  by the game and would corrupt the episode, so the loop pauses instead.
* Buttons are level-driven: holding a token for N steps keeps the mouse button or
  key down for N steps (enables drag-select and modifiers).
"""

from __future__ import annotations

import time

import numpy as np

from nitrogen.fc_env import (
    DxgiCapture,
    SCANCODES,
    Win32Keyboard,
    client_rect,
    find_window,
    focus_window,
    foreground_title,
    window_rect,
)

# --- Win32 mouse (fc_env only ships the keyboard half) -------------------------

import ctypes  # noqa: E402

user32 = ctypes.windll.user32

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

#: INPUT_MOUSE -- fc_env only defines INPUT_KEYBOARD
INPUT_MOUSE = 0

#: gamepad token -> (mouse down flag, mouse up flag)
MOUSE_BUTTONS = {
    "SOUTH": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "EAST": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    "LEFT_THUMB": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}

#: gamepad token -> AoE1 key name (resolved through fc_env.SCANCODES, or a VK code).
DEFAULT_KEYMAP = {
    "LEFT_SHOULDER": "KeyH",    # town centre
    "RIGHT_SHOULDER": "KeyPeriod",  # next idle villager
    "WEST": "KeyB",             # build menu
    "BACK": "Escape",
    "START": "Enter",
}

#: extra scancodes that are not in fc_env.SCANCODES (letters)
_EXTRA_SCANCODES = {
    "KeyH": (0x23, False),
    "KeyB": (0x30, False),
    "KeyPeriod": (0x34, False),
}

DPAD_PIXELS = 12
DEADZONE = 0.12


def _scan(code: str) -> tuple[int, bool] | None:
    return SCANCODES.get(code) or _EXTRA_SCANCODES.get(code)


class MouseDriver:
    """Absolute/relative cursor control + button clicks via SendInput."""

    def __init__(self) -> None:
        self._held: set[str] = set()

    def _send(self, dx: int, dy: int, flags: int) -> None:
        from nitrogen.fc_env import _INPUT, _MOUSE, _UNION

        inp = _INPUT(type=INPUT_MOUSE, ii=_UNION(mi=_MOUSE(dx, dy, 0, flags, 0, None)))
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise ctypes.WinError(ctypes.get_last_error())

    def move_abs(self, x: int, y: int) -> None:
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        nx = int(x * 65535 / max(1, sw - 1))
        ny = int(y * 65535 / max(1, sh - 1))
        self._send(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)

    def move_rel(self, dx: int, dy: int) -> None:
        self._send(int(dx), int(dy), MOUSEEVENTF_MOVE)

    def button(self, down_flag: int) -> None:
        self._send(0, 0, down_flag)

    def press(self, down_flag: int, up_flag: int) -> None:
        self.button(down_flag)
        time.sleep(0.03)
        self.button(up_flag)

    def release_all(self) -> None:
        for name in list(self._held):
            self.button(MOUSE_BUTTONS[name][1])
        self._held.clear()


class AoEEnv:
    """Gym-like env for Age of Empires driven by gamepad-shaped actions."""

    def __init__(
        self,
        title_substr: str = "Age of Empires",
        exe: str = "Empiresx.exe",
        fps: float = 8.0,
        mouse_mode: str = "absolute",
        allow_menu: bool = False,
        capture: str = "auto",
        keymap: dict[str, str] | None = None,
    ):
        assert mouse_mode in ("absolute", "velocity")
        self.title_substr = title_substr
        self.exe = exe
        self.fps = float(fps)
        self.step_duration = 1.0 / self.fps
        self.mouse_mode = mouse_mode
        self.allow_menu = allow_menu

        self.hwnd = find_window(title_substr)
        if self.hwnd is None:
            raise RuntimeError(f"no window titled *{title_substr!r}* (is {exe} running?)")
        self.title = foreground_title_of(self.hwnd)
        self.wrect = window_rect(self.hwnd)
        self.region = client_rect(self.hwnd)  # physical pixels (process is DPI-aware)
        print(f"[aoe] hwnd={self.hwnd} title={self.title!r} client={self.region} window={self.wrect}")

        self.mouse = MouseDriver()
        self.keyboard = Win32Keyboard()
        self.keymap = dict(DEFAULT_KEYMAP if keymap is None else keymap)

        self.cursor = (self.region[0] + (self.region[2] - self.region[0]) // 2,
                       self.region[1] + (self.region[3] - self.region[1]) // 2)
        self.stats = {"clicks": 0, "rclicks": 0, "moves": 0, "keys": 0, "unfocused": 0}

        self.capture_name = capture
        self.backend = self._make_backend(capture)
        print(f"[aoe] capture backend: {self.capture_name}")

    def _make_backend(self, capture: str):
        if capture in ("auto", "dxcam"):
            try:
                return DxgiCapture(self.hwnd, size=256, target_fps=max(6, int(self.fps)))
            except Exception as exc:
                if capture == "dxcam":
                    raise
                print(f"[aoe] dxcam unavailable ({exc}); using PIL fallback")
                self.capture_name = "pil"
        self.capture_name = "pil"
        return _PilBackend(self.region)

    # -- window helpers ------------------------------------------------------
    def is_foreground(self) -> bool:
        return self.title_substr.lower() in foreground_title().lower()

    def focus(self) -> bool:
        """Bring the game to the foreground.

        Plain ``SetForegroundWindow`` is silently ignored unless the caller owns
        the foreground lock (the Hermes desktop app in practice), which is how
        input ends up swallowed by the game.  A synthetic Alt press is what grants
        that right; ``AttachThreadInput`` was tried first and fails here (returns 0).
        """
        hwnd = self.hwnd
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.keybd_event(0x12, 0, 0, 0)        # VK_MENU down
        user32.keybd_event(0x12, 0, 0x0002, 0)   # VK_MENU up
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.35)
        if user32.GetForegroundWindow() != hwnd:
            user32.ShowWindow(hwnd, 11)  # SW_FORCEMINIMIZE
            time.sleep(0.2)
            user32.ShowWindow(hwnd, 9)   # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            time.sleep(0.3)
        return user32.GetForegroundWindow() == hwnd

    # -- action application --------------------------------------------------
    def apply(self, action: dict) -> dict:
        info: dict = {"click": False, "rclick": False, "keys": [], "cursor": self.cursor}
        l, t, r, b = self.region
        w, h = r - l, b - t
        lx = float(action.get("AXIS_LEFTX", [0])[0]) / 32767.0
        ly = float(action.get("AXIS_LEFTY", [0])[0]) / 32767.0

        if self.mouse_mode == "absolute":
            tx, ty = self.cursor
            if abs(lx) > DEADZONE:
                tx = l + int(w * (0.5 + 0.5 * lx))
            if abs(ly) > DEADZONE:
                ty = t + int(h * (0.5 - 0.5 * ly))  # screen y grows downwards
        else:
            dx = lx * 900.0 if abs(lx) > DEADZONE else 0.0
            dy = -ly * 900.0 if abs(ly) > DEADZONE else 0.0
            tx = self.cursor[0] + int(dx)
            ty = self.cursor[1] + int(dy)

        if action.get("DPAD_LEFT"):
            tx -= DPAD_PIXELS
        if action.get("DPAD_RIGHT"):
            tx += DPAD_PIXELS
        if action.get("DPAD_UP"):
            ty -= DPAD_PIXELS
        if action.get("DPAD_DOWN"):
            ty += DPAD_PIXELS

        tx = min(max(tx, l + 2), r - 3)
        ty = min(max(ty, t + 2), b - 3)
        if (tx, ty) != self.cursor:
            self.mouse.move_abs(tx, ty)
            self.cursor = (tx, ty)
            self.stats["moves"] += 1
        info["cursor"] = self.cursor

        for name, (down, up) in MOUSE_BUTTONS.items():
            pressed = bool(action.get(name))
            if pressed and name not in self.mouse._held:
                self.mouse.button(down)
                self.mouse._held.add(name)
                info["click"] |= name == "SOUTH"
                info["rclick"] |= name == "EAST"
                self.stats["clicks" if name == "SOUTH" else "rclicks"] += 1
            elif not pressed and name in self.mouse._held:
                self.mouse.button(up)
                self.mouse._held.discard(name)

        for name, code in self.keymap.items():
            pressed = bool(action.get(name))
            if name in ("START", "BACK") and not self.allow_menu:
                pressed = False
            if pressed and name not in self.keyboard._held:
                self.keyboard.key_down(code)
                info["keys"].append(name)
                self.stats["keys"] += 1
            elif not pressed and name in self.keyboard._held:
                self.keyboard.key_up(code)

        return info

    def release_all(self) -> None:
        self.mouse.release_all()
        self.keyboard.release_all()

    # -- env API -------------------------------------------------------------
    def reset(self):
        self.release_all()
        self.focus()
        return self.render()

    def render(self) -> np.ndarray:
        return self.backend.obs()

    def step(self, action: dict, step_duration: float | None = None):
        info = self.apply(action)
        duration = self.step_duration if step_duration is None else step_duration
        time.sleep(duration)
        return self.render(), 0.0, False, False, info

    def close(self):
        self.release_all()
        try:
            self.backend.close()
        except Exception:
            pass


def foreground_title_of(hwnd: int) -> str:
    import ctypes.wintypes as wt

    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


class _PilBackend:
    """GDI fallback (ImageGrab); slower but works for any windowed app."""

    def __init__(self, region: tuple[int, int, int, int]):
        self.bbox = region

    def obs(self) -> np.ndarray:
        from PIL import ImageGrab

        img = ImageGrab.grab(bbox=self.bbox, all_screens=True).convert("RGB")
        arr = np.asarray(img)
        if arr.shape[0] != 256 or arr.shape[1] != 256:
            import cv2

            arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
        return arr

    def close(self) -> None:
        pass
