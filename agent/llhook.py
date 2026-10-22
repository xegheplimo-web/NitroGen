"""Low-level keyboard hook (WH_KEYBOARD_LL) used to record a human play session.

Raw Input never delivered a single WM_INPUT on this machine (verified with keyboard and mouse, game
focused or minimised), so labels have to come from a hook. A hook sees input before applications do,
including injected input, which is why it can be tested without a human at the keyboard.

This is more intrusive than Raw Input and anti-cheat software may dislike it: only run it while Sếp has
explicitly accepted that risk for the recording session.

    h = LLKeyboard(); h.start()
    h.on_key = lambda name, down, injected: ...
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x10

SCAN_TO_KEY = {
    0x48: "ArrowUp", 0x50: "ArrowDown", 0x4B: "ArrowLeft", 0x4D: "ArrowRight",
    0x11: "KeyW", 0x1E: "KeyA", 0x1F: "KeyS", 0x20: "KeyD",
    0x10: "KeyQ", 0x12: "KeyE", 0x2E: "KeyC", 0x2C: "KeyZ",
    0x39: "Space", 0x1C: "Enter", 0x01: "Escape", 0x2A: "ShiftLeft",
}


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wt.DWORD), ("scanCode", wt.DWORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_ulong)]


HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wt.WPARAM, wt.LPARAM)

# LPARAM is 64-bit: without explicit prototypes ctypes truncates it to c_int and every callback raises
# "OverflowError: int too long to convert" at CallNextHookEx.
user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wt.HINSTANCE, wt.DWORD]
user32.SetWindowsHookExW.restype = wt.HHOOK
user32.CallNextHookEx.argtypes = [wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM]
user32.CallNextHookEx.restype = ctypes.c_ssize_t
user32.UnhookWindowsHookEx.argtypes = [wt.HHOOK]
user32.UnhookWindowsHookEx.restype = wt.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
user32.GetMessageW.restype = ctypes.c_int
user32.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostThreadMessageW.restype = wt.BOOL


class LLKeyboard:
    def __init__(self) -> None:
        self.on_key = None
        self.events: list[tuple[float, str, bool, bool]] = []
        self.t0 = time.perf_counter()
        self._hook = None
        self._proc = HOOKPROC(self._callback)  # keep alive
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.error: str | None = None

    def _callback(self, ncode, wparam, lparam):
        if ncode == 0:
            kb = ctypes.cast(lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            name = SCAN_TO_KEY.get(kb.scanCode)
            if name:
                down = wparam in (WM_KEYDOWN, WM_SYSKEYDOWN)
                injected = bool(kb.flags & LLKHF_INJECTED)
                self.events.append((time.perf_counter() - self.t0, name, down, injected))
                if self.on_key:
                    self.on_key(name, down, injected)
        return user32.CallNextHookEx(None, ncode, wparam, lparam)

    def _run(self) -> None:
        # hMod must be NULL for a WH_KEYBOARD_LL proc that lives in this process (exe handle fails).
        self._hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._proc, None, 0)
        if not self._hook:
            self.error = f"SetWindowsHookExW failed err={ctypes.get_last_error()}"
            print("[llhook]", self.error)
            return
        msg = wt.MSG()
        while not self._stop.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        user32.UnhookWindowsHookEx(self._hook)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        for _ in range(200):
            if self._hook or self.error:
                break
            time.sleep(0.01)
        time.sleep(0.05)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            user32.PostThreadMessageW(self._thread.ident, 0x0012, 0, 0)  # WM_QUIT
            self._thread.join(timeout=2.0)


if __name__ == "__main__":
    h = LLKeyboard()
    h.on_key = lambda n, d, i: print(f"{time.perf_counter() - h.t0:6.2f} {n:12s} {'DOWN' if d else 'up  '} injected={i}")
    h.start()
    print("[llhook] listening 6s, error:", h.error)
    time.sleep(6)
    h.stop()
    print("events:", len(h.events))
