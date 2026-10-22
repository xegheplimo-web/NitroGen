"""Global keyboard capture via Raw Input (no hooks, no DLL, no injection).

Why not GetAsyncKeyState: a background process without input in its own queue never sees keys pressed
in another window -- verified on this machine (same-process poller worked, cross-process poller stayed
empty). Raw Input with RIDEV_INPUTSINK is the documented way to receive keyboard events regardless of
focus, and it is the same API games use to read the keyboard.

    kb = RawKeyboard(); kb.start()
    kb.on_key = lambda scan, down: print(scan, down)
    kb.stop()
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

WM_INPUT = 0x00FF
WM_DESTROY = 0x0002
RID_INPUT = 0x10000003
RIM_TYPEKEYBOARD = 1
RIDEV_INPUTSINK = 0x00000100
HWND_MESSAGE = -3

# scan code -> name used across the env modules
SCAN_TO_KEY = {
    0x48: "ArrowUp", 0x50: "ArrowDown", 0x4B: "ArrowLeft", 0x4D: "ArrowRight",
    0x11: "KeyW", 0x1E: "KeyA", 0x1F: "KeyS", 0x20: "KeyD",
    0x10: "KeyQ", 0x12: "KeyE", 0x2E: "KeyC", 0x2C: "KeyZ",
    0x39: "Space", 0x1C: "Enter", 0x01: "Escape", 0x2A: "ShiftLeft",
}


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wt.USHORT), ("usUsage", wt.USHORT),
                ("dwFlags", wt.DWORD), ("hwndTarget", wt.HWND)]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wt.DWORD), ("dwSize", wt.DWORD),
                ("hDevice", wt.HANDLE), ("wParam", wt.WPARAM)]


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [("MakeCode", wt.USHORT), ("Flags", wt.USHORT), ("Reserved", wt.USHORT),
                ("VKey", wt.USHORT), ("Message", wt.UINT), ("ExtraInformation", ctypes.c_ulong)]


class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("keyboard", RAWKEYBOARD)]


WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class WNDCLASS(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR)]


# 64-bit handles must never be truncated to int: declare every prototype explicitly.
user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASS)]
user32.RegisterClassW.restype = wt.ATOM
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.CreateWindowExW.restype = wt.HWND
user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.DestroyWindow.argtypes = [wt.HWND]
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wt.UINT, wt.UINT]
user32.RegisterRawInputDevices.restype = wt.BOOL
user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, ctypes.c_void_p,
                                   ctypes.POINTER(wt.UINT), wt.UINT]
user32.GetRawInputData.restype = wt.UINT
user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
user32.GetMessageW.restype = ctypes.c_int


class RawKeyboard:
    """Message-only window + RIDEV_INPUTSINK; delivers (key_name, down) callbacks on a thread."""
    def __init__(self) -> None:
        self.on_key = None
        self._thread: threading.Thread | None = None
        self._hwnd: int | None = None
        self._stop = threading.Event()
        self._wndproc = WNDPROC(self._proc)  # keep a reference alive
        self.events: list[tuple[float, str, bool]] = []
        self.t0 = time.perf_counter()
        self.error: str | None = None
        self.msg_counts: dict[int, int] = {}
        self.mouse_events = 0

    # -- window plumbing ---------------------------------------------------------------------
    def _proc(self, hwnd, msg, wparam, lparam):
        self.msg_counts[msg] = self.msg_counts.get(msg, 0) + 1
        if msg == WM_INPUT:
            size = wt.UINT(0)
            user32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(size), ctypes.sizeof(RAWINPUTHEADER))
            if size.value:
                buf = ctypes.create_string_buffer(size.value)
                if user32.GetRawInputData(lparam, RID_INPUT, buf, ctypes.byref(size),
                                          ctypes.sizeof(RAWINPUTHEADER)) == size.value:
                    ri = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
                    if ri.header.dwType == 0:
                        self.mouse_events += 1
                    if ri.header.dwType == RIM_TYPEKEYBOARD:
                        scan = ri.keyboard.MakeCode
                        name = SCAN_TO_KEY.get(scan)
                        if name:
                            down = not (ri.keyboard.Flags & 0x01)  # bit0 = RI_KEY_BREAK
                            self.events.append((time.perf_counter() - self.t0, name, down))
                            if self.on_key:
                                self.on_key(name, down)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        hinst = kernel32.GetModuleHandleW(None)
        cls = WNDCLASS()
        cls.lpfnWndProc = self._wndproc
        cls.hInstance = hinst
        cls.lpszClassName = "HermesRawKey"
        user32.RegisterClassW(ctypes.byref(cls))
        # A real (but invisible) top-level window: some systems do not deliver raw input to windows
        # that were never shown, so create a 1x1 popup off-screen and show it without activation.
        WS_POPUP = 0x80000000
        self._hwnd = user32.CreateWindowExW(0, cls.lpszClassName, "rawkey", WS_POPUP,
                                            -200, -200, 1, 1, None, None, hinst, None)
        if not self._hwnd:
            self.error = "CreateWindowExW failed"
            print("[rawkey] CreateWindowEx failed", ctypes.get_last_error())
            return
        user32.ShowWindow(self._hwnd, 8)  # SW_SHOWNA: show without activating
        dev = (RAWINPUTDEVICE * 2)(
            RAWINPUTDEVICE(usUsagePage=0x01, usUsage=0x06, dwFlags=RIDEV_INPUTSINK, hwndTarget=self._hwnd),
            RAWINPUTDEVICE(usUsagePage=0x01, usUsage=0x02, dwFlags=RIDEV_INPUTSINK, hwndTarget=self._hwnd),
        )
        if not user32.RegisterRawInputDevices(dev, 2, ctypes.sizeof(RAWINPUTDEVICE)):
            print("[rawkey] RegisterRawInputDevices failed", ctypes.get_last_error())
        msg = wt.MSG()
        while not self._stop.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        if self._hwnd:
            user32.DestroyWindow(self._hwnd)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        for _ in range(200):
            if self._hwnd or self.error:
                break
            time.sleep(0.01)

    def stop(self) -> None:
        self._stop.set()
        if self._hwnd:
            user32.PostMessageW(self._hwnd, WM_DESTROY, 0, 0)
        if self._thread:
            self._thread.join(timeout=2.0)


if __name__ == "__main__":
    kb = RawKeyboard()
    kb.on_key = lambda n, d: print(f"{time.perf_counter() - kb.t0:7.2f} {n:12s} {'DOWN' if d else 'up'}")
    kb.start()
    print("[rawkey] listening 8s -- press arrows / S D A W")
    time.sleep(8)
    kb.stop()
    print("events:", len(kb.events))
