"""Elevated keyboard-capture test: which user-mode path can see real keys while FC Online is foreground?

UIPI: FC Online runs elevated and every medium-integrity capture returned zero (hook_selftest.py).
This script runs ELEVATED (UAC prompt) and tests BOTH paths at the same time:

  poll  -- GetAsyncKeyState, 20ms loop. If this works, record_pad.py --input-source keyboard works
           as-is when launched elevated (cleanest: no post-merge needed).
  hook  -- WH_KEYBOARD_LL event stream (all VKs, down/up, injected flag). Works even if the poll is
           blind; needs a post-merge against the frame recorder timestamps.

Writes a result JSON when done. Launch elevated:
  Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList 'agent/kb_elevated_probe.py' -Verb RunAs
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import foreground_title  # noqa: E402

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x10
PM_REMOVE = 0x0001

HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wt.WPARAM, wt.LPARAM)
user32 = ctypes.windll.user32
user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wt.HINSTANCE, wt.DWORD]
user32.SetWindowsHookExW.restype = wt.HHOOK
user32.CallNextHookEx.argtypes = [wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM]
user32.CallNextHookEx.restype = ctypes.c_ssize_t
user32.UnhookWindowsHookEx.argtypes = [wt.HHOOK]
user32.UnhookWindowsHookEx.restype = wt.BOOL
user32.PeekMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
user32.PeekMessageW.restype = wt.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wt.SHORT


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wt.DWORD), ("scanCode", wt.DWORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_ulong)]


def is_elevated() -> bool:
    k, a = ctypes.windll.kernel32, ctypes.windll.advapi32
    tok = wt.HANDLE()
    if not a.OpenProcessToken(k.GetCurrentProcess(), 0x8, ctypes.byref(tok)):  # TOKEN_QUERY
        return False
    e = wt.DWORD()
    n = wt.DWORD()
    a.GetTokenInformation(tok, 20, ctypes.byref(e), ctypes.sizeof(e), ctypes.byref(n))  # TokenElevation
    return bool(e.value)


_t0 = time.perf_counter()
hook_events: list[dict] = []


def hook_cb(ncode, wparam, lparam):
    if ncode == 0:
        kb = ctypes.cast(lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
        down = wparam in (WM_KEYDOWN, WM_SYSKEYDOWN)
        hook_events.append({
            "t": round(time.perf_counter() - _t0, 3),
            "t_ns": time.time_ns(),
            "vk": kb.vkCode,
            "down": down,
            "injected": bool(kb.flags & LLKHF_INJECTED),
        })
    return user32.CallNextHookEx(None, ncode, wparam, lparam)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", default="out/fc/kb_elevated_probe.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "kb_elevated_probe.started").write_text(str(time.time()), encoding="utf-8")

    global _t0
    _t0 = time.perf_counter()
    proc = HOOKPROC(hook_cb)
    hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, proc, None, 0)
    msg = wt.MSG()
    poll_events: list[dict] = []
    end = _t0 + args.seconds
    while time.perf_counter() < end:
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        down = [vk for vk in range(0x08, 0x100) if user32.GetAsyncKeyState(vk) & 0x8000]
        if down:
            poll_events.append({"t": round(time.perf_counter() - _t0, 3), "vks": down})
        time.sleep(0.02)
    if hook:
        user32.UnhookWindowsHookEx(hook)

    VK_NAME = {0x57: "W", 0x41: "A", 0x53: "S", 0x44: "D", 0x5A: "Z", 0x58: "X", 0x43: "C",
               0x56: "V", 0x51: "Q", 0x45: "E", 0x10: "SHIFT", 0xA2: "LCTRL", 0xA1: "RSHIFT",
               0x25: "LEFT", 0x26: "UP", 0x27: "RIGHT", 0x28: "DOWN", 0x20: "SPACE",
               0x0D: "ENTER", 0x1B: "ESC", 0x11: "CTRL"}
    result = {
        "seconds": args.seconds,
        "elevated": is_elevated(),
        "foreground": foreground_title(),
        "hook_installed": bool(hook),
        "hook_events": len(hook_events),
        "hook_keys": sorted({VK_NAME.get(e["vk"], f"0x{e['vk']:02X}") for e in hook_events}),
        "hook_real_events": sum(1 for e in hook_events if not e["injected"]),
        "hook_injected_events": sum(1 for e in hook_events if e["injected"]),
        "poll_events": len(poll_events),
        "poll_keys": sorted({VK_NAME.get(vk, f"0x{vk:02X}") for e in poll_events for vk in e["vks"]}),
        "poll_done": bool(poll_events),
        "hook_done": bool([e for e in hook_events if not e["injected"]]),
        "verdict_poll": "WORKS" if poll_events else "BLIND",
        "verdict_hook": "WORKS" if [e for e in hook_events if not e["injected"]] else "BLIND",
        "first_hook_events": hook_events[:40],
        "first_poll_events": poll_events[:40],
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("first_")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
