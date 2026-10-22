"""Self-test for the elevated keyboard hook: install, inject three keys, report what the hook saw.

Must run elevated: FC Online runs elevated, and UIPI silently drops both Raw Input and low-level hooks
for a higher-integrity foreground window (that is why every medium-integrity capture returned zero).

    python agent/hook_selftest.py --log out/fc/hook_selftest.txt
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llhook import LLKeyboard  # noqa: E402
from nitrogen.fc_env import Win32Keyboard, foreground_title  # noqa: E402

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x8


class TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", ctypes.c_ulong)]


def is_elevated() -> bool:
    k, a = ctypes.windll.kernel32, ctypes.windll.advapi32
    h = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, ctypes.windll.kernel32.GetCurrentProcessId())
    tok = ctypes.c_void_p()
    if not h or not a.OpenProcessToken(h, TOKEN_QUERY, ctypes.byref(tok)):
        return False
    e = TOKEN_ELEVATION()
    n = ctypes.c_ulong()
    ok = a.GetTokenInformation(tok, 20, ctypes.byref(e), ctypes.sizeof(e), ctypes.byref(n))
    return bool(ok and e.TokenIsElevated)


def main() -> int:
    log = Path("out/fc/hook_selftest.txt")
    for i, a in enumerate(sys.argv):
        if a == "--log" and i + 1 < len(sys.argv):
            log = Path(sys.argv[i + 1])
    log.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"elevated={is_elevated()} fg={foreground_title()!r}"]
    hook = LLKeyboard()
    hook.start()
    lines.append(f"hook_error={hook.error}")
    time.sleep(0.4)

    kb = Win32Keyboard()
    for key in ("ArrowRight", "KeyS", "KeyD"):
        kb.key_down(key)
        time.sleep(0.15)
        kb.key_up(key)
        time.sleep(0.1)
    time.sleep(0.6)
    hook.stop()

    lines.append(f"events={len(hook.events)}")
    lines.append(json.dumps(hook.events[:12]))
    log.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
