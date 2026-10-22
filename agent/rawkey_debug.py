"""Diagnostic: prove Raw Input (keyboard + mouse) is being delivered to this process.

Prints a READY line immediately (with wall clock) so the operator knows the listener is live, then
logs every WM_INPUT with its type. Keys pressed before READY are not counted -- that ordering is the
whole point, because a queued background start invalidated one earlier test.

    python agent/rawkey_debug.py --seconds 60
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rawkey import RawKeyboard, user32, WM_INPUT  # noqa: E402


def main() -> int:
    seconds = 60.0
    for i, a in enumerate(sys.argv):
        if a == "--seconds" and i + 1 < len(sys.argv):
            seconds = float(sys.argv[i + 1])

    kb = RawKeyboard()
    counts = {"key": 0, "other": 0}

    def on_key(name, down):
        counts["key"] += 1
        print(f"{time.strftime('%H:%M:%S')} KEY {name:12s} {'DOWN' if down else 'up'}", flush=True)

    kb.on_key = on_key
    kb.start()
    print(f"READY {time.strftime('%H:%M:%S')} error={kb.error} hwnd={kb._hwnd}", flush=True)
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.5)
    kb.stop()

    out = Path("out/fc/rawkey_debug.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"counts": counts, "events": kb.events, "seconds": seconds}), encoding="utf-8")
    print(f"DONE keys={counts['key']} events={len(kb.events)} msgs={kb.msg_counts} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
