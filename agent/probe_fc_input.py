"""Actuation gate for FC Online: prove an OS-level scancode actually reaches the game.

Sends exactly one arrow key (holding it ~120 ms), then compares frames. A menu selection or a player
starting to run both produce a large, localised pixel diff; a dropped key produces noise only.

    python agent/probe_fc_input.py --key ArrowDown
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import DxgiCapture, Win32Keyboard, find_window, focus_window, foreground_title  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--key", default="ArrowDown")
    ap.add_argument("--hold-ms", type=float, default=120)
    ap.add_argument("--settle-ms", type=float, default=350)
    ap.add_argument("--out", default="out/fc/input_probe")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2
    if args.title.lower() not in foreground_title().lower():
        print(f"[focus] foreground is {foreground_title()!r}; focusing game:", focus_window(hwnd))
    print(f"[window] hwnd={hwnd} focus={foreground_title()!r}")

    cap = DxgiCapture(hwnd, size=0) if False else DxgiCapture(hwnd, size=256)
    kb = Win32Keyboard()

    a = cap.grab()
    if a is None:
        print("[abort] no frame captured")
        return 3
    time.sleep(0.2)

    ok_down = kb.key_down(args.key)
    time.sleep(args.hold_ms / 1000)
    ok_up = kb.key_up(args.key)
    time.sleep(args.settle_ms / 1000)

    b = cap.grab()
    kb.release_all()
    if b is None:
        print("[abort] no frame after key")
        return 3

    if a.shape != b.shape:
        print("[abort] frame shape changed", a.shape, b.shape)
        return 3

    diff = cv2.absdiff(a, b)
    gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
    changed = float((gray > 12).mean()) * 100.0
    print(f"[input] key={args.key} down={ok_down} up={ok_up} events={kb.events}")
    print(f"[diff] mean_abs={diff.mean():.2f} changed_px={changed:.2f}% max={int(diff.max())}")
    verdict = "PASS" if changed > 0.05 else "FAIL"
    print(f"[gate] actuation {verdict} (threshold 0.05% pixels changed)")

    cv2.imwrite(str(out / "before.png"), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "after.png"), cv2.cvtColor(b, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "diff.png"), gray)
    print(f"[files] {out/'before.png'} {out/'after.png'} {out/'diff.png'}")
    cap.close()
    return 0 if verdict == "PASS" else 4


if __name__ == "__main__":
    raise SystemExit(main())
