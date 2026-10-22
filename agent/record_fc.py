"""Record a human play session on FC Online: DXGI frames + global key state.

Read-only with respect to the game: nothing is sent to it, no DLL is loaded into it. Keys come from a
low-level keyboard hook (WH_KEYBOARD_LL) -- the only mechanism that works here, because FC Online runs
elevated and UIPI silently drops Raw Input and cross-process GetAsyncKeyState for that window. Injected
keys are reported by the hook too, so they are dropped: only real presses become labels.

MUST run elevated (the game is elevated): use agent/record_fc_admin.ps1.

Output per session (out/fc/dataset/<stamp>/):
    frames/000001.jpg ...       256x256 squashed view, exactly the model input
    keys.jsonl                  {"t": sec, "key": "ArrowUp", "down": true, "injected": false}
    dataset.jsonl               {"t": sec, "file": "frames/000001.jpg", "keys": [...]}
    meta.json                   args + counts + gaps (periods when the game lost focus)

    python agent/record_fc.py --seconds 1800 --fps 12
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title, user32  # noqa: E402
from llhook import LLKeyboard  # noqa: E402

# The keys the game actually uses (buttonDataKeyBoardMouse.ini, custom keyboard section).
KEYS = {
    "ArrowUp": 0x26, "ArrowDown": 0x28, "ArrowLeft": 0x25, "ArrowRight": 0x27,
    "KeyW": 0x57, "KeyA": 0x41, "KeyS": 0x53, "KeyD": 0x44,
    "KeyQ": 0x51, "KeyE": 0x45, "KeyC": 0x43, "KeyZ": 0x5A,
    "Space": 0x20, "Enter": 0x0D, "Escape": 0x1B, "ShiftLeft": 0x10,
}


class KeyRecorder:
    """Wraps the elevated keyboard hook: keeps the held-key set and logs every real transition."""

    def __init__(self, path: Path, t0: float, hold: dict, title: str, keep_injected: bool = False):
        self.path = path
        self.t0 = t0
        self.hold = hold
        self.title = title
        self.keep_injected = keep_injected
        self.log = path.open("w", encoding="utf-8")
        self.hook = LLKeyboard()
        self.stats = {"key_events": 0, "injected_dropped": 0, "focus_lost": 0}
        self.buffer: list[dict] = []  # the hook callback must stay fast: no I/O there
        self.focused = True

    def _on_key(self, name: str, down: bool, injected: bool) -> None:
        if injected and not self.keep_injected:
            self.stats["injected_dropped"] += 1
            return
        self.focused = self.title.lower() in foreground_title().lower()
        if not self.focused:
            self.stats["focus_lost"] += 1
            return
        if down:
            self.hold[name] = True
        else:
            self.hold.pop(name, None)
        self.stats["key_events"] += 1
        self.buffer.append({"t": round(time.perf_counter() - self.t0, 3), "key": name,
                            "down": down, "injected": injected})

    def flush(self) -> None:
        if not self.buffer:
            return
        for ev in self.buffer:
            self.log.write(json.dumps(ev) + "\n")
        self.buffer.clear()
        self.log.flush()

    def start(self) -> None:
        self.hook.on_key = self._on_key
        self.hook.start()

    def stop(self) -> None:
        self.hook.stop()
        self.flush()
        try:
            self.log.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--keep-injected", action="store_true", help="also log keys injected by this process")
    args = ap.parse_args()

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2

    out = Path(args.out) if args.out else REPO / "out" / "fc" / "dataset" / time.strftime("%Y%m%d_%H%M%S")
    (out / "frames").mkdir(parents=True, exist_ok=True)

    cap = DxgiCapture(hwnd)
    t0 = time.perf_counter()
    stop = threading.Event()
    hold: dict = {}
    recorder = KeyRecorder(out / "keys.jsonl", t0, hold, args.title, args.keep_injected)
    recorder.start()
    if recorder.hook.error:
        print(f"[abort] {recorder.hook.error}")
        return 3

    data = (out / "dataset.jsonl").open("w", encoding="utf-8")
    n = 0
    gaps = 0
    per_frame = 1.0 / max(args.fps, 1.0)
    print(f"[rec] {out}  fps={args.fps}  keys={len(KEYS)}  Ctrl+C to stop")
    try:
        while (time.perf_counter() - t0) < args.seconds:
            if args.title.lower() not in foreground_title().lower():
                gaps += 1
                time.sleep(0.05)
                continue
            frame = cap.grab()
            if frame is None:
                time.sleep(0.02)
                continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            rel = f"frames/{n + 1:06d}.jpg"
            cv2.imwrite(str(out / rel), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            data.write(json.dumps({"t": round(time.perf_counter() - t0, 3), "file": rel,
                                   "keys": sorted(hold)}, ensure_ascii=False) + "\n")
            data.flush()
            recorder.flush()
            n += 1
            if n % 120 == 0:
                print(f"[rec] {n} frames  t={time.perf_counter() - t0:.0f}s  keys={sorted(hold)}")
            time.sleep(max(0.0, per_frame - (time.perf_counter() - t0) % per_frame))
    except KeyboardInterrupt:
        print("\n[rec] interrupted by user")
    finally:
        stop.set()
        recorder.stop()
        data.close()
        cap.close()

    dur = time.perf_counter() - t0
    meta = {"seconds": round(dur, 1), "frames": n, "fps_effective": round(n / dur, 2) if dur else 0,
            "unfocused_ticks": gaps, "quality": args.quality, "title": args.title,
            "keys": list(KEYS), **recorder.stats}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
