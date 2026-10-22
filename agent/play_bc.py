"""Run a behaviour-cloned policy on FC Online: DXGI frame -> 256x256 -> keys via SendInput.

Matches the training pipeline exactly: same 256x256 squash, same /255 scaling, same key labels inverted
back to the game's bindings. Only SendInput scancodes are used (no DLL, no process handle, no speedhack);
keys are released whenever the game loses focus.

    python agent/play_bc.py --policy out/fc/bc/policy.pt --seconds 120 --record out/fc/bc_run1
    python agent/play_bc.py --policy out/fc/bc/policy.pt --seconds 20 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import DxgiCapture, Win32Keyboard, find_window, foreground_title  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

TOKEN_TO_KEY = {
    "SOUTH": "KeyS", "EAST": "KeyD", "WEST": "KeyA", "NORTH": "KeyW",
    "LEFT_SHOULDER": "KeyQ", "RIGHT_SHOULDER": "KeyZ",
    "LEFT_TRIGGER": "KeyC", "RIGHT_TRIGGER": "KeyE",
}
ARROWS = {"right": "ArrowRight", "left": "ArrowLeft", "up": "ArrowUp", "down": "ArrowDown"}


TOKEN_TO_KEY_IDS = [i for i, n in enumerate(BUTTON_ACTION_TOKENS) if n in TOKEN_TO_KEY]


def keys_from_output(logits: np.ndarray, axes: np.ndarray, stick_threshold: float) -> set[str]:
    keys = {TOKEN_TO_KEY[BUTTON_ACTION_TOKENS[i]] for i in TOKEN_TO_KEY_IDS if logits[i] > 0.5}
    lx, ly = float(axes[0]), float(axes[1])
    if lx > stick_threshold:
        keys.add(ARROWS["right"])
    elif lx < -stick_threshold:
        keys.add(ARROWS["left"])
    if ly > stick_threshold:
        keys.add(ARROWS["up"])
    elif ly < -stick_threshold:
        keys.add(ARROWS["down"])
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="out/fc/bc/policy.pt")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--stick-threshold", type=float, default=0.4)
    ap.add_argument("--stack", type=int, default=3, help="frames stacked as channels, must match training")
    ap.add_argument("--dry-run", action="store_true", help="compute actions but send nothing")
    ap.add_argument("--record", default=None, help="dir for episode.jsonl + video.mp4")
    ap.add_argument("--allow-unfocused", action="store_true")
    args = ap.parse_args()

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2

    model = torch.jit.load(args.policy, map_location="cpu").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"[bc] policy={args.policy} device={device} fps={args.fps} dry_run={args.dry_run}")

    cap = DxgiCapture(hwnd)
    kb = Win32Keyboard()
    held: set[str] = set()
    hist: deque = deque(maxlen=max(1, args.stack))

    out = Path(args.record) if args.record else None
    writer = None
    log = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        log = (out / "episode.jsonl").open("w", encoding="utf-8")
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (256, 256))

    t0 = time.perf_counter()
    frames = actions = 0
    lat: list[float] = []
    try:
        while (time.perf_counter() - t0) < args.seconds:
            if not args.allow_unfocused and args.title.lower() not in foreground_title().lower():
                for k in list(held):
                    kb.key_up(k)
                held.clear()
                time.sleep(0.05)
                continue
            frame = cap.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            hist.append(small.astype(np.float32) / 255.0)
            window = list(hist)
            while len(window) < args.stack:
                window.insert(0, window[0])  # repeat the first frame while the buffer fills
            stacked = np.concatenate(window, axis=2)
            x = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0).to(device)
            t1 = time.perf_counter()
            with torch.no_grad():
                logits, axes = model(x)
            lat.append((time.perf_counter() - t1) * 1000)
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
            ax = axes[0].float().cpu().numpy()
            want = keys_from_output(probs, ax, args.stick_threshold)

            for key in want - held:
                if not args.dry_run:
                    kb.key_down(key)
            for key in held - want:
                if not args.dry_run:
                    kb.key_up(key)
            held = want
            actions += len(want)
            frames += 1
            if writer is not None:
                writer.write(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
            if log is not None:
                log.write(json.dumps({"t": round(time.perf_counter() - t0, 3), "keys": sorted(want),
                                      "lx": round(float(ax[0]), 3), "ly": round(float(ax[1]), 3)}) + "\n")
                log.flush()
            if frames % 60 == 0:
                print(f"[bc] {frames} frames  {frames / (time.perf_counter() - t0):.1f} fps  keys={sorted(want)}", flush=True)
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0) % (1.0 / args.fps)))
    except KeyboardInterrupt:
        print("\n[bc] interrupted")
    finally:
        for key in list(held):
            if not args.dry_run:
                kb.key_up(key)
        try:
            kb.release_all()
        except Exception:
            pass
        cap.close()
        if writer is not None:
            writer.release()
        if log is not None:
            log.close()

    dur = time.perf_counter() - t0
    summary = {"seconds": round(dur, 1), "frames": frames, "fps": round(frames / dur, 2) if dur else 0,
               "mean_keys_per_frame": round(actions / max(frames, 1), 2),
               "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
               "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
               "dry_run": args.dry_run, "policy": args.policy}
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
