"""Drive FC Online with NitroGen: DXGI capture in, SendInput scancode out.

No process handle, no DLL injection, no speedhack. The only interaction with the game is the same
one a physical keyboard has, which is exactly what XIGNCODE3 is designed to police -- run this only
with Sếp's explicit go-ahead (recorded in agent/DECISIONS.md, D-010).

    python scripts/play_fc.py --seconds 60 --fps 12 --dry-run      # capture only, no keys
    python scripts/play_fc.py --seconds 60 --fps 12 --policy nitrogen --port 5555
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from nitrogen.fc_env import (  # noqa: E402
    DxgiCapture, PixelOracle, Win32Keyboard, find_window, focus_window, foreground_title, window_rect,
)
from nitrogen.soccer_env import KeyboardAdapter  # noqa: E402

args = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--title", default="FC ONLINE")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--fps", type=float, default=12.0, help="action chunks per second")
    p.add_argument("--policy", choices=["nitrogen", "scripted"], default="nitrogen")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--out", default="out/fc/run")
    p.add_argument("--dry-run", action="store_true", help="capture and log only, never send a key")
    p.add_argument("--focus", action="store_true", help="bring the game window to the foreground first")
    p.add_argument("--allow-unfocused", action="store_true",
                   help="keep going when another window has focus (keys would go to that window)")
    p.add_argument("--record", action="store_true")
    p.add_argument("--stick-threshold", type=float, default=0.15,
                   help="normalised deflection that counts as a held arrow (NitroGen on FC outputs ~0.05-0.35)")
    p.add_argument("--stick-gain", type=float, default=1.0,
                   help="multiply stick deflection before thresholding; >1 makes small nudges into movement")
    p.add_argument("--obs-mode", choices=["squash", "letterbox"], default="squash",
                   help="how the 16:9 game view becomes a 256x256 model input")
    p.add_argument("--crop", default=None,
                   help="normalised crop x0,y0,x1,y1 applied before resizing (zoom the pitch)")
    return p.parse_args()


def to_obs(frame: "np.ndarray", mode: str, crop: str | None) -> "np.ndarray":
    """Game view -> 256x256 model input. Letterbox keeps the aspect ratio instead of squashing it."""
    import cv2

    h, w = frame.shape[:2]
    if crop:
        x0, y0, x1, y1 = (float(v) for v in crop.split(","))
        frame = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        h, w = frame.shape[:2]
    if mode == "squash":
        return cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
    scale = 256.0 / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    top, left = (256 - nh) // 2, (256 - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    return canvas


def load_policy():
    from nitrogen.actions import actions_from_prediction, scripted_actions
    if args.policy == "scripted":
        return None, scripted_actions, "scripted"
    from nitrogen.inference_client import ModelClient
    client = ModelClient(port=args.port)
    info = client.info()
    print(f"[policy] nitroGen ctx={info.get('context_length')} cfg={info.get('cfg_scale')} "
          f"ds={info.get('action_downsample_ratio')}")
    return client, actions_from_prediction, "nitrogen"


def main() -> int:
    global args
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] no visible window with title containing {args.title!r}. "
              f"Open FC Online first (launcher: E:/Garena/Games/32837/launcher/fco-vn.exe).")
        return 2
    l, t, r, b = window_rect(hwnd)
    print(f"[window] hwnd={hwnd} rect=({l},{t},{r},{b}) {r - l}x{b - t} focus={foreground_title()!r}")

    if args.focus:
        print("[focus] bringing game to front:", focus_window(hwnd))
    elif not args.allow_unfocused and args.title.lower() not in foreground_title().lower():
        print("[abort] game is not the foreground window; keys would land elsewhere. "
              "Re-run with --focus (steals focus) or --allow-unfocused (you accept that).")
        return 3

    cap = DxgiCapture(hwnd, size=256)
    print(f"[capture] dxgi client rect={cap.rect}")

    client, act_fn, policy_name = load_policy()
    kb = Win32Keyboard()
    adapter = KeyboardAdapter(kb, threshold=args.stick_threshold)  # Win32Keyboard duck-types CDPPage
    oracle = PixelOracle()

    log_path = out / "episode.jsonl"
    log = log_path.open("w", encoding="utf-8")
    writer = None
    if args.record:
        import cv2
        writer = cv2.VideoWriter(str(out / "episode.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 12.0, (640, 360))
    summary = {"policy": policy_name, "seconds": args.seconds, "fps": args.fps, "dry_run": args.dry_run,
               "actions_applied": 0, "frames": 0, "capture_ms": [], "predict_ms": [], "hud_change": [],
               "keys_sent": 0, "window_rect": [l, t, r, b], "title": args.title}

    t0 = time.perf_counter()
    last_write = [t0]
    step = 0
    chunk = 1
    try:
        while (elapsed := time.perf_counter() - t0) < args.seconds:
            c0 = time.perf_counter()
            raw = cap.grab()
            cap_ms = (time.perf_counter() - c0) * 1000
            frame = None if raw is None else to_obs(raw, args.obs_mode, args.crop)
            if frame is None:
                time.sleep(0.05)
                continue
            summary["frames"] += 1
            summary["capture_ms"].append(cap_ms)
            if writer is not None:
                import cv2
                small = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_RGB2BGR)
                # Write enough copies to cover the real elapsed time, so the video always has true
                # duration whether the policy is chunked (1 obs/s) or per-action (20 obs/s).
                now = time.perf_counter()
                for _ in range(max(1, int(round((now - last_write[0]) * 12.0)))):
                    writer.write(small)
                last_write[0] = now
            hud = oracle.sample(frame)
            if hud.get("hud_change") is not None:
                summary["hud_change"].append(hud["hud_change"])

            p0 = time.perf_counter()
            if client is None:
                acts = act_fn(elapsed)
            else:
                acts = act_fn(client.predict(frame))
            pred_ms = (time.perf_counter() - p0) * 1000
            summary["predict_ms"].append(pred_ms)
            chunk = max(1, len(acts))
            if args.stick_gain != 1.0:
                for act in acts:
                    for axis in ("AXIS_LEFTX", "AXIS_LEFTY", "AXIS_RIGHTX", "AXIS_RIGHTY"):
                        v = act.get(axis)
                        if isinstance(v, np.ndarray):
                            act[axis] = np.clip(v * args.stick_gain, -32767, 32767).astype(np.long)

            if not args.dry_run:
                for act in acts:
                    adapter.apply(act)
                    summary["actions_applied"] += 1
                    time.sleep(1.0 / max(1.0, args.fps))
            else:
                time.sleep(chunk / max(1.0, args.fps))

            step += 1
            log.write(json.dumps({
                "t": round(time.perf_counter() - t0, 3), "step": step,
                "keys": sorted(adapter._held), "chunk": chunk,
                "predict_ms": round(pred_ms, 1), "capture_ms": round(cap_ms, 1),
                "hud_change": hud.get("hud_change"), "frame_mean": round(hud.get("frame_mean", 0.0), 2),
            }, ensure_ascii=False) + "\n")
            log.flush()
    finally:
        adapter.release_all()
        kb.release_all()
        cap.close()
        if writer is not None:
            writer.release()
        log.close()

    dur = time.perf_counter() - t0
    summary["seconds_actual"] = round(dur, 1)
    summary["action_hz"] = round(summary["actions_applied"] / dur, 2) if dur else 0
    summary["obs_hz"] = round(summary["frames"] / dur, 2) if dur else 0
    summary["keys_sent"] = kb.events
    for key in ("capture_ms", "predict_ms", "hud_change"):
        vals = sorted(v for v in summary[key] if v is not None)
        summary[key] = ({"p50": round(vals[len(vals) // 2], 1), "p95": round(vals[int(len(vals) * 0.95)], 1),
                         "n": len(vals)} if vals else {"n": 0})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("actions_applied", "action_hz", "obs_hz", "keys_sent",
                                              "capture_ms", "predict_ms", "hud_change")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
