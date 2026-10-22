"""Drive FC Online with NVIDIA NitroGen (ng.pt) through the model server + a ViGEmBus pad.

Why not scripts/play.py: stock GamepadEnv pauses the game through xspeedhack DLL injection around
every step -- exactly the process interaction XIGNCODE3 polices (agent/DECISIONS.md D-010 forbids
it). This runner keeps the proven play_bc_pad surface instead: DXGI capture in, virtual pad out,
foreground/occlusion/pitch guards, PhaseSkipper for waiting screens, crash-safe per-frame evidence.

Server first (one-time, stays up):
    .venv/Scripts/python.exe scripts/serve.py out/ng.pt --port 5555

Then play:
    .venv/Scripts/python.exe agent/play_nitrogen_pad.py --seconds 900 --record out/fc/ng_run1
    .venv/Scripts/python.exe agent/play_nitrogen_pad.py --seconds 20 --dry-run

Model I/O: predict(256x256 RGB) -> 18-action chunk (~0.3 s at 60 Hz). The whole chunk is applied
to the pad before the next capture, so the pad updates at 60 Hz while observations/predictions
happen ~2-3 Hz -- the model's designed cadence (action_horizon=18, downsample=1).
Buttons >0.5 fire; triggers are analog. START/BACK/GUIDE/thumb clicks are hard-zeroed (menu risk),
same rule as play_bc_pad. NitroGen stick space is (-1,-1)=top-left so ly is negated into XInput.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import vgamepad as vg

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title  # noqa: E402
from nitrogen.inference_client import ModelClient  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

try:
    from phase_skip import PhaseSkipper  # noqa: E402
except Exception:  # pragma: no cover
    PhaseSkipper = None

try:
    from capture_guard import CaptureGuard  # noqa: E402
except Exception:  # pragma: no cover
    CaptureGuard = None

try:
    from radar import extract as radar_extract  # noqa: E402
except Exception:  # pragma: no cover
    radar_extract = None

TOKEN_TO_BUTTON = {
    "SOUTH": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
    "EAST": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
    "WEST": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
    "NORTH": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
    "LEFT_SHOULDER": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
    "RIGHT_SHOULDER": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
    "DPAD_UP": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
    "DPAD_DOWN": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
    "DPAD_LEFT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
    "DPAD_RIGHT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
}
# Never reach the pad: menu/click buttons pause the game or open overlays mid-match.
BLOCKED = {"START", "BACK", "GUIDE", "LEFT_THUMB", "RIGHT_THUMB"}
# In-match DPAD pops the tactics overlay / flips team mentality; the base model taps it
# constantly (a FIFA-hud habit). PhaseSkipper presses it through its own path when needed.
BLOCKED_ON_PITCH = BLOCKED | {"DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT"}
LT_ID = BUTTON_ACTION_TOKENS.index("LEFT_TRIGGER")
RT_ID = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")


def _sig_to_interrupt(signum, frame):
    raise KeyboardInterrupt


def apply_action(pad, j_left, j_right, btns, stick_ema, state, btn_threshold, min_hold):
    """One 60 Hz action from the chunk -> pad report. Mutates smoothing state."""
    lx_r, ly_r = float(j_left[0]), -float(j_left[1])  # NitroGen y: -1 = up; XInput: +1 = up
    rx_r, ry_r = float(j_right[0]), -float(j_right[1])
    if stick_ema > 0:
        state["lx"] = stick_ema * state["lx"] + (1 - stick_ema) * lx_r
        state["ly"] = stick_ema * state["ly"] + (1 - stick_ema) * ly_r
        state["rx"] = stick_ema * state["rx"] + (1 - stick_ema) * rx_r
        state["ry"] = stick_ema * state["ry"] + (1 - stick_ema) * ry_r
    else:
        state["lx"], state["ly"], state["rx"], state["ry"] = lx_r, ly_r, rx_r, ry_r

    hold = state["hold"]
    pressed = []
    for i, name in enumerate(BUTTON_ACTION_TOKENS):
        if name in ("LEFT_TRIGGER", "RIGHT_TRIGGER") or name in BLOCKED_ON_PITCH:
            continue
        on = float(btns[i]) > btn_threshold
        if on:
            hold[name] = min_hold - 1
        elif hold.get(name, 0) > 0:
            hold[name] -= 1
            on = True
        if on:
            pressed.append(name)
    lt = int(max(0.0, min(1.0, float(btns[LT_ID]))) * 255)
    rt = int(max(0.0, min(1.0, float(btns[RT_ID]))) * 255)

    pad.reset()
    for name in pressed:
        pad.press_button(button=TOKEN_TO_BUTTON[name])
    pad.left_trigger(value=lt)
    pad.right_trigger(value=rt)
    pad.left_joystick_float(x_value_float=max(-1.0, min(1.0, state["lx"])),
                            y_value_float=max(-1.0, min(1.0, state["ly"])))
    pad.right_joystick_float(x_value_float=max(-1.0, min(1.0, state["rx"])),
                             y_value_float=max(-1.0, min(1.0, state["ry"])))
    pad.update()
    return pressed, lt, rt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=900)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--button-threshold", type=float, default=0.5)
    ap.add_argument("--btn-min-hold", type=int, default=6,
                    help="min 60 Hz steps a fired button stays on (~100 ms at 6)")
    ap.add_argument("--stick-ema", type=float, default=0.4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--allow-unfocused", action="store_true")
    ap.add_argument("--allow-non-pitch", action="store_true")
    ap.add_argument("--hud-every", type=float, default=0.0)
    ap.add_argument("--phase-skip", dest="phase_skip", action="store_true", default=True)
    ap.add_argument("--no-phase-skip", dest="phase_skip", action="store_false")
    ap.add_argument("--no-capture-guard", dest="capture_guard", action="store_false", default=True)
    ap.add_argument("--radar-log", dest="radar_log", action="store_true", default=False)
    ap.add_argument("--episode-type", default="bot_eval",
                    choices=["bot_eval", "human_demo", "human_correction"])
    args = ap.parse_args()

    for _sig in ("SIGTERM", "SIGBREAK"):
        try:
            signal.signal(getattr(signal, _sig), _sig_to_interrupt)
        except (AttributeError, ValueError, OSError):
            pass

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2

    client = ModelClient(port=args.port)
    client.reset()
    info = client.info()
    print(f"[ng] server info: {info}", flush=True)

    pad = vg.VX360Gamepad()
    pad.reset()
    cap = DxgiCapture(hwnd)
    guard = CaptureGuard(hwnd) if (CaptureGuard is not None and args.capture_guard) else None
    print(f"[ng] capture_guard={'ON' if guard is not None else 'off'} dry_run={args.dry_run}", flush=True)

    out = Path(args.record) if args.record else None
    writer = log = probs_fp = radar_fp = None
    frames_dir = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        log = (out / "episode.jsonl").open("w", encoding="utf-8")
        probs_fp = (out / "probs.jsonl").open("w", encoding="utf-8")
        frames_dir = out / "frames"
        frames_dir.mkdir(exist_ok=True)
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (256, 256))
        if args.hud_every > 0:
            (out / "hud").mkdir(exist_ok=True)
        if args.radar_log and radar_extract is not None:
            radar_fp = (out / "radar.jsonl").open("w", encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({
            "schema_version": 2,
            "runner": "play_nitrogen_pad.py",
            "policy": "nvidia/NitroGen ng.pt via zmq server",
            "server_info": info,
            "episode_type": args.episode_type,
            "seconds": args.seconds,
            "button_threshold": args.button_threshold,
            "btn_min_hold_60hz": args.btn_min_hold,
            "stick_ema": args.stick_ema,
            "pad": "ViGEmBus VX360Gamepad",
            "note": "NitroGen stick y flipped (-1 up -> +1 up); START/BACK/GUIDE/thumb hard-zeroed",
            "capture_guard_enabled": guard is not None,
            "argv": sys.argv[1:],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=2), encoding="utf-8")

    skipper = None
    if args.phase_skip and PhaseSkipper is not None and not args.dry_run:
        skipper = PhaseSkipper(log_dir=(out / "phases") if out else None)

    t0 = time.perf_counter()
    paused_fg = False
    frames = 0          # applied pad reports (60 Hz)
    predicts = 0        # model calls
    hud_idx = 0
    hud_next = 0.0
    lat: list[float] = []
    stats = {"buttons": 0, "stick_on": 0, "pitch": 0, "skipped": 0, "cap_invalid": 0}
    state = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "hold": {}}
    stop_file = (out / ".stop") if out else None
    if stop_file is not None and stop_file.exists():
        stop_file.unlink()

    def idle_pad():
        state.update(lx=0.0, ly=0.0, rx=0.0, ry=0.0)
        state["hold"].clear()
        pad.reset()
        if not args.dry_run:
            pad.update()

    try:
        while (time.perf_counter() - t0) < args.seconds:
            if stop_file is not None and stop_file.exists():
                print("[ng] stop requested via .stop file", flush=True)
                break
            if not args.allow_unfocused and args.title.lower() not in foreground_title().lower():
                if not paused_fg:
                    print("[ng] unfocused -> input paused", flush=True)
                    paused_fg = True
                idle_pad()
                time.sleep(0.05)
                continue
            if paused_fg:
                print("[ng] focused -> resuming", flush=True)
                paused_fg = False
            frame = cap.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            if guard is not None:
                g_ok, _ = guard.poll()
                if not g_ok:
                    stats["cap_invalid"] += 1
                    idle_pad()
                    time.sleep(0.05)
                    continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            r, g, b = small[:, :, 2].astype(np.float32), small[:, :, 1].astype(np.float32), small[:, :, 0].astype(np.float32)
            green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            white = float((small.mean(axis=2) > 200).mean())
            on_pitch = green_frac >= 0.45 and dark <= 0.12 and white <= 0.05
            stats["pitch"] += 1 if on_pitch else 0
            if skipper is not None and on_pitch:
                skipper.on_pitch()
                skipper.maybe_advance(frame, pad, quiet=True)
            if not on_pitch and not args.allow_non_pitch:
                stats["skipped"] += 1
                idle_pad()
                if skipper is not None:
                    skipper.maybe_advance(frame, pad)
                time.sleep(0.05)
                continue

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()
            pred = client.predict(rgb)
            lat.append((time.perf_counter() - t1) * 1000)
            predicts += 1
            jl, jr, btns = pred["j_left"], pred["j_right"], pred["buttons"]
            n = len(btns)

            if probs_fp is not None:
                probs_fp.write(json.dumps({
                    "i": predicts, "t": round(time.perf_counter() - t0, 3), "n": n,
                    "buttons": [[round(float(v), 3) for v in row] for row in btns],
                    "j_left": [[round(float(v), 3) for v in a] for a in jl],
                }) + "\n")
                probs_fp.flush()
            if frames_dir is not None:
                cv2.imwrite(str(frames_dir / f"{predicts:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if writer is not None:
                writer.write(small)
            if radar_fp is not None:
                rr = radar_extract(frame)
                radar_fp.write(json.dumps({"i": predicts, "t": round(time.perf_counter() - t0, 3),
                                           "ok": rr["ok"], "n": rr["n"], "blobs": rr["blobs"]}) + "\n")
                radar_fp.flush()
            if out and args.hud_every > 0 and time.perf_counter() - t0 >= hud_next:
                h, w = frame.shape[:2]
                hud_img = cv2.resize(frame, (960, int(h * 960.0 / w)), interpolation=cv2.INTER_AREA) if w > 960 else frame
                cv2.imwrite(str(out / "hud" / f"hud_{hud_idx:04d}.jpg"),
                            cv2.cvtColor(hud_img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                hud_idx += 1
                hud_next += args.hud_every

            # Apply the whole 0.3 s chunk: pad keeps acting while the next frame is captured.
            for k in range(n):
                if stop_file is not None and stop_file.exists():
                    break
                pressed, lt, rt = [], 0, 0
                if not args.dry_run:
                    pressed, lt, rt = apply_action(pad, jl[k], jr[k], btns[k], args.stick_ema,
                                                   state, args.button_threshold, args.btn_min_hold)
                else:
                    lx_r, ly_r = float(jl[k][0]), -float(jl[k][1])
                    state["lx"], state["ly"] = lx_r, ly_r
                frames += 1
                stats["buttons"] += len(pressed) + (1 if lt > 127 else 0) + (1 if rt > 127 else 0)
                stats["stick_on"] += 1 if (state["lx"] or state["ly"]) else 0
                if log is not None:
                    log.write(json.dumps({
                        "i": predicts, "k": k, "t": round(time.perf_counter() - t0, 3),
                        "buttons": pressed, "lt": lt, "rt": rt,
                        "lx": round(state["lx"], 3), "ly": round(state["ly"], 3),
                        "rx": round(state["rx"], 3), "ry": round(state["ry"], 3)}) + "\n")
                    log.flush()
                # Pace at ~60 Hz; predict already cost latency so this is the budgeted step time.
                time.sleep(max(0.0, (1.0 / 60.0) - 0.002))
    except KeyboardInterrupt:
        print("[ng] interrupted", flush=True)
    finally:
        idle_pad()
        if writer is not None:
            writer.release()
        for fp in (log, probs_fp, radar_fp):
            if fp is not None:
                fp.close()
        dur = max(time.perf_counter() - t0, 1)
        summary = {
            "seconds": round(dur, 1),
            "predicts": predicts,
            "pad_reports": frames,
            "reports_per_sec": round(frames / dur, 1),
            "predict_latency_ms_med": round(float(np.median(lat)), 1) if lat else None,
            "buttons_per_report": round(stats["buttons"] / max(frames, 1), 2),
            "stick_on_frac": round(stats["stick_on"] / max(frames, 1), 3),
            "pitch_frac": round(stats["pitch"] / max(stats["pitch"] + stats["skipped"], 1), 3),
            "skipped_non_pitch": stats["skipped"],
            "cap_invalid": stats["cap_invalid"],
        }
        print("[summary]", json.dumps(summary), flush=True)
        if out:
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
