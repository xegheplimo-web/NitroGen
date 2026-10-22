"""NitroGen drives FC Online; a human on a REAL controller can seize control at any instant.

DAgger-style correction collection (HG-DAgger/IWR): the model plays, the human intervenes only
where it errs -- every intervened step is a high-value label taken at exactly the states where
the policy fails, which is the data fine-tuning needs most.

Loop: model chunk (18 actions @60Hz) applied step-by-step like play_nitrogen_pad. Each 60Hz step
polls the real XInput pad (~0.1 ms): while human input is present (any button or |stick|>deadzone),
the HUMAN action is what reaches the virtual pad and gets logged src="human"; otherwise the model's
sub-action goes out, logged src="model". Hysteresis: once grabbed, control stays human until
--release-idle seconds of silence, so a correction is one continuous stretch, not flicker.

Both streams land in dataset.jsonl (labels = the APPLIED action, plus "src"); src="model" rows are
self-consistent filler -- the gold is the human stretches. episode.jsonl logs every 60Hz step with
the model's SUGGESTED action during human frames too (divergence evidence).

Controller-binding note: the real pad may ALSO reach the game directly. That is safe by design --
during override the virtual pad carries the same human action (idempotent duplication), and while
idle the real pad is neutral so the model drives alone. Only failure mode is the game binding
exclusively to the physical pad: then the model visibly does nothing -- pick the virtual Xbox 360
controller in FC Online's device setting if that happens.

    # server first: .venv/Scripts/python.exe scripts/serve.py out/ng.pt --port 5555
    .venv/Scripts/python.exe agent/record_takeover.py --seconds 600 --out out/fc/dataset/takeover1
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import ctypes

import cv2
import numpy as np
import vgamepad as vg

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title  # noqa: E402
from nitrogen.inference_client import ModelClient  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402
from record_pad import XINPUT_STATE, load_xinput, pick_pad  # noqa: E402

try:
    from capture_guard import CaptureGuard  # noqa: E402
except Exception:  # pragma: no cover
    CaptureGuard = None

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
BLOCKED = {"START", "BACK", "GUIDE", "LEFT_THUMB", "RIGHT_THUMB"}
LT_ID = BUTTON_ACTION_TOKENS.index("LEFT_TRIGGER")
RT_ID = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")

# XInput masks -> tokens (record_pad's map + dpad, needed to let the human steer with the cross)
MASK_TO_TOKEN = {
    0x0001: "DPAD_UP", 0x0002: "DPAD_DOWN", 0x0004: "DPAD_LEFT", 0x0008: "DPAD_RIGHT",
    0x0100: "LEFT_SHOULDER", 0x0200: "RIGHT_SHOULDER",
    0x1000: "SOUTH", 0x2000: "EAST", 0x4000: "WEST", 0x8000: "NORTH",
}

# Keyboard -> tokens, same mapping build_bc_dataset used for the keyboard-recorded sessions
# (the human's muscle memory carries over). Key names come from llhook's scan-code table.
KB_TO_TOKEN = {
    "KeyS": "SOUTH",          # S -> pass
    "KeyD": "EAST",           # D -> shoot
    "KeyA": "WEST",           # A -> lob/cross
    "KeyW": "NORTH",          # W -> through ball
    "KeyQ": "LEFT_SHOULDER",  # Q -> switch player
    "KeyZ": "RIGHT_SHOULDER", # Z -> RB
    "KeyC": "LEFT_TRIGGER",   # C -> LT
    "KeyE": "RIGHT_TRIGGER",  # E -> RT sprint
}


class KBState:
    """Held-key set fed by the elevated WH_KEYBOARD_LL hook.

    Plain GetAsyncKeyState sees ZERO keys while the elevated game owns the foreground (UIPI),
    which is exactly how out/fc/dataset/kb1 came out with 3,949 all-empty action rows. The
    low-level hook only works at the same integrity level, so keyboard mode REQUIRES admin
    (launch via agent/record_takeover_admin.ps1)."""

    def __init__(self) -> None:
        from llhook import LLKeyboard
        self.held: set[str] = set()
        self.hook = LLKeyboard()
        self.hook.on_key = self._on_key
        self.hook.start()
        self.error = self.hook.error

    def _on_key(self, name: str, down: bool, injected: bool) -> None:
        if injected:  # synthetic presses (ours or anyone's) are not labels
            return
        if down:
            self.held.add(name)
        else:
            self.held.discard(name)

    def read(self) -> dict:
        toks = [t for n, t in KB_TO_TOKEN.items() if n in self.held]
        lx = float("ArrowRight" in self.held) - float("ArrowLeft" in self.held)
        ly = float("ArrowUp" in self.held) - float("ArrowDown" in self.held)
        lt = 255 if "LEFT_TRIGGER" in toks else 0
        rt = 255 if "RIGHT_TRIGGER" in toks else 0
        return {"tokens": toks, "lx": lx, "ly": ly, "rx": 0.0, "ry": 0.0,
                "lt": lt, "rt": rt, "active": bool(toks) or lx != 0 or ly != 0}


def _sig_to_interrupt(signum, frame):
    raise KeyboardInterrupt


def read_human(lib, index, deadzone):
    try:
        st = XINPUT_STATE()
        if lib.XInputGetState(index, ctypes.byref(st)) != 0:
            return None
        g = st.Gamepad
    except Exception:
        return None
    toks = [t for m, t in MASK_TO_TOKEN.items() if g.wButtons & m]
    lt, rt = int(g.bLeftTrigger), int(g.bRightTrigger)
    if lt > 30:
        toks.append("LEFT_TRIGGER")
    if rt > 30:
        toks.append("RIGHT_TRIGGER")
    lx = max(-1.0, min(1.0, g.sThumbLX / 32767.0))
    ly = max(-1.0, min(1.0, g.sThumbLY / 32767.0))
    rx = max(-1.0, min(1.0, g.sThumbRX / 32767.0))
    ry = max(-1.0, min(1.0, g.sThumbRY / 32767.0))
    active = bool(toks) or abs(lx) > deadzone or abs(ly) > deadzone or abs(rx) > deadzone or abs(ry) > deadzone
    return {"tokens": toks, "lx": lx, "ly": ly, "rx": rx, "ry": ry, "lt": lt, "rt": rt,
            "active": active}


def write_pad(pad, tokens, lx, ly, rx, ry, lt, rt):
    pad.reset()
    for name in tokens:
        if name in TOKEN_TO_BUTTON:
            pad.press_button(button=TOKEN_TO_BUTTON[name])
    pad.left_trigger(value=int(max(0, min(255, lt))))
    pad.right_trigger(value=int(max(0, min(255, rt))))
    pad.left_joystick_float(x_value_float=max(-1.0, min(1.0, lx)),
                            y_value_float=max(-1.0, min(1.0, ly)))
    pad.right_joystick_float(x_value_float=max(-1.0, min(1.0, rx)),
                             y_value_float=max(-1.0, min(1.0, ry)))
    pad.update()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--pad", type=int, default=None, help="XInput index; default auto")
    ap.add_argument("--human", choices=["pad", "keyboard"], default="pad",
                    help="who grabs control: real XInput pad, or real keyboard mapped to pad "
                         "(keyboard mode needs no controller — keys feed the virtual pad only)")
    ap.add_argument("--no-model", action="store_true",
                    help="never call the policy: pure human session through the virtual pad "
                         "(keyboard demo without a controller)")
    ap.add_argument("--deadzone", type=float, default=0.20)
    ap.add_argument("--release-idle", type=float, default=1.0,
                    help="seconds of no human input before control returns to the model")
    ap.add_argument("--label-every", type=int, default=4,
                    help="write dataset.jsonl+JPEG every Nth 60Hz step (~15 Hz labels)")
    ap.add_argument("--model-buttons-threshold", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="never write to the virtual pad")
    ap.add_argument("--allow-unfocused", action="store_true")
    ap.add_argument("--allow-non-pitch", action="store_true")
    ap.add_argument("--no-capture-guard", dest="capture_guard", action="store_false", default=True)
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

    lib = dll_name = None
    pad_idx = -1
    kb = None
    if args.human == "pad":
        lib, dll_name = load_xinput()
        pad_idx = pick_pad(lib, args.pad)
    elif args.human == "keyboard":
        if not ctypes.windll.shell32.IsUserAnAdmin():
            print("[abort] --human keyboard needs elevation (game runs elevated; UIPI hides keys "
                  "from a normal process). Launch via agent\\record_takeover_admin.ps1")
            return 2
        kb = KBState()
        if kb.error:
            print(f"[abort] keyboard hook failed: {kb.error}")
            return 2
    client = None
    if not args.no_model:
        client = ModelClient(port=args.port)
        client.reset()

    pad = vg.VX360Gamepad()
    pad.reset()
    cap = DxgiCapture(hwnd)
    guard = CaptureGuard(hwnd) if (CaptureGuard is not None and args.capture_guard) else None
    print(f"[takeover] human={args.human} pad={pad_idx} model={'off' if args.no_model else 'ng.pt'} "
          f"guard={'ON' if guard else 'off'} dry={args.dry_run} "
          f"release_idle={args.release_idle}s", flush=True)

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ds = (out / "dataset.jsonl").open("w", encoding="utf-8")
    ep = (out / "episode.jsonl").open("w", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "schema_version": 2, "episode_type": "human_correction", "source": "record_takeover",
        "policy": "nvidia/NitroGen ng.pt via zmq", "deadzone": args.deadzone,
        "release_idle": args.release_idle, "label_hz": 60.0 / args.label_every,
        "pad_index": pad_idx, "argv": sys.argv[1:],
        "note": "src=human rows are the correction labels; src=model rows are context filler",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    step = 0          # 60Hz steps on pitch
    n_row = 0
    human_until = 0.0
    human_steps = 0
    model_steps = 0
    grabs = 0
    in_human = False
    chunk = {"jl": [], "jr": [], "btns": []}
    predicts = 0
    paused_fg = False
    stats = {"skipped": 0, "cap_invalid": 0}
    stop_file = out / ".stop"
    if stop_file.exists():
        stop_file.unlink()
    lat: list[float] = []
    try:
        while (time.perf_counter() - t0) < args.seconds:
            if stop_file.exists():
                print("[takeover] stop requested", flush=True)
                break
            if not args.allow_unfocused and args.title.lower() not in foreground_title().lower():
                if not paused_fg:
                    print("[takeover] unfocused -> paused", flush=True)
                    paused_fg = True
                pad.reset()
                if not args.dry_run:
                    pad.update()
                time.sleep(0.05)
                continue
            if paused_fg:
                print("[takeover] focused -> resuming", flush=True)
                paused_fg = False
            frame = cap.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            if guard is not None:
                g_ok, _ = guard.poll()
                if not g_ok:
                    stats["cap_invalid"] += 1
                    pad.reset()
                    if not args.dry_run:
                        pad.update()
                    time.sleep(0.05)
                    continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            r, g, b = small[:, :, 2].astype(np.float32), small[:, :, 1].astype(np.float32), small[:, :, 0].astype(np.float32)
            green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            white = float((small.mean(axis=2) > 200).mean())
            on_pitch = green_frac >= 0.45 and dark <= 0.12 and white <= 0.05
            if not on_pitch and not args.allow_non_pitch:
                stats["skipped"] += 1
                pad.reset()
                if not args.dry_run:
                    pad.update()
                time.sleep(0.05)
                continue

            # fresh chunk when the last one ran out (skipped entirely in --no-model mode)
            if not args.no_model and (predicts == 0 or step % len(chunk["btns"]) == 0):
                t1 = time.perf_counter()
                pred = client.predict(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                lat.append((time.perf_counter() - t1) * 1000)
                predicts += 1
                chunk = {"jl": pred["j_left"], "jr": pred["j_right"], "btns": pred["buttons"]}
            chunk_frame = small
            k = step % len(chunk["btns"]) if chunk["btns"] else 0

            # inner 60Hz pacing across the whole chunk happens via the outer loop's sleep below;
            # model sub-action for THIS step (all-neutral when --no-model):
            m_btns = chunk["btns"][k] if chunk["btns"] else [0.0] * len(BUTTON_ACTION_TOKENS)
            m_tokens = [n for i, n in enumerate(BUTTON_ACTION_TOKENS)
                        if n not in BLOCKED and "TRIGGER" not in n and float(m_btns[i]) > args.model_buttons_threshold]
            m_lt = int(max(0.0, min(1.0, float(m_btns[LT_ID]))) * 255)
            m_rt = int(max(0.0, min(1.0, float(m_btns[RT_ID]))) * 255)
            if chunk["jl"]:
                # NitroGen stick space y: -1 = up; pad space: +1 = up -> flip y only
                m_lx, m_ly = float(chunk["jl"][k][0]), -float(chunk["jl"][k][1])
                m_rx, m_ry = float(chunk["jr"][k][0]), -float(chunk["jr"][k][1])
            else:
                m_lx = m_ly = m_rx = m_ry = 0.0

            if args.human == "keyboard":
                human = kb.read()
            else:
                human = read_human(lib, pad_idx, args.deadzone)
            now = time.perf_counter() - t0
            if args.no_model:
                in_human = True  # human is the only driver
            elif human and human["active"]:
                if not in_human:
                    grabs += 1
                    print(f"[takeover] HUMAN grab #{grabs} at {now:.1f}s", flush=True)
                in_human = True
                human_until = now + args.release_idle
            elif now > human_until:
                in_human = False

            if in_human and human is not None:
                src = "human"
                tokens = human["tokens"]
                # XInput +1=up matches the pad convention; only the model's NitroGen y flips.
                lx, ly, rx, ry = human["lx"], human["ly"], human["rx"], human["ry"]
                lt, rt = human["lt"], human["rt"]
                human_steps += 1
            else:
                src = "model"
                tokens = m_tokens
                lx, ly, rx, ry, lt, rt = m_lx, m_ly, m_rx, m_ry, m_lt, m_rt
                model_steps += 1

            if not args.dry_run:
                write_pad(pad, tokens, lx, ly, rx, ry, lt, rt)
            step += 1

            ep.write(json.dumps({
                "step": step, "k": k, "t": round(now, 3), "src": src,
                "applied": {"tokens": tokens, "lx": round(lx, 3), "ly": round(ly, 3),
                            "lt": lt, "rt": rt},
                "suggested": {"tokens": m_tokens, "lx": round(m_lx, 3), "ly": round(m_ly, 3)},
            }) + "\n")
            ep.flush()

            if step % args.label_every == 0:
                fname = f"frames/{n_row:06d}.jpg"
                cv2.imwrite(str(out / fname), chunk_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                ds.write(json.dumps({
                    "i": n_row, "t": round(now, 3), "file": fname, "src": src,
                    "buttons": tokens, "lx": round(lx, 3), "ly": round(ly, 3),
                    "lt": lt, "rt": rt}) + "\n")
                ds.flush()
                n_row += 1
            # ~60 Hz pacing, minus the work already spent this step
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        print("[takeover] interrupted", flush=True)
    finally:
        pad.reset()
        pad.update()
        if kb is not None:
            kb.hook.stop()
        ds.close()
        ep.close()
        dur = max(time.perf_counter() - t0, 1)
        summary = {"seconds": round(dur, 1), "steps": step, "dataset_rows": n_row,
                   "human_steps": human_steps, "model_steps": model_steps,
                   "human_frac": round(human_steps / max(step, 1), 3),
                   "grabs": grabs, "predicts": predicts,
                   "predict_latency_ms_med": round(float(np.median(lat)), 1) if lat else None,
                   "skipped_non_pitch": stats["skipped"], "cap_invalid": stats["cap_invalid"]}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[summary]", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
