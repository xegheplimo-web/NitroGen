"""Record a human FC Online session using a REAL gamepad (XInput), no elevation needed.

Why this exists: FC Online ignores synthetic keyboard input (see DECISIONS.md D-013) and the working
actuation path is a virtual Xbox pad (D-014). Labelling human play straight from the pad therefore produces
labels in exactly the bot's output space -- no keyboard->pad translation, and XInput reads the physical
controller from any integrity level (unlike the keyboard, which needed an elevated low-level hook).

Logging (schema v2):
  <record>/dataset.jsonl  per frame: index i, t, t_ns, file, buttons, lx/ly, lt/rt (analog), raw pad word,
                          green_dom + green_frac + dark + white (pitch gate v3 evidence)
  <record>/frames/NNNNNN.jpg  the exact 256x256 the model would see
  <record>/meta.json      session id, argv, gate spec, pad info, fps/idle/pitch stats, capture-guard stats

    python agent/record_pad.py --seconds 1800 --out out/fc/dataset/pad1
    python agent/build_bc_dataset.py out/fc/dataset/pad1 --out out/fc/bc/pad1.npz
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title  # noqa: E402

try:  # realtime occlusion guard: never record frames from a covered game (D-23)
    from capture_guard import CaptureGuard  # noqa: E402
except Exception:  # pragma: no cover
    CaptureGuard = None

# XInput button masks -> NitroGen action tokens (the same tokens the BC model predicts)
BUTTON_MASK_TO_TOKEN = {
    0x1000: "SOUTH",          # A -> pass
    0x2000: "EAST",           # B -> shoot
    0x4000: "WEST",           # X -> lob/cross
    0x8000: "NORTH",          # Y -> through ball
    0x0100: "LEFT_SHOULDER",  # LB -> switch player
    0x0200: "RIGHT_SHOULDER", # RB
}
TRIGGER_THRESHOLD = 30  # out of 255, filters stick drift on worn triggers


class XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [("wButtons", ctypes.c_ushort), ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


class XINPUT_STATE(ctypes.Structure):
    _fields_ = [("dwPacketNumber", wintypes.DWORD), ("Gamepad", XINPUT_GAMEPAD)]


def load_xinput():
    for name in ("XInput1_4.dll", "XInput1_3.dll", "XInput9_1_0.dll"):
        try:
            lib = ctypes.WinDLL(name)
            lib.XInputGetState.argtypes = [wintypes.DWORD, ctypes.POINTER(XINPUT_STATE)]
            lib.XInputGetState.restype = wintypes.DWORD
            return lib, name
        except OSError:
            continue
    raise SystemExit("XInput DLL not found")


def pick_pad(lib, prefer: int | None) -> int:
    order = [prefer] if prefer is not None else [0, 1, 2, 3]
    for i in order:
        st = XINPUT_STATE()
        if lib.XInputGetState(i, ctypes.byref(st)) == 0:
            return i
    raise SystemExit("no XInput controller connected")


def read_pad(lib, index: int):
    st = XINPUT_STATE()
    if lib.XInputGetState(index, ctypes.byref(st)) != 0:
        return None
    g = st.Gamepad
    tokens = [tok for mask, tok in BUTTON_MASK_TO_TOKEN.items() if g.wButtons & mask]
    if g.bLeftTrigger > TRIGGER_THRESHOLD:
        tokens.append("LEFT_TRIGGER")
    if g.bRightTrigger > TRIGGER_THRESHOLD:
        tokens.append("RIGHT_TRIGGER")
    lx = max(-1.0, min(1.0, g.sThumbLX / 32767.0))
    ly = max(-1.0, min(1.0, g.sThumbLY / 32767.0))
    return tokens, lx, ly, int(g.bLeftTrigger), int(g.bRightTrigger), int(g.wButtons)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--pad", type=int, default=None, help="XInput index (0-3); default auto")
    ap.add_argument("--require-pitch", action="store_true",
                    help="only log frames that look like the pitch (menus would poison the labels)")
    ap.add_argument("--episode-type", default="human_demo", choices=["human_demo", "human_correction"],
                    help="provenance for the continuous-learning loop; corrections are weighted highest")
    ap.add_argument("--no-capture-guard", dest="capture_guard", action="store_false", default=True,
                    help="disable the realtime occlusion guard (frames from a covered game would leak in)")
    args = ap.parse_args()

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2

    lib, dll_name = load_xinput()
    index = pick_pad(lib, args.pad)
    print(f"[rec] {dll_name} pad index={index} fps={args.fps} out={args.out}", flush=True)

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = DxgiCapture(hwnd)
    guard = CaptureGuard(hwnd) if (CaptureGuard is not None and args.capture_guard) else None
    print(f"[rec] capture_guard={'ON' if guard is not None else 'off'}", flush=True)

    n = 0
    pitch = 0
    idle = 0
    cap_invalid = 0
    t0 = time.perf_counter()
    stop_file = out / ".stop"
    if stop_file.exists():  # stale request left over from a reused dataset dir
        stop_file.unlink()
    ds = (out / "dataset.jsonl").open("w", encoding="utf-8")
    try:
        while (time.perf_counter() - t0) < args.seconds:
            if stop_file.exists():
                print("[rec] stop requested via .stop file", flush=True)
                break
            if args.title.lower() not in foreground_title().lower():
                time.sleep(0.05)
                continue
            frame = cap.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            if guard is not None:
                # Contaminated capture (a window covers the game): skip the frame entirely -- no JPEG,
                # no label row. Recorded sessions must stay clean for BC training (D-23).
                g_usable, _g_info = guard.poll()
                if not g_usable:
                    cap_invalid += 1
                    time.sleep(0.05)
                    continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            green_dom = float(small[:, :, 1].mean() - (small[:, :, 0].mean() + small[:, :, 2].mean()) / 2)
            r, g, b = small[:, :, 2].astype(np.float32), small[:, :, 1].astype(np.float32), small[:, :, 0].astype(np.float32)
            green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            white = float((small.mean(axis=2) > 200).mean())
            on_pitch = green_frac >= 0.45 and dark <= 0.12 and white <= 0.05  # gate v3, same discriminator as the runner (D-022)
            pitch += 1 if on_pitch else 0
            if args.require_pitch and not on_pitch:
                time.sleep(0.05)
                continue
            pad = read_pad(lib, index)
            if pad is None:
                print("[rec] controller disconnected")
                break
            tokens, lx, ly, lt, rt, raw = pad
            name = f"{n:06d}.jpg"
            cv2.imwrite(str(frames_dir / name), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            key_like = {0x1000: "KeyS", 0x2000: "KeyD", 0x4000: "KeyA", 0x8000: "KeyW",
                        0x0100: "KeyQ", 0x0200: "KeyZ"}
            ds.write(json.dumps({
                "i": n,
                "t": round(time.perf_counter() - t0, 3),
                "t_ns": time.perf_counter_ns(),
                "file": f"frames/{name}",
                "buttons": tokens,
                "lx": round(lx, 3), "ly": round(ly, 3), "lt": lt, "rt": rt,
                "pitch": round(green_dom, 1),
                "green_frac": round(green_frac, 4), "dark": round(dark, 4), "white": round(white, 4),
                "raw": raw,
                # kept for humans reading the file; the dataset builder uses "buttons"/"lx"/"ly"
                "keys": [key_like[m] for m in key_like if raw & m],
            }) + "\n")
            ds.flush()
            n += 1
            if not tokens and lx == 0 and ly == 0:
                idle += 1
            if n % 150 == 0:
                el = time.perf_counter() - t0
                print(f"[rec] {n} frames  {n / el:.1f} fps  pitch={100 * pitch / max(n, 1):.0f}%  last={tokens} "
                      f"lx={lx:+.2f} ly={ly:+.2f}", flush=True)
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0) % (1.0 / args.fps)))
    except KeyboardInterrupt:
        print("\n[rec] interrupted")
    finally:
        ds.close()
        cap.close()

    dur = time.perf_counter() - t0
    meta = {"schema_version": 2, "seconds": round(dur, 1), "frames": n,
            "fps_effective": round(n / dur, 2) if dur else 0,
            "idle_frames": idle, "idle_pct": round(100 * idle / max(n, 1), 1),
            "pitch_frames": pitch, "pitch_pct": round(100 * pitch / max(n, 1), 1),
            "pad_index": index, "xinput_dll": dll_name, "require_pitch": args.require_pitch,
            "gate": {"green_frac_min": 0.45, "dark_max": 0.12, "white_max": 0.05},
            "capture_guard": (guard.meta() if guard is not None else None),
            "cap_invalid_frames": cap_invalid,
            "episode_type": args.episode_type, "source": "record_pad", "labels": "human",
            "session_id": out.name, "argv": sys.argv[1:]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
