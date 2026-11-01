"""Record a human FC Online session from a REAL input device (XInput pad or real keyboard).

Two input sources (--input-source, default "pad"):

  pad       XInput gamepad. FC Online ignores synthetic input (DECISIONS.md D-013) and the working
            actuation path is a virtual Xbox pad (D-014), so labelling human play straight from the
            pad produces labels in exactly the bot's output space -- no keyboard->pad translation,
            and XInput reads the physical controller from any integrity level.

  keyboard  Real keyboard, read via user32.GetAsyncKeyState polling. RECORD-ONLY: nothing is ever
            injected, so the game's input-injection filter (D-013) does not apply. Caveat: keys are
            a DIGITAL SNAP -- lx/ly end up in {-1,0,+1} (8 directions), not analogue stick data.
            Good enough for bootstrapping human demos, corrections and event labels (P0c), but
            PLAN_FC_V2 M2 still wants real analogue pad data when a controller is available.
            meta.json "input_source" marks which device produced the session.

Keyboard defaults (override with --key-map "K=TOKEN,..."): WASD/arrows -> left stick,
Z/X/C/V -> SOUTH/EAST/WEST/NORTH, Q/E -> LEFT/RIGHT_SHOULDER, Shift -> RIGHT_TRIGGER (rt=255),
LCtrl -> LEFT_TRIGGER (lt=255). Every row also stores the raw VK codes held in "keys" for
forensic re-mapping.

Logging (schema v2):
  <record>/dataset.jsonl  per frame: index i, t, t_ns, file, buttons, lx/ly, lt/rt, raw input word
                          (pad: XInput wButtons; keyboard: synthesised button mask),
                          keys (pad: Key* names; keyboard: VK codes held),
                          green_dom + green_frac + dark + white (pitch gate v3 evidence)
  <record>/frames/NNNNNN.jpg  the exact 256x256 the model would see
  <record>/meta.json      session id, argv, input_source, key_map, gate spec, pad info,
                          fps/idle/pitch stats, capture-guard stats

    python agent/record_pad.py --seconds 1800 --out out/fc/dataset/pad1
    python agent/record_pad.py --input-source keyboard --seconds 900 --out out/fc/dataset/kb1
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

# -- keyboard source (record-only polling, used when --input-source keyboard) -------------------
# GetAsyncKeyState only READS key state, so the game's input-injection filter (D-013) does not
# apply. Stick keys are a digital snap: each held key contributes +/-1 on its axis, so W+D gives
# lx=+1, ly=+1 (diagonal, like an analogue stick pushed into a corner).
KEYBOARD_STICK_VK = {
    0x57: (0.0, +1.0), 0x26: (0.0, +1.0),   # W / Up    -> ly=+1
    0x53: (0.0, -1.0), 0x28: (0.0, -1.0),   # S / Down  -> ly=-1
    0x44: (+1.0, 0.0), 0x27: (+1.0, 0.0),   # D / Right -> lx=+1
    0x41: (-1.0, 0.0), 0x25: (-1.0, 0.0),   # A / Left  -> lx=-1
}
DEFAULT_KEY_MAP = {  # key name -> action token; patch entries with --key-map
    "Z": "SOUTH",              # pass
    "X": "EAST",               # shoot
    "C": "WEST",               # lob/cross
    "V": "NORTH",              # through ball
    "Q": "LEFT_SHOULDER",      # switch player
    "E": "RIGHT_SHOULDER",
    "SHIFT": "RIGHT_TRIGGER",  # sprint -> rt=255
    "LCTRL": "LEFT_TRIGGER",   # -> lt=255
}
KEY_NAME_TO_VK = {
    "SHIFT": 0x10, "LCTRL": 0xA2, "RCTRL": 0xA3,
    "UP": 0x26, "DOWN": 0x28, "LEFT": 0x25, "RIGHT": 0x27,
    "SPACE": 0x20, "ENTER": 0x0D, "TAB": 0x09, "ESC": 0x1B, "BACK": 0x08,
}


def key_name_to_vk(name: str) -> int:
    name = name.strip().upper()
    if name in KEY_NAME_TO_VK:
        return KEY_NAME_TO_VK[name]
    if len(name) == 1:
        return ord(name)
    if name.startswith("0X"):
        return int(name, 16)
    if name.isdigit():
        return int(name)
    raise ValueError(f"unknown key name {name!r}")


def vk_to_key_name(vk: int) -> str:
    named = {v: k for k, v in KEY_NAME_TO_VK.items()}
    if vk in named:
        return named[vk]
    if 0x20 <= vk <= 0x7E:
        return chr(vk)
    return f"0x{vk:02X}"


def parse_key_map(override: str | None) -> tuple[dict[str, str], dict[int, str]]:
    """Merge --key-map "K=TOKEN,..." over the defaults -> (name->token, vk->token)."""
    name_map = dict(DEFAULT_KEY_MAP)
    if override:
        for part in override.split(","):
            k, sep, tok = part.partition("=")
            if not sep or not k.strip() or not tok.strip():
                raise SystemExit(f"[key-map] bad entry {part!r} (expected KEY=TOKEN)")
            name_map[k.strip().upper()] = tok.strip().upper()
    try:
        vk_map = {key_name_to_vk(k): t for k, t in name_map.items()}
    except ValueError as exc:
        raise SystemExit(f"[key-map] {exc}") from exc
    return name_map, vk_map


def read_keyboard(user32, vk_map: dict[int, str]):
    """Poll the real keyboard via GetAsyncKeyState -- record-only, nothing is injected.

    Returns (tokens, lx, ly, lt, rt, raw_word, held_vks). raw_word synthesises the XInput
    button word from mapped non-trigger keys so tools reading "raw" keep working; the true
    state is always in held_vks ("keys" in the dataset row) for forensic re-mapping.
    Returns None if the API call itself failed (caller logs once and keeps recording).
    """
    try:
        held = [vk for vk in range(1, 0xFF) if user32.GetAsyncKeyState(vk) & 0x8000]
    except Exception:
        return None
    held_set = set(held)
    lx = max(-1.0, min(1.0, sum(dx for vk, (dx, _dy) in KEYBOARD_STICK_VK.items() if vk in held_set)))
    ly = max(-1.0, min(1.0, sum(dy for vk, (_dx, dy) in KEYBOARD_STICK_VK.items() if vk in held_set)))
    mask_of = {tok: m for m, tok in BUTTON_MASK_TO_TOKEN.items()}
    tokens, lt, rt, raw = [], 0, 0, 0
    for vk in held:
        tok = vk_map.get(vk)
        if tok is None:
            continue
        if tok == "LEFT_TRIGGER":
            lt = 255
        elif tok == "RIGHT_TRIGGER":
            rt = 255
        else:
            raw |= mask_of.get(tok, 0)
        tokens.append(tok)
    return tokens, lx, ly, lt, rt, raw, held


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
    ap.add_argument("--input-source", default="pad", choices=["pad", "keyboard"],
                    help="pad = XInput gamepad (analogue); keyboard = real-keyboard polling "
                         "(record-only, digital snap -- see docstring)")
    ap.add_argument("--key-map", default=None, metavar="K=TOKEN,...",
                    help='keyboard only: patch key bindings, e.g. "Z=SOUTH,X=EAST" '
                         "(unlisted keys keep the defaults; stick stays WASD/arrows)")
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

    lib = dll_name = index = user32 = None
    vk_to_token: dict[int, str] = {}
    key_map_meta = None
    if args.input_source == "keyboard":
        user32 = ctypes.WinDLL("user32")
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = wintypes.SHORT
        key_map_meta, vk_to_token = parse_key_map(args.key_map)
        print(f"[rec] input=keyboard (record-only GetAsyncKeyState polling) fps={args.fps} "
              f"out={args.out}", flush=True)
        print(f"[rec] key_map={key_map_meta}  stick=WASD/arrows -- set the game to match",
              flush=True)
    else:
        if args.key_map:
            print("[rec] --key-map ignored for --input-source pad", flush=True)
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
    kb_frames = 0
    kb_fail_logged = False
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
            if args.input_source == "keyboard":
                kb = read_keyboard(user32, vk_to_token)
                if kb is None:
                    if not kb_fail_logged:
                        print("[rec] GetAsyncKeyState failed; logging frames with empty input",
                              flush=True)
                        kb_fail_logged = True
                    tokens, lx, ly, lt, rt, raw, keys = [], 0.0, 0.0, 0, 0, 0, []
                else:
                    tokens, lx, ly, lt, rt, raw, keys = kb
                if keys:
                    kb_frames += 1
            else:
                pad = read_pad(lib, index)
                if pad is None:
                    print("[rec] controller disconnected")
                    break
                tokens, lx, ly, lt, rt, raw = pad
                keys = None  # pad rows keep the human-readable Key* names below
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
                # kept for humans/forensics; the dataset builder uses "buttons"/"lx"/"ly".
                # pad rows: Key* names. keyboard rows: VK codes currently held.
                "keys": keys if keys is not None else [key_like[m] for m in key_like if raw & m],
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
            "input_source": args.input_source, "key_map": key_map_meta,
            "keyboard_frames_seen": kb_frames,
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
