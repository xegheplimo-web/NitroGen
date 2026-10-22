"""Turn a recorded FC Online session into training arrays.

Labels are built from the game's own key bindings, not from whatever the model thinks they are:
arrows -> left stick, S/D/A/W -> A/B/X/Y, Q/Z/C/E -> shoulders/triggers. Frames stay as JPEG paths so
a one-hour session does not have to fit in RAM.

    python agent/build_bc_dataset.py out/fc/dataset/20261017_2140 --out out/fc/bc/session1.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

# key name -> (action token, analogue?)
KEY_TO_TOKEN = {
    "KeyS": "SOUTH",          # VB_AI_A pass
    "KeyD": "EAST",           # VB_AI_B shoot
    "KeyA": "WEST",           # VB_AI_X lob
    "KeyW": "NORTH",          # VB_AI_Y through
    "KeyQ": "LEFT_SHOULDER",  # VB_AI_LB switch
    "KeyZ": "RIGHT_SHOULDER", # VB_AI_RB
    "KeyC": "LEFT_TRIGGER",   # VB_AI_LT
    "KeyE": "RIGHT_TRIGGER",  # VB_AI_RT sprint
}


def load_session(sess: Path, stride: int = 1):
    """Read one recorded session into (files, buttons, axes) — no side effects, importable."""
    idx = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
    rows = [json.loads(l) for l in (sess / "dataset.jsonl").open(encoding="utf-8") if l.strip()]
    files, buttons, axes = [], [], []
    for r in rows[::stride]:
        held = set(r.get("keys") or [])
        b = np.zeros(len(BUTTON_ACTION_TOKENS), dtype=np.float32)
        if "buttons" in r:  # gamepad session from record_pad.py: labels are already action tokens
            for tok in r["buttons"]:
                if tok in idx:
                    b[idx[tok]] = 1.0
            lx = float(r.get("lx") or 0.0)
            ly = float(r.get("ly") or 0.0)
        else:  # keyboard session from record_fc.py
            for key in held:
                token = KEY_TO_TOKEN.get(key)
                if token and token in idx:
                    b[idx[token]] = 1.0
            lx = 1.0 if "ArrowRight" in held else (-1.0 if "ArrowLeft" in held else 0.0)
            ly = 1.0 if "ArrowUp" in held else (-1.0 if "ArrowDown" in held else 0.0)
        files.append(str(sess / r["file"]))
        buttons.append(b)
        axes.append([lx, ly])
    return files, buttons, axes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="+", help="one or more session dirs written by record_fc.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth frame")
    args = ap.parse_args()

    sessions = [Path(s) for s in args.session]
    idx = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
    files, buttons, axes = [], [], []
    session_ids: list[int] = []
    counts = {"frames": 0, "moving": 0, "idle": 0}
    for sid, sess in enumerate(sessions):
        rows = [json.loads(l) for l in (sess / "dataset.jsonl").open(encoding="utf-8") if l.strip()]
        if not rows:
            print(f"[skip] {sess}: empty dataset")
            continue
        for r in rows[::args.stride]:
            held = set(r.get("keys") or [])
            b = np.zeros(len(BUTTON_ACTION_TOKENS), dtype=np.float32)
            if "buttons" in r:  # gamepad session from record_pad.py: labels are already action tokens
                for tok in r["buttons"]:
                    if tok in idx:
                        b[idx[tok]] = 1.0
                lx = float(r.get("lx") or 0.0)
                ly = float(r.get("ly") or 0.0)
            else:  # keyboard session from record_fc.py
                for key in held:
                    token = KEY_TO_TOKEN.get(key)
                    if token and token in idx:
                        b[idx[token]] = 1.0
                lx = 1.0 if "ArrowRight" in held else (-1.0 if "ArrowLeft" in held else 0.0)
                ly = 1.0 if "ArrowUp" in held else (-1.0 if "ArrowDown" in held else 0.0)
            files.append(str(sess / r["file"]))
            buttons.append(b)
            axes.append([lx, ly])
            session_ids.append(sid)
            counts["frames"] += 1
            if lx or ly:
                counts["moving"] += 1
            elif not b.any():
                counts["idle"] += 1

    if not files:
        print("[abort] no frames collected")
        return 2

    buttons = np.stack(buttons)
    axes = np.stack(axes).astype(np.float32)
    name = "_".join(s.name for s in sessions) if len(sessions) > 1 else sessions[0].name
    out = Path(args.out) if args.out else REPO / "out" / "fc" / "bc" / (name + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, files=np.array(files), buttons=buttons, axes=axes,
                        session_ids=np.array(session_ids, dtype=np.int32))

    pos = buttons.sum(axis=0)
    print(f"[dataset] {out}  frames={len(files)}  dims={buttons.shape[1]}  sessions={len(sessions)}")
    print(f"[dataset] moving={counts['moving']} ({100 * counts['moving'] / max(counts['frames'], 1):.1f} %) "
          f"idle(no key at all)={counts['idle']} ({100 * counts['idle'] / max(counts['frames'], 1):.1f} %)")
    print("[dataset] button positives:", {BUTTON_ACTION_TOKENS[i]: int(pos[i]) for i in np.where(pos > 0)[0]})
    print("[dataset] axis non-zero: lx=%d ly=%d of %d" % (int((axes[:, 0] != 0).sum()), int((axes[:, 1] != 0).sum()), len(axes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
