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

# VK code -> action token (record_pad.py KEYBOARD mode writes raw VK codes; Sếp's official table)
VK_TO_TOKEN = {
    83: "SOUTH",           # S: chuyền ngắn / đổi cầu thủ
    68: "EAST",            # D: sút / tắc bóng
    65: "WEST",            # A: chuyền bổng / tạt / xoạc bóng
    87: "NORTH",           # W: chọc khe / gọi thủ môn
    81: "LEFT_SHOULDER",   # Q: kỹ thuật / gọi cầu thủ thứ 2
    90: "RIGHT_SHOULDER",  # Z: sút xoáy (cứa lòng)
    67: "LEFT_TRIGGER",    # C: che bóng / kèm người thấp
    69: "RIGHT_TRIGGER",   # E: chạy nhanh
    32: "LEFT_TRIGGER",    # SPACE: rê bóng dính chân (giữ LT + stick)
    16: "RIGHT_SHOULDER",  # SHIFT: skill rê bóng (kỹ thuật đơn giản)
    160: "RIGHT_SHOULDER", # LSHIFT: same as SHIFT
    161: "RIGHT_SHOULDER", # RSHIFT: same as SHIFT
    # X / CAPSLOCK macros (Q+Shift / C+Shift) are deliberately NOT mapped — the bot sends the
    # original pad combo directly, macros are a keyboard-only convenience (Boss decision 01/11).
}
VK_ARROW = {37: "lx-", 39: "lx+", 38: "ly-", 40: "ly+"}  # LEFT/RIGHT/UP/DOWN → left stick


def _key_entries(held):
    """Normalise a frame's `keys` list to (token_set, arrow_set).

    Accepts both legacy key-name strings (record_fc.py) and raw VK codes
    (record_pad.py KEYBOARD mode). WASD are buttons per the official table —
    only arrows drive the stick."""
    tokens, arrows = set(), set()
    for k in held:
        if isinstance(k, int):  # VK code from record_pad.py
            tok = VK_TO_TOKEN.get(k)
            if tok:
                tokens.add(tok)
            elif k in VK_ARROW:
                arrows.add(VK_ARROW[k])
        else:  # key name from record_fc.py
            tok = KEY_TO_TOKEN.get(k)
            if tok:
                tokens.add(tok)
            elif k == "ArrowRight":
                arrows.add("lx+")
            elif k == "ArrowLeft":
                arrows.add("lx-")
            elif k == "ArrowUp":
                arrows.add("ly-")
            elif k == "ArrowDown":
                arrows.add("ly+")
    return tokens, arrows


def _axes_from_arrows(arrows):
    lx = 1.0 if "lx+" in arrows else (-1.0 if "lx-" in arrows else 0.0)
    ly = 1.0 if "ly-" in arrows else (-1.0 if "ly+" in arrows else 0.0)
    return lx, ly


def load_session(sess: Path, stride: int = 1):
    """Read one recorded session into (files, buttons, axes) — no side effects, importable."""
    idx = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
    rows = [json.loads(l) for l in (sess / "dataset.jsonl").open(encoding="utf-8") if l.strip()]
    files, buttons, axes = [], [], []
    for r in rows[::stride]:
        held = set(r.get("keys") or [])
        b = np.zeros(len(BUTTON_ACTION_TOKENS), dtype=np.float32)
        if "buttons" in r and not held:  # pure gamepad session: labels are already action tokens
            for tok in r["buttons"]:
                if tok in idx:
                    b[idx[tok]] = 1.0
            lx = float(r.get("lx") or 0.0)
            ly = float(r.get("ly") or 0.0)
        elif held:  # keyboard session from record_fc.py or record_pad.py KEYBOARD mode
            tokens, arrows = _key_entries(held)
            for tok in tokens:
                if tok in idx:
                    b[idx[tok]] = 1.0
            lx, ly = _axes_from_arrows(arrows)
        else:  # no keys and no buttons: idle frame
            lx = 0.0
            ly = 0.0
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
            if "buttons" in r and not held:  # pure gamepad session: labels are already action tokens
                for tok in r["buttons"]:
                    if tok in idx:
                        b[idx[tok]] = 1.0
                lx = float(r.get("lx") or 0.0)
                ly = float(r.get("ly") or 0.0)
            elif held:  # keyboard session from record_fc.py or record_pad.py KEYBOARD mode
                tokens, arrows = _key_entries(held)
                for tok in tokens:
                    if tok in idx:
                        b[idx[tok]] = 1.0
                lx, ly = _axes_from_arrows(arrows)
            else:  # no keys and no buttons: idle frame
                lx = 0.0
                ly = 0.0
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
