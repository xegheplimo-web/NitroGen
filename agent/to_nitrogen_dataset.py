"""Convert record_pad/record_fc session dirs into the NitroGen-Full fine-tune dataset layout.

Target layout (what subbon/NitroGen-Full train.py's GameplayDataset expects):

    <out>/<session_name>/
        frames/frame_000000.jpg     # 0-indexed, one row per frame
        actions.jsonl               # {"frame": i, "timestamp": t,
                                    #  "actions": {"buttons": {15 bools}, "sticks": {6 floats}}}

Conventions handled here:
  - Our ly is XInput (+1 = stick up); NitroGen/pygame space is (-1 = up) -> AXIS_LEFTY = -ly.
  - Our lt/rt are 0-255 ints -> sticks LEFT_TRIGGER/RIGHT_TRIGGER in [0,1].
  - Keyboard sessions ("keys") are translated with the same KEY_TO_TOKEN map build_bc_dataset
    uses, so old keyboard-recorded sessions convert too. Arrows -> lx/ly then flipped.
  - Triggers also land in the trigger *button* token through the trainer's own rule
    (sticks > 0.5 -> token 1.0), matching gui_recorder's format.

    python agent/to_nitrogen_dataset.py out/fc/dataset/session1 out/fc/dataset/session2 \
        --out E:/NitroGen-Full/my_dataset
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

from build_bc_dataset import KEY_TO_TOKEN  # noqa: E402

BUTTON_KEYS = ["SOUTH", "EAST", "WEST", "NORTH", "LEFT_SHOULDER", "RIGHT_SHOULDER",
               "BACK", "START", "LEFT_THUMB", "RIGHT_THUMB", "GUIDE",
               "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT"]
STICK_KEYS = ["AXIS_LEFTX", "AXIS_LEFTY", "AXIS_RIGHTX", "AXIS_RIGHTY",
              "LEFT_TRIGGER", "RIGHT_TRIGGER"]


def row_to_actions(r: dict) -> dict:
    tokens = set(r.get("buttons") or [])
    lx = float(r.get("lx") or 0.0)
    ly = float(r.get("ly") or 0.0)
    lt = float(r.get("lt") or 0.0) / 255.0
    rt = float(r.get("rt") or 0.0) / 255.0
    if not tokens and "keys" in r:  # keyboard session -> translate
        held = set(r.get("keys") or [])
        for k in held:
            tok = KEY_TO_TOKEN.get(k)
            if tok:
                tokens.add(tok)
        lx = 1.0 if "ArrowRight" in held else (-1.0 if "ArrowLeft" in held else 0.0)
        ly = 1.0 if "ArrowUp" in held else (-1.0 if "ArrowDown" in held else 0.0)
        lt = 1.0 if "LEFT_TRIGGER" in tokens else 0.0
        rt = 1.0 if "RIGHT_TRIGGER" in tokens else 0.0
    buttons = {name: (1 if name in tokens else 0) for name in BUTTON_KEYS}
    sticks = {
        "AXIS_LEFTX": lx,
        "AXIS_LEFTY": -ly,  # NitroGen space: -1 = up; ours (XInput): +1 = up
        "AXIS_RIGHTX": 0.0,
        "AXIS_RIGHTY": 0.0,
        "LEFT_TRIGGER": max(0.0, min(1.0, lt)),
        "RIGHT_TRIGGER": max(0.0, min(1.0, rt)),
    }
    return {"buttons": buttons, "sticks": sticks}


def convert_session(sess: Path, out_root: Path, stride: int) -> dict:
    rows = [json.loads(l) for l in (sess / "dataset.jsonl").open(encoding="utf-8") if l.strip()]
    rows = rows[::stride]
    run = out_root / sess.name
    frames_dir = run / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    n_missing = 0
    with (run / "actions.jsonl").open("w", encoding="utf-8") as fp:
        for i, r in enumerate(rows):
            src = sess / r["file"]
            dst = frames_dir / f"frame_{i:06d}.jpg"
            if not src.exists():
                n_missing += 1
                continue
            if not dst.exists():
                try:
                    os.link(src, dst)          # same drive -> zero-cost hardlink
                except OSError:
                    import shutil
                    shutil.copy2(src, dst)
            fp.write(json.dumps({
                "frame": i,
                "timestamp": round(float(r.get("t") or i / 15.0), 4),
                "actions": row_to_actions(r),
            }) + "\n")
            n_ok += 1
    meta = {"source_session": str(sess), "rows": n_ok, "missing_frames": n_missing,
            "stride": stride, "ly_flipped": "xinput +1up -> nitrogen -1up"}
    (run / "convert_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="record_pad/record_fc session dirs")
    ap.add_argument("--out", required=True, help="dataset root (one subdir per session)")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for s in args.sessions:
        sess = Path(s)
        if not (sess / "dataset.jsonl").exists():
            print(f"[skip] {sess}: no dataset.jsonl")
            continue
        meta = convert_session(sess, out_root, args.stride)
        print(f"[ok] {sess.name}: rows={meta['rows']} missing={meta['missing_frames']}")
    print(f"[done] dataset root: {out_root} -> set DATASET_PATH in NitroGen-Full/train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
