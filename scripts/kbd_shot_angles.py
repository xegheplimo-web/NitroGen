"""Shot-angle coverage from a keyboard session (T-141 analysis hook).

Input : out/fc/kbd_trial/sessions/<stamp>/  (rec_v3 output)
Output: shot map: for every D key-down, the ball's minimap position taken from
        the recorded video (radar box fractions reuse the live pipeline), plus a
        replay window detector used as a *heuristic* 'probably scored' flag.

Usage:
    ./.venv/Scripts/python.exe scripts/kbd_shot_angles.py 20261103_213528
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))  # noqa: E402
sys.path.insert(0, "nitrogen")  # noqa: E402

import radar  # noqa: E402

SHOT_VK = 0x44  # D
WINDOW_AFTER = 0.8   # seconds after key-down where the ball position is read
REPLAY_HOLD = 3.0    # no marker for this long inside next 12 s -> cutscene


def load(session: str, base: Path):
    d = base / "out/fc/kbd_trial/sessions" / session
    keys = [json.loads(l) for l in (d / "keys.jsonl").open(encoding="utf-8")]
    frames = [json.loads(l) for l in (d / "frames.jsonl").open(encoding="utf-8")]
    return d, keys, frames


def qpc_to_frame_idx(keys, frames):
    # frames.jsonl records qpc at write time; keys.jsonl also records qpc.
    qpc = [f["qpc"] for f in frames]
    def idx_of(t):
        lo, hi = 0, len(qpc) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if qpc[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        return lo
    return idx_of


def main(session: str) -> int:
    base = Path(__file__).resolve().parents[1]
    d, keys, frames = load(session, base)
    video = d / "video.mp4"
    idx = qpc_to_frame_idx(keys, frames)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video frames {total}, keys {len(keys)}")
    downs = [k for k in keys if k["evt"] == "down" and k["vk"] == SHOT_VK]
    print(f"shot key-downs: {len(downs)}")

    picker = radar.BallPicker()
    rows, last_marker_frame = [], -10 ** 9

    def radar_at(i: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok or f is None:
            return {}
        return radar.extract(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), picker=picker)

    # replay detector needs marker timeline; scan sparse: every 10th frame
    marker_t = []
    for i in range(0, total, 10):
        st = radar_at(i)
        if any(b.get("cls") == "marker" for b in st.get("blobs") or []):
            t = frames[min(i, len(frames) - 1)]["t_ms"]
            marker_t.append(t)
            last_marker_frame = i

    for k in downs:
        # ball position at the moment the shot key went down (+window)
        fpos = idx(k["qpc"])
        st = radar_at(fpos)
        ball = [b for b in st.get("blobs") or [] if b.get("cls") == "ball"]
        bx, by = ((ball[0]["x"], ball[0]["y"]) if ball else (0.0, 0.0))
        bx, by = bx or 0.0, by or 0.0
        # 'probable goal' heuristic: marker disappears for >= REPLAY_HOLD ms
        # within 12 s after the shot
        t_shot = k["t_ms"]
        after = [t for t in marker_t if t_shot <= t <= t_shot + 12000]
        probable = "yes" if not after else "no"
        zone = ("no_ball" if (bx, by) == (0.0, 0.0) else
                ("very_deep"  if bx >= 0.85 else
                 "deep"       if bx >= 0.75 and 0.25 <= by <= 0.75 else
                 "half_space" if bx >= 0.7 and (by < 0.25 or by > 0.75) else
                 "mid"        if bx >= 0.6 else "far"))
        rows.append({"t": t_shot, "x": bx, "y": by, "zone": zone, "probable_goal": probable})
        print(rows[-1])

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
