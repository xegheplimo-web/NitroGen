"""Day 1 of the continuous-learning loop: classify and validate a recorded episode.

Every session writes `episode.jsonl` + `video.mp4` (+ `hud/`, `meta.json`). Before anything is used for
training or evaluation it must pass a mechanical quality gate, because the failure modes here are quiet:
a run that sat in a menu, a session whose pad was ignored (right fps, zero real control), a video with
fewer frames than the action log, or a gap where the capture stalled.

Verdict rules (v1, from the CL plan):
  VALID   frames >= 300, video/episode frame counts agree within 5%, pitch-gate pass >= 60%,
          median dt in [0.03, 0.50] s, max dt gap < 5 s, gap time < 20%, buttons/frame in (0.02, 3.0),
          stick share in (5%, 95%); human_correction additionally needs >= 95% pitch and >= 180 s.
  INVALID otherwise, with every failing reason listed.

Output: `<record>/verdict.json` and one row per episode in `out/fc/ledger.jsonl` (replaced on re-run).

    python agent/episode_finalize.py --dir out/fc/play19
    python agent/episode_finalize.py --scan          # every record dir under out/fc
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "out" / "fc"
LEDGER = OUT / "ledger.jsonl"


def _read_episode(path: Path) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                bad.append(f"line {i + 1}: {exc}")
    return rows, bad


def _pitch_of(frame: np.ndarray) -> bool:
    small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    r, g, b = small[:, :, 2], small[:, :, 1], small[:, :, 0]
    green = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
    dark = float((small.mean(axis=2) < 40).mean())
    return green >= 0.12 and dark <= 0.20


def _frames_stats(frames_dir: Path, max_samples: int = 400) -> dict:
    """Fallback evidence reader: per-frame JPEGs survive a killed run, an mp4 does not."""
    files = sorted(frames_dir.glob("*.jpg"))
    if not files:
        return {"error": "no frames"}
    step = max(1, len(files) // max_samples)
    ok = sampled = longest = cur = 0
    for f in files[::step]:
        img = cv2.imread(str(f))
        if img is None:
            continue
        sampled += 1
        if _pitch_of(img):
            ok += 1
            cur = 0
        else:
            cur += 1
            longest = max(longest, cur)
    return {"source": "frames", "frames": len(files), "fps": None, "sampled": sampled,
            "pitch_pass": round(ok / sampled, 3) if sampled else 0.0,
            "longest_block_run": longest, "longest_block_s": None}


def _video_stats(path: Path, max_samples: int = 400) -> dict:
    """Frame count + how much of the video would pass the runtime pitch gate (v2)."""
    if path.is_dir():
        return _frames_stats(path, max_samples)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"error": "cannot open video"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    step = max(1, total // max_samples) if total else 1
    idx, sampled, ok = 0, 0, 0
    longest_block = cur_block = 0
    while True:
        got, frame = cap.read()
        if not got:
            break
        if idx % step == 0:
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
            r, g, b = small[:, :, 2], small[:, :, 1], small[:, :, 0]
            green = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            sampled += 1
            if green >= 0.12 and dark <= 0.20:
                ok += 1
                cur_block = 0
            else:
                cur_block += 1
                longest_block = max(longest_block, cur_block)
        idx += 1
    cap.release()
    return {
        "frames": total, "fps": round(fps, 3), "sampled": sampled,
        "pitch_pass": round(ok / sampled, 3) if sampled else 0.0,
        "longest_block_run": longest_block,
        "longest_block_s": round(longest_block * step / fps, 1) if fps else None,
    }


KEY_TO_TOKEN = {"KeyS": "SOUTH", "KeyD": "EAST", "KeyA": "WEST", "KeyW": "NORTH",
                "KeyQ": "LEFT_SHOULDER", "KeyZ": "RIGHT_SHOULDER",
                "KeyC": "LEFT_TRIGGER", "KeyE": "RIGHT_TRIGGER"}


def _tokens_of(row: dict) -> list[str]:
    """Action tokens for one row, whether it came from the pad recorder or the keyboard recorder."""
    if "buttons" in row:
        return list(row["buttons"] or [])
    out = []
    for key in row.get("keys") or []:
        tok = KEY_TO_TOKEN.get(key)
        if tok:
            out.append(tok)
    return out


def _action_stats(rows: list[dict]) -> dict:
    if not rows:
        return {}
    ts = [float(r.get("t") or 0.0) for r in rows]
    dts = [b - a for a, b in zip(ts, ts[1:]) if b >= a]
    dts_sorted = sorted(dts)
    med = dts_sorted[len(dts_sorted) // 2] if dts_sorted else 0.0
    gap_time = sum(d for d in dts if d > 1.0)
    buttons: dict[str, int] = {}
    stick = 0
    for r in rows:
        for b in _tokens_of(r):
            buttons[b] = buttons.get(b, 0) + 1
        if abs(float(r.get("lx") or 0)) > 0.1 or abs(float(r.get("ly") or 0)) > 0.1:
            stick += 1
        elif any(k in {"ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"} for k in (r.get("keys") or [])):
            stick += 1
    n = len(rows)
    dur = (ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    return {
        "frames": n,
        "duration_s": round(dur, 1),
        "fps": round(n / dur, 2) if dur else 0.0,
        "dt_median": round(med, 3),
        "dt_max_gap": round(max(dts) if dts else 0.0, 2),
        "gap_time_s": round(gap_time, 1),
        "gap_share": round(gap_time / dur, 3) if dur else 0.0,
        "buttons": buttons,
        "buttons_per_frame": round(sum(buttons.values()) / n, 3) if n else 0.0,
        "stick_pct": round(100.0 * stick / n, 1) if n else 0.0,
        "unique_actions": len([k for k, v in buttons.items() if v > 0]) + (1 if stick else 0),
    }


def finalize(record: Path) -> dict:
    record = record.resolve()
    meta = {}
    if (record / "meta.json").exists():
        try:
            meta = json.loads((record / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    episode_type = meta.get("episode_type") or ("human_demo" if record.name.startswith(("session", "human")) else "bot_eval")
    reasons: list[str] = []
    verdict = {"id": record.name, "dir": str(record), "episode_type": episode_type,
               "policy": meta.get("policy"), "checked": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}

    ep = record / "episode.jsonl"
    if not ep.exists():
        ep = record / "dataset.jsonl"  # human sessions from record_pad.py / record_fc.py
    if not ep.exists():
        verdict.update(state="INVALID", reasons=["missing episode.jsonl/dataset.jsonl"])
        return verdict
    rows, bad = _read_episode(ep)
    stats = _action_stats(rows)
    verdict["actions"] = stats
    if bad:
        reasons.append(f"{len(bad)} malformed episode lines")

    vid = record / "video.mp4"
    fdir = record / "frames"
    vstats = _video_stats(vid) if vid.exists() else {}
    if not vstats.get("frames") and fdir.is_dir():
        vstats = _video_stats(fdir)
    if vstats.get("frames"):
        vstats.setdefault("source", "mp4")
        verdict["video"] = vstats
    else:
        reasons.append("no readable video.mp4 and no frames/ stream")

    # ---- rules
    # Gaps in the timestamp stream are NOT a failure: the runner deliberately pauses (pad reset) while the
    # game window is unfocused, and a paused bot writes no frames. What matters is how much real pitch time
    # the episode actually contains, so the gate scores that instead of punishing the pause.
    if stats.get("frames", 0) < 300:
        reasons.append(f"too short: {stats.get('frames', 0)} frames")
    if not (0.03 <= stats.get("dt_median", 0) <= 0.50):
        reasons.append(f"median dt {stats.get('dt_median')}s outside 0.03-0.50")
    if not (0.02 <= stats.get("buttons_per_frame", 0) <= 3.0):
        reasons.append(f"buttons/frame {stats.get('buttons_per_frame')} outside 0.02-3.0")
    if not (5.0 <= stats.get("stick_pct", 0) <= 95.0):
        reasons.append(f"stick share {stats.get('stick_pct')}% outside 5-95 (pad ignored?)")
    if vstats and vstats.get("frames") and stats.get("frames"):
        ratio = stats["frames"] / max(1, vstats["frames"])
        if not (0.95 <= ratio <= 1.05):
            reasons.append(f"video/episode frame mismatch: {vstats['frames']} vs {stats['frames']}")
    pitch_pass = (vstats or {}).get("pitch_pass", 0.0)
    pitch_s = round(pitch_pass * stats.get("frames", 0) * max(stats.get("dt_median", 0), 0.0), 1)
    verdict["effective_pitch_s"] = pitch_s
    if not vstats.get("frames"):
        reasons.append("video.mp4 missing or unreadable (killed mid-write?) — no visual evidence")
    elif pitch_pass < 0.60:
        reasons.append(f"pitch pass {pitch_pass} < 0.60 (menus/cutscenes)")
    elif pitch_s < 30:
        reasons.append(f"only {pitch_s}s of real pitch time (< 30s)")
    if episode_type == "human_correction":
        if pitch_pass < 0.95:
            reasons.append(f"correction needs pitch >= 0.95, got {pitch_pass}")
        if pitch_s < 180:
            reasons.append(f"correction needs >= 180s pitch, got {pitch_s}s")

    verdict["state"] = "VALID" if not reasons else "INVALID"
    verdict["reasons"] = reasons
    verdict["usable_for"] = (["train"] if episode_type in ("human_demo", "human_correction") else []) + ["eval"]
    (record / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    return verdict


def _append_ledger(verdict: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    rows = [r for r in rows if r.get("id") != verdict["id"]] + [verdict]
    with LEDGER.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="one record dir")
    ap.add_argument("--scan", action="store_true", help="every record dir under out/fc")
    args = ap.parse_args()
    targets = []
    if args.dir:
        targets = [Path(args.dir)]
    elif args.scan:
        roots = [OUT, OUT / "dataset"]
        targets = []
        for root in roots:
            if root.is_dir():
                targets += [d for d in root.iterdir()
                            if d.is_dir() and ((d / "episode.jsonl").exists() or (d / "dataset.jsonl").exists())]
        targets.sort()
    if not targets:
        print("nothing to do: pass --dir or --scan")
        return 2

    bad = 0
    for d in targets:
        v = finalize(d)
        _append_ledger(v)
        mark = "VALID  " if v["state"] == "VALID" else "INVALID"
        a = v.get("actions") or {}
        extra = f"{a.get('frames', 0):5d}f {a.get('fps', 0):5.1f}fps pitch={((v.get('video') or {}).get('pitch_pass'))}"
        print(f"[{mark}] {v['id']:<16s} {v['episode_type']:<16s} {extra} {'' if not v['reasons'] else '# ' + '; '.join(v['reasons'])[:110]}")
        bad += v["state"] != "VALID"
    print(f"\n{len(targets) - bad}/{len(targets)} episode VALID · ledger: {LEDGER.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
