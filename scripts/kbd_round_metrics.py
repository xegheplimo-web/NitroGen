"""Objective metrics for one live record dir (works on any play_bc_pad run).

Why: frame-acc and "it looked dumb" are not measurements. These numbers come only
from artifacts on disk (radar.jsonl / episode.jsonl / probs.jsonl), so two rounds
are comparable without trusting anyone's impression.

    python scripts/kbd_round_metrics.py out/fc/live_20261103_gru2 [more dirs...]

Columns: on-ball share (marker->ball <= 0.10), ball side split, presses by token
(rising edges), sprint share (rt>0), LT share, inference latency p50/p95, radar
health (share of rows with a marker and a ball pick).
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from radar import pick_ball  # noqa: E402

ON_BALL = 0.10


def read_jsonl(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def metrics(d: Path) -> dict:
    radar = [r for r in read_jsonl(d / "radar.jsonl") if r.get("ok")]
    ep = read_jsonl(d / "episode.jsonl")
    pr = read_jsonl(d / "probs.jsonl")

    on_ball = left = right = 0
    with_marker = with_ball = 0
    xs = []
    for r in radar:
        blobs = r.get("blobs") or []
        ball = pick_ball(blobs)
        mk = [b for b in blobs if b.get("cls") == "marker"]
        if mk:
            with_marker += 1
        if not ball:
            continue
        with_ball += 1
        xs.append(float(ball["x"]))
        if not mk:
            continue
        m = min(mk, key=lambda b: (b["x"] - ball["x"]) ** 2 + (b["y"] - ball["y"]) ** 2)
        if math.hypot(m["x"] - ball["x"], m["y"] - ball["y"]) <= ON_BALL:
            on_ball += 1
            if ball["x"] > 0.5:
                right += 1
            else:
                left += 1

    presses = Counter()
    prev = set()
    rt_on = lt_on = 0
    for r in ep:
        cur = set(r.get("buttons") or [])
        for t in cur - prev:
            presses[t] += 1
        prev = cur
        if (r.get("rt") or 0) > 0:
            rt_on += 1
        if (r.get("lt") or 0) > 0:
            lt_on += 1

    lats = sorted(float(r["lat_ms"]) for r in pr if isinstance(r.get("lat_ms"), (int, float)))
    xs.sort()
    n = len(radar) or 1
    return {
        "dir": d.name, "radar_rows": len(radar), "episode_rows": len(ep),
        "probs_rows": len(pr),
        "marker_present": round(with_marker / n, 3),
        "ball_present": round(with_ball / n, 3),
        "on_ball_share": round(on_ball / n, 3),
        "on_ball_attacking_side": round(max(left, right) / (left + right), 3) if left + right else None,
        "ball_x_p50": round(xs[len(xs) // 2], 3) if xs else None,
        "ball_x_p90": round(xs[int(len(xs) * 0.9)], 3) if xs else None,
        "presses": dict(presses.most_common(6)),
        "sprint_share": round(rt_on / (len(ep) or 1), 3),
        "lt_share": round(lt_on / (len(ep) or 1), 3),
        "lat_p50": round(lats[len(lats) // 2], 1) if lats else None,
        "lat_p95": round(lats[int(len(lats) * 0.95)], 1) if lats else None,
    }


def main() -> int:
    dirs = [Path(a) for a in sys.argv[1:]] or [Path("out/fc/live_20261103_gru2")]
    rows = [metrics(d) for d in dirs if d.exists()]
    if not rows:
        print("no record dirs found")
        return 2
    cols = list(rows[0])
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
