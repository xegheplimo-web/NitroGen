"""Human-readable timeline of one recorded round — for "watch it and tell me
what it did" reviews.

Joins episode.jsonl (what went to the pad) with radar.jsonl movement rows (what
the rule layer decided) and prints only *changes*: button down/up, movement mode
or reason flips, sprint on/off. One line per change, with the clock, so a round
can be audited without watching the video frame by frame.

    python scripts/round_timeline.py out/fc/live_20261103_gru2            # all
    python scripts/round_timeline.py out/fc/live_20261103_gru2 --from 30 --to 60
    python scripts/round_timeline.py <dir> --only SOUTH,EAST,LB
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def jsonl(p: Path):
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def fmt(p) -> str:
    if not isinstance(p, dict):
        return "-"
    return f"({p['x']:.2f},{p['y']:.2f})"


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    rec = Path(args[0])
    lo, hi = 0.0, 1e9
    only: set[str] = set()
    for i, a in enumerate(args):
        if a == "--from" and i + 1 < len(args):
            lo = float(args[i + 1])
        if a == "--to" and i + 1 < len(args):
            hi = float(args[i + 1])
        if a == "--only" and i + 1 < len(args):
            only = {x.strip().upper() for x in args[i + 1].split(",") if x.strip()}

    ep = {r.get("i"): r for r in jsonl(rec / "episode.jsonl") if r.get("i") is not None}
    mv = {r.get("i"): r for r in jsonl(rec / "radar.jsonl")
          if r.get("type") == "movement" and r.get("i") is not None}
    if not ep:
        print(f"[timeline] no episode.jsonl in {rec}")
        return 2

    t0 = min(float(r.get("t") or 0) for r in ep.values())
    prev_btn: set[str] = set()
    prev_mode = prev_reason = prev_rt = None
    n = 0
    for i in sorted(ep):
        r = ep[i]
        t = float(r.get("t") or 0) - t0
        if t < lo or t > hi:
            prev_btn = set(r.get("buttons") or [])
            continue
        m = mv.get(i) or {}
        btn = set(r.get("buttons") or [])
        rt = int(r.get("rt") or 0)
        mode = m.get("mode")
        reason = m.get("reason")
        ball = (m.get("movement") or {}).get("ball") or m.get("ball")
        marker = (m.get("movement") or {}).get("marker") or m.get("marker")

        downs = sorted(btn - prev_btn)
        ups = sorted(prev_btn - btn)
        mode_ch = mode is not None and mode != prev_mode
        reason_ch = reason is not None and reason != prev_reason
        rt_ch = rt != prev_rt and (rt > 0 or (prev_rt or 0) > 0)

        show = False
        parts = []
        if downs:
            parts.append("+" + "+".join(downs))
            show = True
        if ups:
            parts.append("-" + "-".join(ups))
            show = True
        if mode_ch or reason_ch:
            parts.append(f"mode={mode}/{reason}")
            show = True
        if rt_ch:
            parts.append(f"rt={rt}")
            show = True

        if only:
            show = show and bool((btn | prev_btn) & only)
        if show:
            n += 1
            ctx = f" ball={fmt(ball)} marker={fmt(marker)}" if (ball or marker) else ""
            print(f"{t:7.2f}s  {'  '.join(parts)}{ctx}")

        prev_btn, prev_mode, prev_reason, prev_rt = btn, mode if mode else prev_mode, \
            reason if reason else prev_reason, rt

    print(f"[timeline] {n} change lines, {len(ep)} frames, {rec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
