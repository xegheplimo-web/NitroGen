"""Comparable per-episode football metrics, computed identically for every policy.

Answers the review point that raw kick counts are not comparable across policies: these
definitions are fixed here once and applied to scripted and NitroGen runs alike.

Usage:
    python agent/episode_stats.py out/soccer/baseline_scripted_300s out/soccer/ng_run1 [...]
    python agent/episode_stats.py --glob "out/soccer/ng_run*"
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

PITCH_X = 2200
PITCH_Y = 1300


def load(run_dir: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in (run_dir / "episode.jsonl").open(encoding="utf-8") if line.strip()]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return rows, summary


def analyse(run_dir: Path) -> dict:
    rows, summary = load(run_dir)
    series = [(r["t"], r["state"]) for r in rows if isinstance(r.get("state"), dict)]
    if not series:
        return {"run": run_dir.name, "error": "no oracle samples"}

    dur = summary.get("seconds") or 0
    poss = Counter(st.get("possession") for _, st in series)
    n = len(series)

    # possession losses: we had the ball and the opponent took it (home -> away)
    losses = 0
    loose = 0
    prev = None
    for _, st in series:
        p = st.get("possession")
        if prev == "home" and p == "away":
            losses += 1
        if prev == "home" and p == "none":
            loose += 1
        prev = p

    # pass attempts / completions (same rule as the gate): after a pass, possession returns to
    # home while the ball has travelled >= 80 pitch units.
    attempts = completions = 0
    last_at = None
    for i, (t, st) in enumerate(series):
        k = st.get("kicks") or {}
        if k.get("lastKick") == "pass" and k.get("lastKickAt") != last_at:
            last_at = k.get("lastKickAt")
            attempts += 1
            bx = (st.get("ball") or {}).get("x", 0)
            by = (st.get("ball") or {}).get("y", 0)
            for t2, st2 in series[i + 1:]:
                if t2 - t > 4.0:
                    break
                b2 = st2.get("ball") or {}
                moved = ((b2.get("x", 0) - bx) ** 2 + (b2.get("y", 0) - by) ** 2) ** 0.5
                if st2.get("possession") == "home" and moved >= 80:
                    completions += 1
                    break

    kicks = series[-1][1].get("kicks") or {}
    shots = kicks.get("shotAttempts", 0)
    passes = kicks.get("passAttempts", 0)

    in_attacking_half = sum(1 for _, st in series if (st.get("ball") or {}).get("x", 0) > PITCH_X / 2) / n
    in_defensive_half = sum(1 for _, st in series if (st.get("ball") or {}).get("x", 0) <= PITCH_X / 2) / n

    # how often the squad actually did something: distinct key codes seen
    codes = Counter()
    for r in rows:
        codes.update(r.get("keys") or [])

    return {
        "run": run_dir.name,
        "policy": summary.get("policy"),
        "seconds": round(dur, 1),
        "action_hz": summary.get("action_hz"),
        "obs_hz": summary.get("obs_hz"),
        "chunk_size": summary.get("chunk_size"),
        "predict_ms_p50": (summary.get("predict_ms") or {}).get("p50"),
        "samples": n,
        "clock_final": series[-1][1].get("clock"),
        "score_final": series[-1][1].get("score"),
        "pass_attempts": passes,
        "passes_completed": completions,
        "pass_completion_rate": round(completions / attempts, 3) if attempts else None,
        "shots": shots,
        "shots_per_min": round(shots / (dur / 60), 2) if dur else None,
        "possession_share": {k: round(v / n, 3) for k, v in poss.items()},
        "possession_losses": losses,
        "went_loose_from_home": loose,
        "ball_in_attacking_half": round(in_attacking_half, 3),
        "ball_in_defensive_half": round(in_defensive_half, 3),
        "distinct_keys": len(codes),
        "top_keys": codes.most_common(6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=[])
    ap.add_argument("--glob", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    dirs = [Path(p) for p in args.runs]
    if args.glob:
        dirs += [Path(p) for p in sorted(glob.glob(args.glob))]
    if not dirs:
        ap.error("provide run dirs or --glob")

    out = [analyse(d) for d in dirs]
    print(f"{'run':28s} {'pol':9s} {'sec':>5s} {'actHz':>6s} {'pass':>5s} {'cmp%':>6s} {'shot':>5s} "
          f"{'poss_home':>9s} {'loss':>5s} {'atkHalf':>8s} {'score':>8s}")
    for r in out:
        if "error" in r:
            print(f"{r['run']:28s} ERROR {r['error']}")
            continue
        print(f"{r['run']:28s} {str(r['policy']):9s} {r['seconds']:5.0f} {str(r['action_hz']):>6s} "
              f"{r['pass_attempts']:5d} {str(r['pass_completion_rate']):>6s} {r['shots']:5d} "
              f"{r['possession_share'].get('home', 0):9.2f} {r['possession_losses']:5d} "
              f"{r['ball_in_attacking_half']:8.2f} {str(r['score_final']):>8s}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[json] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
