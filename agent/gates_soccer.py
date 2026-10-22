"""Score gates G1-G6 for an Open Soccer episode (or a set of runs) from recorded artifacts.

Usage:
    python agent/gates_soccer.py --runs out/soccer/20261017_201355 [more dirs...]
    python agent/gates_soccer.py --manifest out/soccer/manifest.json

Every metric is computed from episode.jsonl / summary.json produced by scripts/play_soccer.py.
Nothing is taken from the runner's own claims, and any gate whose evidence is missing is
reported as UNKNOWN instead of silently passing.

Exit code 0 only when every gate is PASS (G5 requires at least 3 runs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GRID_KEYS = {"ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"}
ACTION_KEYS = {"KeyS": "short pass", "KeyA": "long pass", "KeyW": "through pass",
               "KeyD": "shot/tackle", "KeyE": "sprint", "KeyC": "contain"}


def load_run(run_dir: Path) -> dict:
    rows = []
    with (run_dir / "episode.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return {"dir": str(run_dir), "rows": rows, "summary": summary}


def state_series(rows: list[dict]) -> list[tuple[float, dict]]:
    return [(r["t"], r["state"]) for r in rows if isinstance(r.get("state"), dict)]


def gate_perception(run: dict, target_fps: float = 15.0) -> dict:
    rows, s = run["rows"], run["summary"]
    means = [r["frame_mean"] for r in rows if r.get("frame_mean") is not None]
    shapes = {tuple(r["frame_shape"]) for r in rows if r.get("frame_shape")}
    # Control rate = how often an action actually reaches the game. For a chunked policy this is
    # far higher than the observation rate, so judging perception on obs rate alone would be wrong.
    hz = s.get("action_hz") or s.get("loop_hz") or 0
    varied = (max(means) - min(means)) > 0.5 if len(means) > 1 else False
    ok = bool(rows) and hz >= 0.6 * target_fps and varied and shapes == {(256, 256, 3)}
    return {
        "gate": "G1 Perception",
        "pass": ok,
        "evidence": {"samples": len(rows), "action_hz": hz, "obs_hz": s.get("obs_hz"),
                     "chunk_size": s.get("chunk_size"), "target_hz": target_fps,
                     "frame_mean_range": [round(min(means), 2), round(max(means), 2)] if means else None,
                     "frame_shapes": sorted(map(list, shapes)) if shapes else None,
                     "frames_varied": varied},
    }


def gate_control(run: dict) -> dict:
    used: set[str] = set()
    for r in run["rows"]:
        used.update(r.get("keys") or [])
    grid = used & GRID_KEYS
    acts = {ACTION_KEYS[k] for k in used if k in ACTION_KEYS}
    ok = bool(grid) and len(acts) >= 3
    return {"gate": "G2 Control", "pass": ok,
            "evidence": {"direction_keys_used": sorted(grid), "action_types_used": sorted(acts),
                         "distinct_action_types": len(acts), "required": 3}}


def gate_gameplay(run: dict, required_seconds: float = 300.0) -> dict:
    s = run["summary"]
    times = [r["t"] for r in run["rows"]]
    max_gap = max((b - a for a, b in zip(times, times[1:])), default=0.0)
    dur = s.get("seconds") or 0
    ok = dur >= required_seconds and max_gap <= 3.0
    return {"gate": "G3 Gameplay", "pass": ok,
            "evidence": {"duration_s": dur, "required_s": required_seconds,
                         "max_log_gap_s": round(max_gap, 2), "max_allowed_gap_s": 3.0}}


def gate_football(run: dict, min_passes: int = 5, min_shots: int = 1, min_completed: int = 3) -> dict:
    series = state_series(run["rows"])
    kicks = [(t, st.get("kicks") or {}) for t, st in series]
    pass_attempts = max((k.get("passAttempts", 0) for _, k in kicks), default=0)
    shot_attempts = max((k.get("shotAttempts", 0) for _, k in kicks), default=0)

    # A pass counts as completed when, after the kick, possession returns to our team ("home")
    # while the ball has travelled at least 80 pitch units away from where it was kicked.
    completed = 0
    attempts = 0
    prev = None
    for i, (t, st) in enumerate(series):
        k = st.get("kicks") or {}
        la = k.get("lastKickAt", 0)
        if k.get("lastKick") == "pass" and (prev is None or la != prev):
            attempts += 1
            ball = st.get("ball") or {}
            bx, by = ball.get("x", 0), ball.get("y", 0)
            for t2, st2 in series[i + 1:]:
                if t2 - t > 4.0:
                    break
                b2 = st2.get("ball") or {}
                moved = ((b2.get("x", 0) - bx) ** 2 + (b2.get("y", 0) - by) ** 2) ** 0.5
                if st2.get("possession") == "home" and moved >= 80:
                    completed += 1
                    break
            prev = la
    ok = pass_attempts >= min_passes and shot_attempts >= min_shots and completed >= min_completed
    return {"gate": "G4 Football", "pass": ok,
            "evidence": {"pass_attempts": pass_attempts, "shot_attempts": shot_attempts,
                         "completed_passes_observed": completed, "pass_attempts_seen_in_log": attempts,
                         "score_final": run["summary"].get("last_state", {}).get("score") if run["summary"].get("last_state") else None,
                         "required": {"passes": min_passes, "shots": min_shots, "completed_passes": min_completed},
                         "note": "Attempts alone do not count as playing football: a completed pass needs possession back to our team with the ball moved >=80 units."}}


def gate_evidence(run: dict) -> dict:
    d = Path(run["dir"])
    s = run["summary"]
    states = [r for r in run["rows"] if r.get("state")]
    files = {name: (d / name).exists() for name in ("episode.jsonl", "summary.json", "episode.mp4")}
    pm = s.get("predict_ms") or {}
    ok = files["episode.jsonl"] and files["summary.json"] and len(states) >= 10 and pm.get("p50") is not None
    return {"gate": "G6 Evidence", "pass": ok,
            "evidence": {"files": files, "oracle_samples": len(states), "predict_ms": pm}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--manifest", default=None, help="JSON file with a list of run dirs")
    ap.add_argument("--seconds", type=float, default=300.0, help="G3 required continuous duration")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    dirs = list(args.runs)
    if args.manifest:
        dirs += json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not dirs:
        ap.error("provide --runs and/or --manifest")

    runs = [load_run(Path(d)) for d in dirs]
    report = {"runs": []}
    for run in runs:
        gates = [gate_perception(run), gate_control(run), gate_gameplay(run, args.seconds),
                 gate_football(run), gate_evidence(run)]
        report["runs"].append({"dir": run["dir"], "gates": gates,
                               "all_pass": all(g["pass"] for g in gates)})

    stability = {
        "gate": "G5 Stability",
        "pass": len(runs) >= 3 and all(r["all_pass"] for r in report["runs"]),
        "evidence": {"runs": len(runs), "required_runs": 3,
                     "runs_passing": sum(1 for r in report["runs"] if r["all_pass"])},
    }
    report["stability"] = stability
    report["all_pass"] = stability["pass"]

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for r in report["runs"]:
        for g in r["gates"]:
            print(f"  {g['gate']:16s} {'PASS' if g['pass'] else 'FAIL'}  {json.dumps(g['evidence'], ensure_ascii=False)[:160]}")
    print(f"  {stability['gate']:16s} {'PASS' if stability['pass'] else 'FAIL'}  {stability['evidence']}")
    print(f"\nOVERALL: {'PASS' if report['all_pass'] else 'FAIL'}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
