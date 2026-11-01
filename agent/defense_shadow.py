"""Shadow-validate DefenseController over recorded radar.jsonl sessions (job kb5).

Pure stdlib, read-only on the run dirs. Replays every radar row through
DefenseController.decide() as one gated frame:

    decide(blobs, press_history=[], t, gate_on_pitch=True, ball=pick_ball(blobs))

press_history is left EMPTY on purpose: radar.jsonl has no button telemetry, so the
anti-stuck silence check is always satisfied and every far-ball switch surfaces with
reason "stuck". The DEFEND-vs-STUCK split is therefore NOT meaningful offline -- what
this validates is trigger geometry, cooldown spacing (>= cooldown_s between switches)
and the rate cap (<= max_switch_per_min). Rows with ok=False are treated like the live
loop treats a missing radar (empty blobs, ball=None).

ng_run1 predates the cls field; its blobs are re-classified here with a stdlib port of
radar.classify_blob_rgb (whole-component means classify the same except the '+' marker
and the weakest red dots, per radar.py's docstring -- expect partial marker recall).

    .venv/Scripts/python.exe agent/defense_shadow.py
      -> out/fc/analysis/defense_shadow_kb5.json + .md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

try:
    from agent.defense_controller import DefenseConfig, DefenseController
except ImportError:
    from defense_controller import DefenseConfig, DefenseController

DEFAULT_RUNS = ["run_20261101_p0a", "run_20261101_live", "ng_run1"]
DEFAULT_OUT = "out/fc/analysis/defense_shadow_kb5"


def classify_blob_rgb(r: float, g: float, b: float) -> str:
    """Stdlib port of agent/radar.py:classify_blob_rgb (keep the rules identical)."""
    r, g, b = float(r), float(g), float(b)
    mx, mn = max(r, g, b), min(r, g, b)
    if min(r, g) - b >= 35 and min(r, g) >= 120 and r >= g:
        return "marker"
    if r - max(g, b) >= 18 or (r - max(g, b) >= -4 and mx < 150):
        return "opp"
    if b - max(r, g) >= 18:
        return "own"
    if mn >= 95:
        return "own"
    if mx < 95 and g - max(r, b) <= 15:
        return "own"
    return "other"


def pick_ball(blobs: list) -> dict | None:
    """Stdlib port of agent/radar.py:pick_ball (statistics.median == np.median here)."""
    light = [bl for bl in blobs if bl.get("cls") == "own"]
    big = [bl["area"] for bl in light if bl.get("area", 0) >= 8]
    if len(light) < 4 or not big:
        return None
    med = float(statistics.median(big))
    cands = [bl for bl in light
             if 6 <= bl["area"] <= 0.7 * med and min(bl["r"], bl["g"], bl["b"]) >= 95]
    return min(cands, key=lambda bl: (bl["area"], bl["x"], bl["y"])) if cands else None


def replay(jsonl_path: Path, cfg: DefenseConfig) -> dict:
    ctl = DefenseController(cfg)
    rows = 0
    n_ok = n_ball = n_marker = n_reclassified = 0
    switch_ts: list[float] = []
    switch_dists: list[float] = []
    reasons: Counter = Counter()
    t_first = t_last = None

    with jsonl_path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows += 1
            t = float(row.get("t", rows))
            t_first = t if t_first is None else t_first
            t_last = t
            ok = bool(row.get("ok"))
            blobs = row.get("blobs") or []
            if ok:
                n_ok += 1
                fixed = []
                for b in blobs:
                    b = dict(b)
                    if b.get("cls") is None:
                        b["cls"] = classify_blob_rgb(b.get("r", 0), b.get("g", 0), b.get("b", 0))
                        n_reclassified += 1
                    fixed.append(b)
                blobs = fixed
                ball = pick_ball(blobs)
            else:
                blobs, ball = [], None
            if ball is not None:
                n_ball += 1
            if any(b.get("cls") == "marker" for b in blobs):
                n_marker += 1

            dec = ctl.decide(blobs, [], t, True, ball=ball)
            reasons[dec["reason"]] += 1
            if dec["action"] == "switch":
                switch_ts.append(t)
                if dec["dist"] is not None:
                    switch_dists.append(dec["dist"])

    dur_min = max((t_last - t_first) / 60.0, 1e-9) if rows else 0.0
    gaps = [round(b - a, 4) for a, b in zip(switch_ts, switch_ts[1:])]
    # max switches inside any sliding 60 s window (inclusive upper edge)
    max_per_min = 0
    for i, t in enumerate(switch_ts):
        c = sum(1 for u in switch_ts[i:] if u - t <= cfg.window_s)
        max_per_min = max(max_per_min, c)

    min_gap = min(gaps) if gaps else None
    cooldown_ok = (min_gap is None) or (min_gap >= cfg.cooldown_s - 1e-6)
    verdict = "OK" if (cooldown_ok and max_per_min <= cfg.max_switch_per_min) else "NEEDS_WORK"
    return {
        "run": jsonl_path.parent.name,
        "frames": rows,
        "radar_ok": n_ok,
        "radar_ok_rate": round(n_ok / rows, 4) if rows else None,
        "ball_present": n_ball,
        "ball_present_rate": round(n_ball / rows, 4) if rows else None,
        "marker_present": n_marker,
        "marker_present_rate": round(n_marker / rows, 4) if rows else None,
        "duration_s": round((t_last - t_first), 1) if rows else 0.0,
        "switches": len(switch_ts),
        "switch_per_min": round(len(switch_ts) / dur_min, 2) if rows else 0.0,
        "stuck_switches": reasons.get("stuck", 0),
        "far_from_ball_switches": reasons.get("far_from_ball", 0),
        "blocked_cooldown": reasons.get("cooldown", 0),
        "blocked_rate_limit": reasons.get("rate_limit", 0),
        "no_marker": reasons.get("no_marker", 0),
        "no_ball": reasons.get("no_ball", 0),
        "close": reasons.get("close", 0),
        "avg_dist_at_switch": round(sum(switch_dists) / len(switch_dists), 4) if switch_dists else None,
        "min_dist_at_switch": round(min(switch_dists), 4) if switch_dists else None,
        "max_switch_per_min": max_per_min,
        "min_switch_gap_s": min_gap,
        "reclassified_blobs": n_reclassified,
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS,
                    help="run dir names under out/fc/ (or absolute radar.jsonl paths)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output path without extension")
    args = ap.parse_args()

    cfg = DefenseConfig()
    results = []
    for name in args.runs:
        p = Path(name)
        path = p if p.suffix == ".jsonl" else (REPO / "out" / "fc" / name / "radar.jsonl")
        if not path.exists():
            print(f"[shadow] SKIP {name}: {path} not found")
            continue
        res = replay(path, cfg)
        results.append(res)
        print(f"[shadow] {res['run']}: frames={res['frames']} ok={res['radar_ok_rate']} "
              f"marker={res['marker_present_rate']} ball={res['ball_present_rate']} "
              f"switches={res['switches']} ({res['switch_per_min']}/min) "
              f"min_gap={res['min_switch_gap_s']}s max/min={res['max_switch_per_min']} "
              f"-> {res['verdict']}")

    out_json = Path(args.out + ".json")
    out_md = Path(args.out + ".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cycle": "kb5_defense", "config": cfg.__dict__,
               "note": "press_history is empty (no button telemetry in radar.jsonl): the "
                       "silence check always holds, so far-ball switches surface as 'stuck'. "
                       "Validated: trigger geometry, cooldown spacing, rate cap.",
               "results": results}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    hdr = ("| run | frames | radar ok | ball | marker | switches | sw/min | stuck | "
           "avg dist@sw | min dist@sw | max sw/min | min gap s | verdict |")
    sep = "|" + "---|" * 13
    lines = ["# defense_shadow kb5 -- DefenseController replay on recorded radar.jsonl", "",
             f"config: {cfg.__dict__}", "",
             "press_history left empty (radar.jsonl has no buttons) -> silence always holds,",
             "so every far-ball switch reports reason 'stuck'. Validated: geometry, cooldown,",
             "rate cap. ng_run1 blobs carry no cls -> re-classified via classify_blob_rgb port",
             f"({sum(r['reclassified_blobs'] for r in results)} blobs).", "",
             hdr, sep]
    for r in results:
        def pct(k):
            return "-" if r[k] is None else f"{100 * r[k]:.1f}%"
        lines.append(
            f"| {r['run']} | {r['frames']} | {pct('radar_ok_rate')} | {pct('ball_present_rate')} "
            f"| {pct('marker_present_rate')} | {r['switches']} | {r['switch_per_min']} "
            f"| {r['stuck_switches']} | {r['avg_dist_at_switch']} | {r['min_dist_at_switch']} "
            f"| {r['max_switch_per_min']} | {r['min_switch_gap_s']} | {r['verdict']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[shadow] wrote {out_json} + {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
