"""Per-phase button-rate stats for FC pad runs (job fcp0 / T2, analytics-only).

SOUTH means two different things depending on match phase -- short pass in attack,
press/contain in defense -- so a single spam threshold for both contexts is wrong
(spec FC-P0). This script joins a run's episode.jsonl (buttons per recorded frame)
with radar.jsonl (blob geometry per frame) and reports SOUTH/EAST/RIGHT_TRIGGER
rates split by an inferred ATTACK/DEFENSE/UNKNOWN phase.

Phase inference heuristic (documented assumptions -- this is geometry, not truth):
  * own goal side per frame = the goal mouth (x=0 or x=1, y=0.5) nearest to any
    own blob. The keeper pins an own dot near our goal all match, so the closer
    side is the defended goal.
  * ATTACK  = ball candidate on the half we attack (ball.x>0.5 if own goal left)
    DEFENSE = ball on our own half
    UNKNOWN = radar not ok / no ball candidate / no own blob (menu, kickoff cam,
    radar dropout). Counted separately, never folded into a phase.
  * ball candidate = stdlib port of agent/radar.py:pick_ball (smallest bright
    'own'-cls blob in the player-size band; heuristic -- same caveat as radar.py:
    it is a candidate, not guaranteed the ball).

presses/min uses RISING EDGES (off->on transitions), not frames-with-button, so a
held button is not inflated into fake presses. Rows separated by a logging gap
count at most one edge each (a hold across a gap reads as one press).

Spam-threshold proposal: duty_spam/ppm_spam = 1.5x the observed p95 of rolling 5 s
window duty / presses-per-min for that phase+button, rounded UP to a step
(0.05 / 5). This is bot-derived data, not a human reference -- it answers "what
does anomalous-for-this-bot look like per phase"; calibration vs human demo is a
later job. Proposals are emitted as numbers in the .md only (spec: never
hardcode into the controller).

    .venv/Scripts/python.exe agent/phase_button_stats.py \
        --runs out/fc/pad_run_s3_dc1 out/fc/pad_run_kb2v1_8
      -> out/fc/analysis/phase_button_stats_<ts>.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[1]

PHASES = ("ATTACK", "DEFENSE", "UNKNOWN")
TAP_BUTTONS = ("SOUTH", "EAST", "WEST", "NORTH", "LEFT_SHOULDER", "RIGHT_SHOULDER")
TRIGGER_FIELD = {"LEFT_TRIGGER": "lt", "RIGHT_TRIGGER": "rt"}
ALL_BUTTONS = TAP_BUTTONS + tuple(TRIGGER_FIELD)
WIN_S = 5.0            # rolling window for p95 duty/ppm
GAP_S = 2.0            # episode rows farther apart = a logging gap (window break)


def pick_ball(blobs):
    """Stdlib port of agent/radar.py:pick_ball -- smallest bright 'own'-cls blob
    inside the player-size band. Keep identical rules to radar.py."""
    light = [bl for bl in blobs if bl.get("cls") == "own"]
    big = [bl["area"] for bl in light if bl["area"] >= 8]
    if len(light) < 4 or not big:
        return None
    med = median(big)
    cands = [bl for bl in light
             if 6 <= bl["area"] <= 0.7 * med and min(bl["r"], bl["g"], bl["b"]) >= 95]
    return min(cands, key=lambda bl: (bl["area"], bl["x"], bl["y"])) if cands else None


def own_goal_side(own_blobs):
    """'left'|'right'|None: which goal mouth has the nearest own blob (the keeper)."""
    if not own_blobs:
        return None
    d_left = min(math.hypot(b["x"] - 0.0, b["y"] - 0.5) for b in own_blobs)
    d_right = min(math.hypot(b["x"] - 1.0, b["y"] - 0.5) for b in own_blobs)
    return "left" if d_left <= d_right else "right"


def phase_of(ball, goal_side):
    """ATTACK when the ball sits on the half we attack, DEFENSE on ours."""
    if ball is None or goal_side is None:
        return "UNKNOWN"
    attacking_right = goal_side == "left"
    on_attack_half = ball["x"] > 0.5 if attacking_right else ball["x"] < 0.5
    return "ATTACK" if on_attack_half else "DEFENSE"


def _pressed(row, name):
    if name in TRIGGER_FIELD:
        return row.get(TRIGGER_FIELD[name], 0) > 0
    return name in (row.get("buttons") or [])


def count_edges(rows, name):
    """Rising edges of `name` over episode rows (a held button = 1 press)."""
    edges = 0
    prev = False
    for r in rows:
        p = _pressed(r, name)
        if p and not prev:
            edges += 1
        prev = p
    return edges


def _p95(vals):
    if not vals:
        return None
    v = sorted(vals)
    return v[min(len(v) - 1, int(0.95 * (len(v) - 1) + 0.5))]


def analyze_rows(ep_rows, radar_rows):
    """Core: episode rows + radar rows -> per-phase button stats.

    Rows join on 'i'. radar rows need "ok" + "blobs" (ball derived via pick_ball
    port). ep rows need "t", "buttons", "lt", "rt".
    """
    radar_by_i = {r.get("i"): r for r in radar_rows}
    per_phase = {p: {"frames": 0, "seconds": 0.0,
                     "buttons": {b: {"pressed_rows": []} for b in ALL_BUTTONS}}
                 for p in PHASES}
    side_count = {"left": 0, "right": 0, "none": 0}
    seq = []  # (t, phase, {btn: pressed}) for window stats + phase seconds
    prev_t = prev_phase = None
    t_first = t_last = None

    for er in ep_rows:
        i, t = er.get("i"), float(er.get("t", 0.0))
        rr = radar_by_i.get(i)
        if rr is None or not rr.get("ok"):
            phase, side = "UNKNOWN", None
        else:
            own = [b for b in rr["blobs"] if b.get("cls") == "own"]
            side = own_goal_side(own)
            ball = rr.get("ball") or pick_ball(rr["blobs"])
            phase = phase_of(ball, side)
        side_count[side or "none"] += 1
        if t_first is None:
            t_first = t
        t_last = t
        if prev_phase is not None and prev_t is not None:
            # each recorded frame owns the time until the next one (capped so a
            # logging gap can't inflate a phase's seconds) -- counting only
            # same-phase runs would undercount flickery phases and inflate ppm.
            per_phase[prev_phase]["seconds"] += min(t - prev_t, GAP_S)
        per_phase[phase]["frames"] += 1
        pressed = {b: _pressed(er, b) for b in ALL_BUTTONS}
        seq.append((t, phase, pressed))
        prev_t, prev_phase = t, phase

    # edges per phase (edges attributed to the phase of the frame they land on)
    edge_times = {b: [] for b in ALL_BUTTONS}
    prev_p = {b: False for b in ALL_BUTTONS}
    for t, phase, pressed in seq:
        for b in ALL_BUTTONS:
            if pressed[b] and not prev_p[b]:
                edge_times[b].append((t, phase))
            prev_p[b] = pressed[b]

    # rolling WIN_S windows (break at gaps) -> per-phase duty/ppm p95
    for p in PHASES:
        idx = [k for k, (t, ph, _pr) in enumerate(seq) if ph == p]
        for b in ALL_BUTTONS:
            d = per_phase[p]["buttons"][b]
            d["frames_pressed"] = sum(1 for k in idx if seq[k][2][b])
            d["edges"] = sum(1 for _t, ph in edge_times[b] if ph == p)
            sec = per_phase[p]["seconds"]
            d["duty"] = round(d["frames_pressed"] / per_phase[p]["frames"], 4) \
                if per_phase[p]["frames"] else None
            d["presses_per_min"] = round(60.0 * d["edges"] / sec, 2) if sec > 0 else None
            wins_d, wins_r = [], []
            for k in idx:
                t0 = seq[k][0]
                j = k
                n = pr = 0
                while j < len(seq) and seq[j][0] - t0 <= WIN_S and (
                        j == k or seq[j][0] - seq[j - 1][0] <= GAP_S):
                    if seq[j][1] == p:
                        n += 1
                        pr += 1 if seq[j][2][b] else 0
                    j += 1
                if n >= 3:
                    wins_d.append(pr / n)
                    wins_r.append(60.0 * sum(1 for et, eph in edge_times[b]
                                             if eph == p and t0 <= et <= t0 + WIN_S) / WIN_S)
            d["duty_p95_win"] = round(_p95(wins_d), 4) if wins_d else None
            d["ppm_p95_win"] = round(_p95(wins_r), 2) if wins_r else None
            d.pop("pressed_rows", None)

    return {"frames": len(ep_rows),
            "duration_s": round((t_last - t_first), 1) if t_first is not None else 0.0,
            "own_goal": side_count, "phases": per_phase}


def _rup(x, step):
    return math.ceil(x / step - 1e-9) * step


def propose(stats):
    """Phase+button -> suggested spam thresholds (numbers only; see module doc)."""
    out = {}
    for p in PHASES:
        ph = (stats or {}).get("phases", {}).get(p)
        if not ph or not ph.get("frames"):
            continue
        out[p] = {}
        for b in ALL_BUTTONS:
            d = ph["buttons"].get(b) or {}
            d95 = d.get("duty_p95_win") or (d.get("duty") or 0.0)
            r95 = d.get("ppm_p95_win") or (d.get("presses_per_min") or 0.0)
            out[p][b] = {
                "duty_spam": round(min(1.0, _rup(max(0.15, 1.5 * d95), 0.05)), 2),
                "ppm_spam": round(max(6.0, _rup(1.5 * r95, 5.0)), 1),
            }
    return out


def _iter_jsonl(path):
    p = Path(path)
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def analyze_run(run_dir, lines_ep=None, lines_radar=None, lines_phase=None):
    """IO wrapper. _lines-style hooks: pass parsed-row iterables to skip disk
    (unit tests). Returns {"run","ok","stats","propose","phase_log"}."""
    run_dir = Path(run_dir)
    name = run_dir.name
    ep = lines_ep if lines_ep is not None else _iter_jsonl(run_dir / "episode.jsonl")
    rd = lines_radar if lines_radar is not None else _iter_jsonl(run_dir / "radar.jsonl")
    pl = lines_phase if lines_phase is not None else _iter_jsonl(
        run_dir / "phases" / "phase_log.jsonl")
    if ep is None:
        return {"run": name, "ok": False, "reason": "no episode.jsonl"}
    if rd is None:
        return {"run": name, "ok": False,
                "reason": "no radar.jsonl -- phase cannot be inferred (skipped per spec)"}
    stats = analyze_rows(ep, rd)
    presses = sum(1 for r in (pl or []) if r.get("action") == "press")
    return {"run": name, "ok": True, "stats": stats, "propose": propose(stats),
            "phase_log": {"rows": len(pl or []), "presses": presses,
                          "note": "phase_log rows carry OCR tick 'n', not episode 't' "
                                  "-- context only, not time-aligned to frames"}}


def render_md(results, generated=None):
    """Markdown report: assumptions, per-run phase table, threshold proposals."""
    gen = generated or time.strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# phase_button_stats -- per-phase button rates (FC-P0 T2)", "",
             f"generated: {gen}", "",
             "## heuristic assumptions (geometry, not ground truth)", "",
             "- own goal side = goal mouth (x=0|x=1, y=0.5) nearest an own blob",
             "  (the keeper pins an own dot near our goal all match).",
             "- ATTACK = ball candidate on the half we attack; DEFENSE = own half;",
             "  UNKNOWN = radar !ok / no ball / no own blob (menus, kickoff, dropout).",
             "- ball = stdlib port of radar.pick_ball -- a *candidate*, not verified ball.",
             "- presses/min counts rising edges (a hold is one press); duty = frames",
             "  pressed / frames in phase. Rates are bot behaviour, NOT a human",
             "  reference -- threshold proposals are illustrative until a human demo",
             "  baseline exists.", ""]
    for res in results:
        lines.append(f"## run `{res['run']}`")
        if not res.get("ok"):
            lines.append(f"- SKIPPED: {res.get('reason')}\n")
            continue
        st, prop = res["stats"], res["propose"]
        og = st["own_goal"]
        lines += [f"- frames: {st['frames']}  duration: {st['duration_s']}s  "
                  f"own-goal votes: left={og['left']} right={og['right']} none={og['none']}",
                  f"- phase_log: {res['phase_log']['rows']} rows, "
                  f"{res['phase_log']['presses']} presses -- {res['phase_log']['note']}", "",
                  "| phase | frames | seconds | SOUTH duty | SOUTH ppm | EAST duty | "
                  "EAST ppm | RT duty | RT ppm |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for p in PHASES:
            ph = st["phases"].get(p)
            if not ph or not ph.get("frames"):
                continue
            b = ph["buttons"]
            def _fmt(btn, key):
                v = b[btn].get(key)
                return "-" if v is None else v
            lines.append(f"| {p} | {ph['frames']} | {round(ph['seconds'],1)} "
                         f"| {_fmt('SOUTH','duty')} | {_fmt('SOUTH','presses_per_min')} "
                         f"| {_fmt('EAST','duty')} | {_fmt('EAST','presses_per_min')} "
                         f"| {_fmt('RIGHT_TRIGGER','duty')} "
                         f"| {_fmt('RIGHT_TRIGGER','presses_per_min')} |")
        lines += ["", "### proposed spam thresholds (1.5x observed p95 of 5s windows, "
                  "rounded up; numbers only -- never hardcoded)", "",
                  "| phase | button | duty_spam | ppm_spam |", "|---|---|---|---|"]
        for p, btns in prop.items():
            for btn, row in btns.items():
                lines.append(f"| {p} | {btn} | {row['duty_spam']} | {row['ppm_spam']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+",
                    default=[str(REPO / "out/fc/pad_run_s3_dc1"),
                             str(REPO / "out/fc/pad_run_kb2v1_8")])
    ap.add_argument("--out", default=None,
                    help="default out/fc/analysis/phase_button_stats_<ts>.md")
    args = ap.parse_args()
    results = [analyze_run(d) for d in args.runs]
    md = render_md(results)
    out = Path(args.out or (REPO / "out" / "fc" / "analysis"
                            / f"phase_button_stats_{time.strftime('%Y%m%d_%H%M%S')}.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    for r in results:
        print(f"[pbs] {r['run']}: ok={r['ok']} {r.get('reason','')}", flush=True)
    print(f"[pbs] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
