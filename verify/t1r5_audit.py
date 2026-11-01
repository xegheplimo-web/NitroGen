#!/usr/bin/env python
"""Independent audit of T1-r5 (moving-ball defense gate) campaign results.

Re-derives every verdict number from raw artifacts (records.jsonl) without
trusting the orchestrator's report.json. Read-only on all evidence; writes
nothing except via caller-redirected stdout.

Usage:
    E:/NitroGen-main/.venv/Scripts/python.exe verify/t1r5_audit.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO_WORKTREE = Path("E:/NitroGen-main-worktrees/T-101")
REPO_MAIN = Path("E:/NitroGen-main")
FC = REPO_MAIN / "out" / "fc"
R5 = FC / "t1r5_live_defense_moving_ball_v2"
R3 = FC / "t1r3_live_defense_hold200"
R4 = FC / "t1r4_live_defense_danger_zone"

JUMP_THRESH = 0.25
MIN_BALL_VELOCITY = 0.05
BALL_ZONE_X_MAX = 0.35
MIN_N_WINDOW = 3   # D-38: window_median fail-closed floor
MIN_N_GATE = 5     # D-37: defense_context ball_x_range floor


def load_records(path: Path):
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# --- independent re-implementation of the gate/evaluator semantics -----------

def recompute_l3(rec):
    """Re-derive evaluable/responded/jump from the stored window medians.

    The record stores marker_before/after1/after2 medians + n. A window is
    usable when present; evaluable requires before AND (after1 OR after2);
    jump = max distance over the present after-windows; responded = jump > thresh.
    This deliberately mirrors (and independently re-checks) l3_evaluate().
    """
    l3 = rec.get("l3") or {}
    before = l3.get("marker_before")
    after1 = l3.get("marker_after1")
    after2 = l3.get("marker_after2")
    thresh = l3.get("thresh", JUMP_THRESH)
    if before is None or (after1 is None and after2 is None):
        return {"evaluable": False, "responded": None, "jump": None,
                "windows": [w for w in (before, after1, after2) if w is not None]}
    dists = []
    for w in (after1, after2):
        if w is not None:
            dists.append(math.hypot(before["x"] - w["x"], before["y"] - w["y"]))
    jump = max(dists)
    return {"evaluable": True, "responded": jump > thresh, "jump": round(jump, 4),
            "windows": [w for w in (before, after1, after2) if w is not None]}


def audit_run(out_dir: Path, name: str):
    recs = load_records(out_dir / "records.jsonl")
    if recs is None:
        return {"name": name, "missing": True}
    presses = [r for r in recs if r.get("kind") == "press"]
    controls = [r for r in recs if r.get("kind") == "control"]
    skipped = [r for r in presses if r.get("skipped")]
    fired = [r for r in presses if not r.get("skipped")]

    # gate conformance (D-37): fired presses must have defense_context.n >= 5
    # and ball_x_range >= min_ball_velocity (0.05).
    gate_viol_n = []
    gate_viol_range = []
    for r in fired:
        ctx = r.get("defense_context") or {}
        n = ctx.get("n")
        bxr = ctx.get("ball_x_range")
        if n is None or n < MIN_N_GATE:
            gate_viol_n.append((r.get("i"), n))
        if bxr is None or bxr < MIN_BALL_VELOCITY:
            gate_viol_range.append((r.get("i"), bxr))

    # D-38: every evaluable trial must have all PRESENT l3 windows with n >= 3
    d38_viol = []
    for r in recs:
        l3 = rec_l3 = recompute_l3(r)
        if not rec_l3["evaluable"]:
            continue
        for w in rec_l3["windows"]:
            if w.get("n", 0) < MIN_N_WINDOW:
                d38_viol.append((r.get("i"), w))

    # press rates (exclude contaminated)
    ev_press = [r for r in fired if recompute_l3(r)["evaluable"]
                and r.get("contaminated") is not True]
    resp_press = [r for r in ev_press if recompute_l3(r)["responded"]]
    ev_ctrl = [r for r in controls if recompute_l3(r)["evaluable"]
               and r.get("contaminated") is not True]
    resp_ctrl = [r for r in ev_ctrl if recompute_l3(r)["responded"]]

    press_rate = (len(resp_press) / len(ev_press)) if ev_press else None
    ctrl_rate = (len(resp_ctrl) / len(ev_ctrl)) if ev_ctrl else None
    delta = (press_rate - ctrl_rate
             if press_rate is not None and ctrl_rate is not None else None)

    per_hold = {}
    for r in fired:
        k = str(r.get("hold_ms"))
        d = per_hold.setdefault(k, {"n": 0, "evaluable": 0, "responded": 0})
        d["n"] += 1
        rl3 = recompute_l3(r)
        if rl3["evaluable"] and r.get("contaminated") is not True:
            d["evaluable"] += 1
            d["responded"] += 1 if rl3["responded"] else 0
    for d in per_hold.values():
        d["rate"] = round(d["responded"] / d["evaluable"], 4) if d["evaluable"] else None

    skips = Counter(r.get("skip_reason") or "unknown" for r in skipped)
    contaminated = [r for r in recs if r.get("contaminated") is True]

    # non-evaluable fired presses: why?
    non_eval_reasons = []
    for r in fired:
        rl3 = recompute_l3(r)
        if not rl3["evaluable"] and r.get("contaminated") is not True:
            l3 = r.get("l3") or {}
            non_eval_reasons.append({
                "i": r.get("i"),
                "stored_evaluable": (l3 or {}).get("evaluable"),
                "marker_before": (l3 or {}).get("marker_before"),
                "marker_after1": (l3 or {}).get("marker_after1"),
                "marker_after2": (l3 or {}).get("marker_after2"),
            })

    # top-5 press trials by jump (for PNG spot-check)
    top5 = sorted(
        [(r.get("i"), recompute_l3(r)["jump"]) for r in fired],
        key=lambda t: -(t[1] if t[1] is not None else -1))[:5]

    # compare vs the run's own report.json summary (if any)
    report_summary = None
    rep_path = out_dir / "report.json"
    if rep_path.exists():
        try:
            report_summary = json.loads(rep_path.read_text(encoding="utf-8")).get("summary")
        except Exception as exc:
            report_summary = {"_error": repr(exc)}

    return {
        "name": name,
        "n_records": len(recs),
        "n_press": len(presses),
        "n_fired": len(fired),
        "n_skipped": len(skipped),
        "skips_by_reason": dict(skips),
        "n_control": len(controls),
        "n_contaminated": len(contaminated),
        "press_evaluable": len(ev_press),
        "press_responded": len(resp_press),
        "press_rate": press_rate,
        "control_evaluable": len(ev_ctrl),
        "control_responded": len(resp_ctrl),
        "control_rate": ctrl_rate,
        "delta": delta,
        "per_hold": per_hold,
        "d37_violations": {"n_lt_5": gate_viol_n, "range_lt_0.05": gate_viol_range},
        "d38_violations": d38_viol,
        "non_evaluable_fired": non_eval_reasons,
        "top5_jump_press": top5,
        "report_summary": report_summary,
    }


def cmp_summary(recomputed, report_summary):
    """Diff every numeric field the campaign summary exposes."""
    if report_summary is None:
        return ["report.json missing/unreadable"]
    diffs = []
    pairs = [
        ("verdict", None),  # handled separately below
    ]
    numeric = [
        ("press_trials", "n_fired"),
        ("control_trials", "n_control"),
        ("evaluable_press", "press_evaluable"),
        ("responded", "press_responded"),
        ("response_rate", "press_rate"),
        ("evaluable_control", "control_evaluable"),
        ("control_responded", "control_responded"),
        ("control_rate", "control_rate"),
        ("skipped_trials", "n_skipped"),
        ("contaminated_trials", "n_contaminated"),
    ]
    for rkey, ckey in numeric:
        rv = report_summary.get(rkey)
        cv = recomputed[ckey]
        if rv is None and cv is None:
            continue
        if isinstance(rv, float) or isinstance(cv, float):
            if rv is None or cv is None or abs(rv - cv) > 5e-5:
                diffs.append({"field": rkey, "orchestrator": rv, "recomputed": cv})
        elif rv != cv:
            diffs.append({"field": rkey, "orchestrator": rv, "recomputed": cv})
    # delta is not in the summary schema, computed here
    return diffs, report_summary.get("verdict")


def png_spotcheck():
    """Pixel-level before/after radar-crop comparison for the 5 highest-jump
    press trials (PNG spot-check evidence). Deterministic: thresholded pixel
    diff clustering + brightest-symbol scan, cross-checked against the stored
    radar medians."""
    from PIL import Image
    import numpy as np

    recs = {r["i"]: r for r in load_records(R5 / "records.jsonl")}
    trials = sorted(
        ((r["i"], (recompute_l3(r) or {}).get("jump") or -1) for r in recs.values()
         if r.get("kind") == "press" and not r.get("skipped")),
        key=lambda t: -t[1])[:5]

    def grid_cluster(mask, cell):
        ys, xs = np.nonzero(mask)
        g = {}
        for y, x in zip(ys, xs):
            g.setdefault((y // cell, x // cell), 0)
            g[(y // cell, x // cell)] += 1
        return sorted(g.items(), key=lambda kv: -kv[1])[:6]

    def brightest(img, cell=8, w=0, h=0):
        hits = grid_cluster((img.sum(axis=2) > 600) & (img.max(axis=2) > 220), cell)
        return [(round((kx * cell + cell / 2) / w * 100, 1),
                 round((ky * cell + cell / 2) / h * 100, 1), int(v))
                for (ky, kx), v in hits]

    for i, jump in trials:
        r = recs[i]
        l3 = r["l3"]
        b = np.asarray(Image.open(R5 / f"t{i:03d}_press_200_before.png").convert("RGB")).astype(int)
        a = np.asarray(Image.open(R5 / f"t{i:03d}_press_200_after.png").convert("RGB")).astype(int)
        h, w, _ = b.shape
        clusters = grid_cluster(np.abs(b - a).sum(axis=2) > 60, 16)
        top = [(round((k[1] * 16 + 8) / w * 100, 1), round((k[0] * 16 + 8) / h * 100, 1), v)
               for k, v in clusters]
        print(f"t{i:03d} jump={jump} j1={l3['jump1']} j2={l3['jump2']} resp={l3['responded']}")
        print(f"  stored before={l3['marker_before']} after1={l3['marker_after1']} after2={l3['marker_after2']}")
        print(f"  top change clusters (x%, y%, px): {top}")
        print(f"  brightest before: {brightest(b, w=w, h=h)}")
        print(f"  brightest after:  {brightest(a, w=w, h=h)}")


def main():
    if "--png" in sys.argv:
        png_spotcheck()
        return
    out = {}
    for path, name in ((R5, "t1r5"), (R3, "t1r3"), (R4, "t1r4")):
        out[name] = audit_run(path, name)
    r5 = out["t1r5"]
    diffs, verdict = cmp_summary(r5, r5.get("report_summary"))
    out["verdict_comparison"] = {
        "report_verdict": verdict,
        "recomputed_verdict_hint": {
            "press_rate": r5["press_rate"], "control_rate": r5["control_rate"],
            "delta": r5["delta"]},
        "numeric_discrepancies": diffs,
    }
    # cross-run deltas
    runs = {}
    for name in ("t1r3", "t1r4", "t1r5"):
        a = out[name]
        if a.get("missing"):
            runs[name] = "records.jsonl missing"
        else:
            runs[name] = {
                "press_rate": a["press_rate"], "control_rate": a["control_rate"],
                "delta": a["delta"], "n_press_evaluable": a["press_evaluable"],
                "n_control_evaluable": a["control_evaluable"],
            }
    out["cross_run"] = runs
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
