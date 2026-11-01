"""Controlled ViGEm LEFT_SHOULDER (LB) actuator verification for FC Online (job fcp0 / T1).

Why: the human demos never pressed LB, the BC policy's LB head is dead, and the live
DefenseController run (pad_run_s3_dc1) issued 268 LB frames with 65+ switch decisions --
but nobody has yet proven the GAME executes the switch. The 72 marker-teleports seen in
that run sit near LB presses only ~29/72 (random). This harness separates three layers:

  L1 command_issued   the harness meant to press LB at t_cmd (timestamp + hold_ms logged)
  L2 vigem_submitted  vgamepad accepted the press+update calls (no exception)
  L3 game_response    the radar '+' marker (cls=="marker", the controlled-player cursor)
                      teleported after the press -- median-of-window displacement to kill
                      the marker-flicker noise floor (measured: consecutive-sample p99 =
                      0.70 radar-frac on pad_run_s3_dc1; a sprint tops ~0.11 frac/s).

Design (spec FC-P0 §T1):
  * REFUSES to run while any pad-driving bot loop is up (play_bc_pad / auto_train /
    overnight_fc / record_*). It exits rc=3 with a report; it never kills anything.
  * Waits for a real match: READY_NEED consecutive radar samples with marker+ball, up to
    --wait-match seconds. Never navigates menus. rc=2 on timeout.
  * 30 LB presses (10x 200/300/500 ms, interleaved round-robin) + 15 control
    observations (no press, same spacing) -> background auto-switch rate.
  * >=3 s between commands; radar sampled ~15 Hz continuously; 2 PNG radar crops per
    trial (~-1 s and ~+2 s) into the report dir.

Marker-jump threshold: JUMP_THRESH=0.25 radar fraction between the BEFORE median
(~t_cmd-0.8 s) and an AFTER median (+1 s / +2 s). Justification from pad_run_s3_dc1:
legit running displacement over ~1.5 s <= ~0.17 (8 m/s sprint on a ~105 m pitch axis)
plus detector jitter; real cursor rebinds jump much farther. The control group measures
this metric's false-positive rate on the same frames, which is why controls exist.

Pure-stdlib importable core (tests need no Windows/cv2/vgamepad): pick_marker,
window_median, l3_evaluate, build_schedule, _bot_processes, summarize, write_report.
All live parts are inside main().

    python agent/actuator_test.py --wait-match 600
    python agent/actuator_test.py --no-press --wait-match 120   # sampling pipeline only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# --- tunables (all stdlib) ---------------------------------------------------
JUMP_THRESH = 0.25          # median marker displacement => switch (see docstring)
MIN_SPACING_S = 3.0         # spec: >=3 s between LB commands
BEFORE_WIN = (-1.3, -0.3)   # median marker window before t_cmd
AFTER1_WIN = (0.7, 1.3)     # +1 s response window
AFTER2_WIN = (1.7, 2.3)     # +2 s response window
READY_NEED = 5              # consecutive valid (marker+ball) samples = "in match"
READY_DT_S = 0.4            # wait-match poll interval
PASS_MIN = 0.95             # spec gate: >=95% response on evaluable presses
BOT_PATTERNS = (            # pad-driving loops we must not share the pad with
    "play_bc_pad", "play_nitrogen_pad", "play_bc.py", "auto_train",
    "overnight_fc", "record_pad", "record_fc", "record_takeover",
)


# --- pure-stdlib analysis core ------------------------------------------------

def pick_marker(blobs, ball=None):
    """The '+' cursor blob; when several exist take the one nearest the ball
    (same convention as DefenseController so results are comparable)."""
    ms = [b for b in (blobs or []) if b.get("cls") == "marker"]
    if not ms:
        return None
    if ball is not None:
        bx, by = float(ball["x"]), float(ball["y"])
        return min(ms, key=lambda m: (float(m["x"]) - bx) ** 2 + (float(m["y"]) - by) ** 2)
    return ms[0]


def window_median(samples, t_cmd, win):
    """Median {x,y} of marker positions of samples whose t falls in t_cmd+win.

    Median-of-window is the flicker killer: a single mis-detected cursor (common,
    see module docstring) cannot move a median. Needs >=1 marked sample.
    """
    lo, hi = t_cmd + win[0], t_cmd + win[1]
    xs, ys = [], []
    for s in samples:
        m = s.get("marker")
        if m is not None and lo <= s["t"] <= hi:
            xs.append(float(m["x"]))
            ys.append(float(m["y"]))
    if not xs:
        return None
    xs.sort()
    ys.sort()
    n = len(xs)
    mid = n // 2
    med = lambda v: v[mid] if n % 2 else (v[mid - 1] + v[mid]) / 2.0
    return {"x": round(med(xs), 4), "y": round(med(ys), 4), "n": n}


def _dist(a, b):
    return round(math.hypot(a["x"] - b["x"], a["y"] - b["y"]), 4)


def l3_evaluate(samples, t_cmd, jump_thresh=JUMP_THRESH):
    """L3 game_response for one trial from the stored radar sample stream.

    samples: [{"t", "ok", "marker": {"x","y"}|None, "ball": ...}]
    Returns {"responded": True|False|None, "evaluable": bool, "jump": float|None,
             "jump1", "jump2", "marker_before", "marker_after1", "marker_after2"}.
    responded=None -> not enough marked samples to judge (excluded from the rate).
    """
    before = window_median(samples, t_cmd, BEFORE_WIN)
    after1 = window_median(samples, t_cmd, AFTER1_WIN)
    after2 = window_median(samples, t_cmd, AFTER2_WIN)
    out = {"responded": None, "evaluable": False, "jump": None, "jump1": None,
           "jump2": None, "marker_before": before, "marker_after1": after1,
           "marker_after2": after2, "thresh": jump_thresh}
    if before is None or (after1 is None and after2 is None):
        return out
    j1 = _dist(before, after1) if after1 is not None else None
    j2 = _dist(before, after2) if after2 is not None else None
    jump = max(j for j in (j1, j2) if j is not None)
    out.update(evaluable=True, jump=jump, jump1=j1, jump2=j2,
               responded=jump > jump_thresh)
    return out


def build_schedule(holds=(200, 300, 500), reps=10, n_controls=15):
    """Deterministic interleaved trial list: [{"kind":"press","hold_ms":h} ...]
    plus {"kind":"control"} entries spread evenly (a control after every
    len(presses)//n_controls presses). Hold times rotate round-robin so hold
    length is not confounded with match time."""
    presses = [{"kind": "press", "hold_ms": holds[i % len(holds)]}
               for i in range(reps * len(holds))]
    if n_controls <= 0:
        return presses
    step = max(1, len(presses) // n_controls)
    sched, left = [], n_controls
    for i, p in enumerate(presses, 1):
        sched.append(p)
        if left and i % step == 0 and len(sched) < len(presses) + n_controls:
            sched.append({"kind": "control", "hold_ms": None})
            left -= 1
    sched.extend({"kind": "control", "hold_ms": None} for _ in range(left))
    return sched


def _bot_processes(rows, self_pid=None, patterns=BOT_PATTERNS):
    """Filter a process table [{ProcessId, CommandLine|Name}] down to rows that
    look like a pad-driving bot loop. Excludes our own pid and the probe that
    produced the table (its cmdline literally contains the pattern strings)."""
    hits = []
    for r in rows:
        pid = r.get("ProcessId") or r.get("pid")
        cmd = (r.get("CommandLine") or r.get("Name") or "").lower()
        if self_pid is not None and pid == self_pid:
            continue
        if "get-ciminstance" in cmd or "where-object" in cmd:
            continue  # the scan command itself mentions the patterns verbatim
        if any(p in cmd for p in patterns):
            hits.append({"ProcessId": pid, "CommandLine": r.get("CommandLine") or r.get("Name")})
    return hits


def summarize(records, pass_min=PASS_MIN):
    """records -> verdict. Layer semantics:
      FAIL_L2    any press failed at the ViGEm submit layer -> pad/driver broken
      NO_L3_DATA no evaluable press trial (marker never seen around presses)
      FAIL_L3    press response rate <= control rate + 0.10 -> no effect over background
      PASS       press response rate >= pass_min on evaluable trials
      PARTIAL    measurable effect but below the gate
    """
    presses = [r for r in records if r.get("kind") == "press"]
    controls = [r for r in records if r.get("kind") == "control"]

    def _rate(rs):
        ev = [r for r in rs if (r.get("l3") or {}).get("evaluable")]
        if not ev:
            return None, 0, 0
        resp = sum(1 for r in ev if r["l3"]["responded"])
        return resp / len(ev), resp, len(ev)

    l2_fail = sum(1 for r in presses if r.get("l2_vigem_submitted") is False)
    l2_missing = sum(1 for r in presses if r.get("l2_vigem_submitted") is None)
    press_rate, n_resp, n_ev = _rate(presses)
    ctrl_rate, n_cresp, n_cev = _rate(controls)

    per_hold = {}
    for r in presses:
        k = str(r.get("hold_ms"))
        d = per_hold.setdefault(k, {"n": 0, "evaluable": 0, "responded": 0, "rate": None})
        d["n"] += 1
        if (r.get("l3") or {}).get("evaluable"):
            d["evaluable"] += 1
            d["responded"] += 1 if r["l3"]["responded"] else 0
    for d in per_hold.values():
        d["rate"] = round(d["responded"] / d["evaluable"], 4) if d["evaluable"] else None

    best = None
    for k, d in per_hold.items():
        if d["rate"] is not None and d["rate"] >= pass_min and k.isdigit():
            best = int(k) if best is None else min(best, int(k))

    if l2_fail:
        verdict, layer = "FAIL_L2", "L2"
    elif n_ev == 0:
        verdict, layer = "NO_L3_DATA", "L3_unknown"
    elif press_rate >= pass_min:
        verdict, layer = "PASS", "none"
    elif ctrl_rate is not None and press_rate <= ctrl_rate + 0.10:
        verdict, layer = "FAIL_L3", "L3"
    else:
        verdict, layer = "PARTIAL", "L3_partial"

    return {"verdict": verdict, "layer_broken": layer,
            "press_trials": len(presses), "control_trials": len(controls),
            "l2_failures": l2_fail, "l2_missing": l2_missing,
            "evaluable_press": n_ev, "responded": n_resp,
            "response_rate": round(press_rate, 4) if press_rate is not None else None,
            "evaluable_control": n_cev, "control_responded": n_cresp,
            "control_rate": round(ctrl_rate, 4) if ctrl_rate is not None else None,
            "per_hold": per_hold, "best_hold_ms": best, "pass_min": pass_min}


def write_report(out_dir, meta, records, summary):
    """report.json (meta+summary+records) + report.md (human table). Returns paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pj = out_dir / "report.json"
    pm = out_dir / "report.md"
    payload = {"meta": meta, "summary": summary, "records": records}
    pj.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    s = summary
    lines = ["# actuator_test -- ViGEm LB 3-layer verification (FC-P0 T1)", ""]
    lines.append(f"- verdict: **{s.get('verdict')}**  layer_broken: `{s.get('layer_broken')}`")
    for k in ("press_trials", "evaluable_press", "responded", "response_rate",
              "control_trials", "evaluable_control", "control_responded",
              "control_rate", "l2_failures", "l2_missing", "best_hold_ms", "pass_min"):
        lines.append(f"- {k}: `{s.get(k)}`")
    lines += ["", "## per-hold_ms response", "", "| hold_ms | n | evaluable | responded | rate |",
              "|---|---|---|---|---|"]
    for h, d in sorted((s.get("per_hold") or {}).items()):
        lines.append(f"| {h} | {d['n']} | {d['evaluable']} | {d['responded']} | {d['rate']} |")
    lines += ["", "## records", "", "| i | kind | hold | L1 | L2 | jump | responded |",
              "|---|---|---|---|---|---|---|"]
    for r in records:
        l3 = r.get("l3") or {}
        lines.append(f"| {r.get('i')} | {r.get('kind')} | {r.get('hold_ms')} "
                     f"| {r.get('l1_command_issued')} | {r.get('l2_vigem_submitted')} "
                     f"| {l3.get('jump')} | {l3.get('responded')} |")
    if meta.get("blocked_processes"):
        lines += ["", "## blocked: bot processes detected", ""]
        for p in meta["blocked_processes"]:
            lines.append(f"- pid {p.get('ProcessId')}: `{p.get('CommandLine')}`")
    if meta.get("notes"):
        lines += ["", "## notes", ""] + [f"- {n}" for n in meta["notes"]]
    pm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pj, pm


# --- live part (Windows only; imports deferred) -------------------------------

def _running_processes():
    """Process table via PowerShell CIM (wmic fallback). [] on failure."""
    import subprocess
    ps = ("powershell -NoProfile -Command \"Get-CimInstance Win32_Process "
          "| Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress\"")
    try:
        out = subprocess.run(ps, capture_output=True, text=True, timeout=30).stdout
        data = json.loads(out) if out.strip() else []
        return data if isinstance(data, list) else [data]
    except Exception:
        pass
    try:
        out = subprocess.run("wmic process get processid,commandline /format:csv",
                             capture_output=True, text=True, timeout=30).stdout
        rows = []
        for line in out.splitlines():
            line = line.strip()
            if not line or "," not in line:
                continue
            head, _, pid = line.rpartition(",")   # csv = Node,CommandLine,ProcessId
            _node, _, cmd = head.partition(",")
            if cmd.strip() and pid.strip().isdigit():
                rows.append({"ProcessId": int(pid), "CommandLine": cmd})
        return rows
    except Exception:
        return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--wait-match", type=float, default=600.0,
                    help="seconds to poll radar for a live match before giving up")
    ap.add_argument("--out", default=None, help="report dir (default out/fc/actuator_test_<ts>)")
    ap.add_argument("--spacing", type=float, default=MIN_SPACING_S)
    ap.add_argument("--holds", default="200,300,500")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--controls", type=int, default=15)
    ap.add_argument("--jump-thresh", type=float, default=JUMP_THRESH)
    ap.add_argument("--poll-hz", type=float, default=15.0)
    ap.add_argument("--no-press", action="store_true",
                    help="pipeline smoke: never create the pad; every trial is a control")
    ap.add_argument("--resume", default=None, help="existing out dir to keep appending to")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.resume or args.out or (REPO / "out" / "fc" / f"actuator_test_{ts}"))
    meta = {"argv": sys.argv[1:], "started": ts, "jump_thresh": args.jump_thresh,
            "holds": args.holds, "reps": args.reps, "controls": args.controls,
            "spacing": args.spacing, "no_press": args.no_press, "title": args.title,
            "notes": [], "blocked_processes": []}

    def _finish(records, summary, code, verdict=None):
        if verdict is not None:  # early-exit: full schema, verdict overridden
            summary = {**summarize(records), "verdict": verdict}
        pj, pm = write_report(out_dir, meta, records, summary)
        print(f"[act] verdict={summary.get('verdict')} -> {pj} + {pm}", flush=True)
        return code

    # ---- gate 0: no pad-driving bot may be running -----------------------------
    rows = _running_processes()
    hits = _bot_processes(rows, self_pid=os.getpid())
    if hits:
        meta["blocked_processes"] = hits
        meta["notes"].append("bot/auto_train process detected -> refused to touch the pad "
                             "(spec: exit with report, kill nothing)")
        print(f"[act] BLOCKED: {len(hits)} pad-driving process(es) active:", flush=True)
        for h in hits:
            print(f"      pid {h['ProcessId']}: {h['CommandLine'][:120]}", flush=True)
        return _finish([], {}, 3, verdict="BLOCKED_BOT_ACTIVE")

    import cv2
    import numpy as np  # noqa: F401  (frame arrays)
    try:
        import vgamepad as vg
    except Exception:
        vg = None
    from nitrogen.fc_env import DxgiCapture, find_window
    from radar import RADAR_BOX, crop_radar, extract as radar_extract

    # ---- gate 1: game window ----------------------------------------------------
    hwnd = find_window(args.title)
    if not hwnd:
        meta["notes"].append(f"window {args.title!r} not found")
        print(f"[act] NO_WINDOW: {args.title!r} not found", flush=True)
        return _finish([], {}, 2, verdict="NO_WINDOW")

    cap = DxgiCapture(hwnd)
    samples = []           # {"t","ok","marker","ball"} -- light, kept for whole run
    crops = []             # (t, bgr crop) -- heavy, pruned to ~last 4 s
    records = []
    pad = None
    t0 = time.perf_counter()

    def _sample_once():
        frame = cap.grab()
        if frame is None:
            return None
        res = radar_extract(frame, box=RADAR_BOX)
        t = time.perf_counter() - t0
        mk = pick_marker(res["blobs"], res.get("ball")) if res.get("ok") else None
        samples.append({"t": t, "ok": bool(res.get("ok")), "marker": mk,
                        "ball": res.get("ball") if res.get("ok") else None})
        crops.append((t, cv2.cvtColor(crop_radar(frame, RADAR_BOX), cv2.COLOR_RGB2BGR)))
        if len(crops) > 4 * args.poll_hz + 8:
            del crops[: len(crops) - int(4 * args.poll_hz)]
        return samples[-1]

    def _pump(dur_s):
        end = time.perf_counter() + dur_s
        while time.perf_counter() < end:
            _sample_once()
            time.sleep(max(0.001, 1.0 / args.poll_hz - 0.004))

    def _valid(s):
        return bool(s and s.get("ok") and s.get("marker") and s.get("ball"))

    def _wait_match(deadline_s):
        """Poll until READY_NEED consecutive valid samples or deadline. Returns bool."""
        good, last_msg = 0, 0.0
        start = time.perf_counter()
        while time.perf_counter() - start < deadline_s:
            s = _sample_once()
            good = good + 1 if _valid(s) else 0
            if time.perf_counter() - start - last_msg > 15:
                print(f"[act] wait-match {time.perf_counter()-start:.0f}s "
                      f"valid_streak={good}", flush=True)
                last_msg = time.perf_counter() - start
            if good >= READY_NEED:
                return True
            time.sleep(READY_DT_S)
        return False

    def _crop_near(t_target):
        best = min(crops, key=lambda c: abs(c[0] - t_target), default=None)
        return best[1] if best is not None else None

    try:
        # ---- gate 2: a real match on screen ------------------------------------
        if not _wait_match(args.wait_match):
            meta["notes"].append(f"no valid match radar within {args.wait_match}s")
            print("[act] NO_MATCH: radar never showed marker+ball in time", flush=True)
            return _finish([], {}, 2, verdict="NO_MATCH")
        print("[act] match detected -> starting trials", flush=True)

        pad = None
        if not args.no_press:
            if vg is None:
                meta["notes"].append("vgamepad import failed")
                return _finish([], {}, 2, verdict="NO_VGAMEPAD")
            pad = vg.VX360Gamepad()
            pad.reset()
            pad.update()

        holds = tuple(int(h) for h in args.holds.split(",") if h.strip())
        sched = build_schedule(holds, args.reps,
                               args.controls if not args.no_press else args.controls)
        if args.no_press:
            sched = [{"kind": "control", "hold_ms": None} for _ in sched]

        rec_fp = (out_dir / "records.jsonl")
        out_dir.mkdir(parents=True, exist_ok=True)
        last_cmd = -1e9
        match_deadline = time.perf_counter() + args.wait_match
        LB = vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER if vg else None

        with rec_fp.open("w", encoding="utf-8") as rfp:
            for idx, trial in enumerate(sched, 1):
                # re-verify the match is still on; if lost, wait again (bounded)
                if not _valid(_sample_once()):
                    print(f"[act] trial {idx}: radar lost, re-waiting match", flush=True)
                    if not _wait_match(max(30.0, match_deadline - time.perf_counter())):
                        meta["notes"].append(f"match lost before trial {idx}; partial run")
                        break
                while time.perf_counter() - t0 - last_cmd < args.spacing:
                    _pump(0.05)
                t_cmd = time.perf_counter() - t0
                rec = {"i": idx, "kind": trial["kind"], "hold_ms": trial["hold_ms"],
                       "t_cmd": round(t_cmd, 3), "t_wall": time.strftime("%H:%M:%S"),
                       "l1_command_issued": False, "l2_vigem_submitted": None,
                       "l2_error": None}
                if trial["kind"] == "press":
                    rec["l1_command_issued"] = True
                    try:
                        pad.reset()
                        pad.press_button(button=LB)
                        pad.update()
                        time.sleep(trial["hold_ms"] / 1000.0)
                        pad.reset()
                        pad.update()
                        rec["l2_vigem_submitted"] = True
                    except Exception as exc:  # ViGEm/driver failure = layer 2
                        rec["l2_vigem_submitted"] = False
                        rec["l2_error"] = repr(exc)
                last_cmd = time.perf_counter() - t0
                _pump(AFTER2_WIN[1] + 0.15)

                rec["l3"] = l3_evaluate(samples, t_cmd, jump_thresh=args.jump_thresh)
                for tag, dt in (("before", -1.0), ("after", AFTER2_WIN[0])):
                    img = _crop_near(t_cmd + dt)
                    if img is not None:
                        name = f"t{idx:03d}_{trial['kind']}_{trial['hold_ms']}_{tag}.png"
                        cv2.imwrite(str(out_dir / name), img)
                        rec[f"png_{tag}"] = name
                records.append(rec)
                rfp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rfp.flush()
                print(f"[act] {idx}/{len(sched)} {trial['kind']} "
                      f"hold={trial['hold_ms']} L2={rec['l2_vigem_submitted']} "
                      f"jump={rec['l3'].get('jump')} resp={rec['l3'].get('responded')}",
                      flush=True)

        summary = summarize(records)
        meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return _finish(records, summary, 0)
    except KeyboardInterrupt:
        meta["notes"].append("interrupted")
        return _finish(records, {}, 4, verdict="INTERRUPTED")
    finally:
        try:
            if pad is not None:
                pad.reset()
                pad.update()
        except Exception:
            pass
        try:
            cap.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
