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

T1-r2 additions (spec FC-P0 T1-r2, after the 14:35 run returned FAIL_L3):
  * --condition defense: a press only fires when the current radar window shows
    ball-on-own-half AND dist(marker, ball)>0.15 (own-goal heuristic from
    phase_button_stats). Waits up to --condition-wait s, else the trial is
    recorded skipped + skip_reason and never enters the rates.
  * KbMonitor: ~30 Hz GetAsyncKeyState -> kb_log.jsonl; a key in
    [t_cmd-1s, t_cmd+3s] marks the trial contaminated (excluded from rates,
    still reported) -- the T1 run had a human at the machine.
  * --alt-button RB: N probes (default 5) on the second shoulder through the
    same L3 eval, separated in the report (alt>LB => mapping differs from the
    settings UI; alt==control => suspect shoulder-level device issue).

Marker-jump threshold: JUMP_THRESH=0.25 radar fraction between the BEFORE median
(~t_cmd-0.8 s) and an AFTER median (+1 s / +2 s). Justification from pad_run_s3_dc1:
legit running displacement over ~1.5 s <= ~0.17 (8 m/s sprint on a ~105 m pitch axis)
plus detector jitter; real cursor rebinds jump much farther. The control group measures
this metric's false-positive rate on the same frames, which is why controls exist.

T1-r6 additions (D-44, L3 diagnosis 2x2 factorial):
  * --design factorial: arms A{decide-gate,hold F0} B{recheck@t_keydown,hold F0}
    C{decide-gate,hold F1} D{recheck@t_keydown,hold F1} x --arm-reps each, plus
    --factorial-controls no-press trials. Arm order is a seeded interleave
    (blocks of 4 = one of each arm); the seed is recorded in meta.
  * records.jsonl gains the D-44 instrumentation keys: t_decide/t_gate/
    t_keydown/t_keyup/t_frame_capture/t_response_first, gate_at_decide/
    gate_at_keydown/gate_changed, kinematics_decide/kinematics_keydown
    ({bx,by,vx,vy,speed,zone,conf,n}), response{jump_max,jump_time_ms,
    switch_detected,switch_latency_ms,actor_before,actor_after,track_conf}
    and a top-level reason (populated whenever a trial is non-evaluable).
  * ball-moving proxy now ranges BOTH axes (audit #2): moving when either
    p90-p10 range >= min_ball_velocity; both below -> ball_static.
  * AFTER3_WIN (2.5-3.5 s) rescues trials whose +1/+2 s windows are too
    sparse (audit #6); the "after" PNG moves to ~+3 s and the post-keydown
    pump covers the full span (~3.65 s).

T-106 additions (diagnostic slow-switch tracker; observes, never judges):
  * SwitchTracker: ring buffer of radar observations spanning TRACK_PRE_S
    (3.5 s) before and TRACK_POST_S (3.5 s) after the LB keydown (~53 rows
    per side at 15 Hz). Rows carry monotonic t, normalized marker position,
    tracking confidence, a camera reference and keydown/keyup event markers.
  * tracker_evaluate: per-trial diagnostic metrics -- net_displacement,
    cumulative_displacement (SUPPORTING signal only, never standalone proof),
    max_jump (mirrors the legacy l3 jump_max), marker_id_change,
    first_change_latency_ms, post_stability_ms -- plus switch_candidate,
    switch_confidence, switch_origin ('lb'|'auto'|'ambiguous'|'unknown')
    and censoring (censored_reason + evaluable) for radar loss inside the
    observation window. Camera compensation: positions are measured relative
    to a reference point (own-blob centroid, else ball) so whole-radar
    translation is not read as a switch.
  * records.jsonl gains tracker_version, pre_window, post_window,
    samples_observed, gap_ms, switch_candidate, switch_confidence,
    switch_origin, censored_reason, evaluable + a 'tracker' detail block.
    All keys present from record creation (no-gap convention). NOTHING in
    the primary metric path changed: JUMP_THRESH=0.25, l3_evaluate
    semantics, window_median min_n=3 and the verdict logic are untouched.

Pure-stdlib importable core (tests need no Windows/cv2/vgamepad): pick_marker,
window_median, l3_evaluate, build_schedule, build_factorial_schedule,
gate_changed, recheck_skip_reason, ball_kinematics, SwitchTracker,
tracker_evaluate, apply_tracker_result, new_record, finalize_trial,
_bot_processes, summarize, write_report. All live parts are inside main().

    python agent/actuator_test.py --wait-match 600
    python agent/actuator_test.py --no-press --wait-match 120   # sampling pipeline only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from phase_button_stats import own_goal_side, phase_of
except ImportError:  # imported as agent.actuator_test without agent/ on sys.path
    from agent.phase_button_stats import own_goal_side, phase_of

# --- tunables (all stdlib) ---------------------------------------------------
JUMP_THRESH = 0.25          # median marker displacement => switch (see docstring)
MIN_SPACING_S = 3.0         # spec: >=3 s between LB commands
BEFORE_WIN = (-1.3, -0.3)   # median marker window before t_cmd
AFTER1_WIN = (0.7, 1.3)     # +1 s response window
AFTER2_WIN = (1.7, 2.3)     # +2 s response window
AFTER3_WIN = (2.5, 3.5)     # T1-r6 fallback window, only when +1/+2 are too sparse
READY_NEED = 5              # consecutive valid (marker+ball) samples = "in match"
READY_DT_S = 0.4            # wait-match poll interval
PASS_MIN = 0.95             # spec gate: >=95% response on evaluable presses
DEF_CTX_WIN = (-0.8, 0.0)   # --condition defense: radar window evaluated at press time
DEF_MIN_DIST = 0.15         # spec: only press when dist(marker, ball) > this
CTX_WAIT_S = 10.0           # spec: max seconds per trial to wait for the context
CONTAM_PRE_S = 1.0          # spec: key in [t_cmd-1s, t_cmd+3s] -> contaminated
CONTAM_POST_S = 3.0
BUTTON_BY_NAME = {"LB": "XUSB_GAMEPAD_LEFT_SHOULDER",
                  "RB": "XUSB_GAMEPAD_RIGHT_SHOULDER"}
BOT_PATTERNS = (            # pad-driving loops we must not share the pad with
    "play_bc_pad", "play_nitrogen_pad", "play_bc.py", "auto_train",
    "overnight_fc", "record_pad", "record_fc", "record_takeover",
)
# --- T-106 slow-switch tracker (diagnostic layer ONLY; primary metrics -----
# untouched). Sếp-observed ground truth: the LB press DOES switch players but
# SLOWLY -- the cursor drifts onto the new player over ~1-2 s, so the instant
# jump_max check reads switch_detected=false while the radar plainly walked.
TRACKER_VERSION = "t106.v1"
TRACK_PRE_S = 3.5            # spec: ring spans 3.5 s before the LB keydown
TRACK_POST_S = 3.5           # spec: ... and 3.5 s after (~53 rows/side @15 Hz)
TRACK_KEEP_S = 9.0           # ring retention (pre + post + margin)
TRACK_TELEPORT = 0.10        # 1-step displacement >= this -> candidate rebind
TRACK_AMBIG = 0.04           # sustained step in [AMBIG,TELEPORT): markers overlap
TRACK_CONFIRM_R = 0.08       # rebind/ambig step must persist within this radius
TRACK_ONSET_R = 0.08         # sustained departure from anchor = change began
TRACK_STAB_R = 0.03          # marker stays inside this radius -> settled
TRACK_CENSOR_S = 0.6         # unmarked stretch >= this inside window -> CENSORED
TRACK_MIN_SIDE = 2           # marked rows needed on each side of the anchor
TRACK_MIN_MARKED = 3         # marked rows needed inside the whole window
TRACK_HOLD_EXCUSE_S = 0.15   # the key-hold sleep pauses sampling: excused span
TRACK_EVENT_DEDUP_S = 0.5    # same-name event markers inside this dedup window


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


def window_median(samples, t_cmd, win, min_n=3):
    """Median {x,y} of marker positions of samples whose t falls in t_cmd+win.

    Median-of-window is the flicker killer: a single mis-detected cursor (common,
    see module docstring) cannot move a median. Needs >=min_n marked samples.
    D-38: raised from >=1 to >=3. With n=1 the "median" IS that single sample,
    so one mis-detected cursor could fabricate a jump -- inconsistent with the
    gate's n>=5 quality floor. n<min_n returns None -> l3_evaluate reports
    evaluable=False, excluded from the rate (Fail-Closed, consistent with the
    gate).
    """
    lo, hi = t_cmd + win[0], t_cmd + win[1]
    xs, ys = [], []
    for s in samples:
        m = s.get("marker")
        if m is not None and lo <= s["t"] <= hi:
            xs.append(float(m["x"]))
            ys.append(float(m["y"]))
    if len(xs) < min_n:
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
             "jump1", "jump2", "jump3", "marker_before", "marker_after1",
             "marker_after2", "marker_after3", "reason", "thresh"} plus the
             T1-r6 response block: "jump_max", "jump_time_ms", "switch_detected",
             "switch_latency_ms", "t_response_first", "actor_before",
             "actor_after", "track_conf".
    responded=None -> not enough marked samples to judge (excluded from the rate).

    T1-r6 (audit #6): AFTER3_WIN is a SPARSITY FALLBACK only — it substitutes
    for after1/after2 when both windows are below the min_n=3 floor; it never
    adds a third vote while the earlier windows carry data.
    """
    before = window_median(samples, t_cmd, BEFORE_WIN)
    after1 = window_median(samples, t_cmd, AFTER1_WIN)
    after2 = window_median(samples, t_cmd, AFTER2_WIN)
    after3 = window_median(samples, t_cmd, AFTER3_WIN)
    out = {"responded": None, "evaluable": False, "jump": None, "jump1": None,
           "jump2": None, "jump3": None, "marker_before": before,
           "marker_after1": after1, "marker_after2": after2,
           "marker_after3": after3, "thresh": jump_thresh, "reason": None,
           "jump_max": None, "jump_time_ms": None, "switch_detected": None,
           "switch_latency_ms": None, "t_response_first": None,
           "actor_before": None, "actor_after": None, "track_conf": None}
    if before is not None:
        out["actor_before"] = {"x": before["x"], "y": before["y"]}
        # instantaneous trace: first crossing + argmax displacement (timing
        # diagnostics for the stale-gate/late-effect hypotheses)
        best_t, best_d, first_t = None, -1.0, None
        for s in sorted(samples, key=lambda s: s["t"]):
            m = s.get("marker")
            if m is None or not (t_cmd < s["t"] <= t_cmd + AFTER3_WIN[1]):
                continue
            d = math.hypot(float(m["x"]) - before["x"],
                           float(m["y"]) - before["y"])
            if d > best_d:
                best_d, best_t = d, s["t"]
            if first_t is None and d > jump_thresh:
                first_t = s["t"]
        if best_t is not None:
            out["jump_time_ms"] = round((best_t - t_cmd) * 1000.0, 1)
        if first_t is not None:
            out["t_response_first"] = round(first_t, 3)
            out["switch_latency_ms"] = round((first_t - t_cmd) * 1000.0, 1)
    span = [s for s in samples
            if t_cmd + BEFORE_WIN[0] <= s["t"] <= t_cmd + AFTER3_WIN[1]]
    if span:
        out["track_conf"] = round(
            sum(1 for s in span if s.get("marker")) / len(span), 3)
    if before is None:
        out["reason"] = "marker_before_sparse"
        return out
    afters = [a for a in (after1, after2) if a is not None]
    if not afters:
        if after3 is None:
            out["reason"] = "marker_after_sparse"
            return out
        afters = [after3]
    j1 = _dist(before, after1) if after1 is not None else None
    j2 = _dist(before, after2) if after2 is not None else None
    j3 = _dist(before, after3) if after3 is not None else None
    scored = [(_dist(before, a), a) for a in afters]
    jump, win_med = max(scored, key=lambda c: c[0])
    out.update(evaluable=True, jump=jump, jump1=j1, jump2=j2, jump3=j3,
               jump_max=jump, responded=jump > jump_thresh,
               switch_detected=jump > jump_thresh,
               actor_after={"x": win_med["x"], "y": win_med["y"]},
               reason="ok")
    return out


def _med(vals):
    v = sorted(float(x) for x in vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def defense_context(samples, t_now, win=DEF_CTX_WIN, min_dist=DEF_MIN_DIST,
                    ball_zone_x_max=1.0, min_ball_velocity=0.0):
    """--condition defense gate evaluated on the current radar window (T1-r2).

    samples: [{"t","ok","marker","ball","own": [{"x","y"}...]}]. A sample is
    usable when ok and it carries marker+ball+own blobs. Geometry is the
    phase_button_stats heuristic: own goal side = goal mouth nearest an own
    blob (the keeper pins it); DEFENSE = ball candidate on our own half. The
    gate additionally requires dist(marker, ball) > min_dist so a real switch
    must visibly teleport the cursor -- the FAIL_L3 audit showed that with an
    on-ball cursor even a working LB produces no measurable jump.

    Medians across the window (not the last frame) so one pick_ball artifact
    or marker flicker cannot flip the verdict. The returned dict is stored
    verbatim as the record's defense_context.

    T1-r4 (marker-tracking refinement, D-34): optional ball_zone_x_max —
    ball must be within this distance (0..0.5) from the own goal line on the
    x-axis to pass the gate. Reject reason = "ball_not_in_danger_zone". This
    narrows the gate from generic DEFENSE to a genuine threat moment; T1-r3
    showed press rate 20% vs control 18.2% because the generic gate fires on
    low-urgency moments where a switch is unlikely to be picked up by L3.

    T1-r5 (moving-ball refinement, D-36): optional min_ball_velocity —
    ball.x range across the window must exceed this (radar-frac) to pass the
    gate. Reject reason = "ball_static". Filters out dead-ball / artifact
    moments where a press is unlikely to trigger a visible switch. Uses the
    p90-p10 range of ball.x (robust to single-frame outliers).

    T1-r6 (audit #2): the motion proxy now ranges BOTH axes — a purely
    vertical byline cross used to be misclassified ball_static. The ball
    counts as moving when EITHER axis p90-p10 range >= min_ball_velocity;
    both below -> "ball_static". Fail-closed unchanged: <5 valid samples
    -> no measurement -> "no_ball_motion_data".
    """
    lo, hi = t_now + win[0], t_now + win[1]
    valid = [s for s in (samples or ())
             if lo <= s["t"] <= hi and s.get("ok")
             and s.get("marker") and s.get("ball") and s.get("own")]
    out = {"ok": False, "phase": "UNKNOWN", "goal_side": None,
           "dist_marker_ball": None, "ball": None, "marker": None,
           "n": len(valid), "reason": None, "ball_x_range": None,
           "ball_y_range": None}
    if not valid:
        out["reason"] = "no_valid_radar"
        return out
    side = own_goal_side([b for s in valid for b in s["own"]])
    ball = {"x": round(_med(s["ball"]["x"] for s in valid), 4),
            "y": round(_med(s["ball"]["y"] for s in valid), 4)}
    mk = {"x": round(_med(s["marker"]["x"] for s in valid), 4),
          "y": round(_med(s["marker"]["y"] for s in valid), 4)}
    phase = phase_of(ball, side)
    dist = _dist(mk, ball)
    # T1-r5: ball velocity via p90-p10 range across window; T1-r6: both axes
    bx_sorted = sorted(s["ball"]["x"] for s in valid if s.get("ball"))
    by_sorted = sorted(s["ball"]["y"] for s in valid if s.get("ball"))
    if len(bx_sorted) >= 5:
        p10_idx = int(0.1 * (len(bx_sorted) - 1))
        p90_idx = int(0.9 * (len(bx_sorted) - 1))
        bx_range = round(bx_sorted[p90_idx] - bx_sorted[p10_idx], 4)
        by_range = round(by_sorted[p90_idx] - by_sorted[p10_idx], 4)
    else:
        bx_range = by_range = None
    out.update(phase=phase, goal_side=side, ball=ball, marker=mk,
               dist_marker_ball=dist, ball_x_range=bx_range,
               ball_y_range=by_range)
    if phase == "ATTACK":
        out["reason"] = "attack_phase"
    elif phase != "DEFENSE":
        out["reason"] = "unknown_phase"
    elif dist <= min_dist:
        out["reason"] = "marker_on_ball"
    else:
        # T1-r4 + T1-r5 AND-combined gate (D-36): both must pass if both set.
        zone_ok = True
        if ball_zone_x_max < 1.0 and ball is not None:
            # T1-r4: ball must be deep in own half (danger zone) to justify press
            if side == "left" and ball["x"] > ball_zone_x_max:
                out["reason"] = "ball_not_in_danger_zone"
                zone_ok = False
            elif side == "right" and ball["x"] < (1.0 - ball_zone_x_max):
                out["reason"] = "ball_not_in_danger_zone"
                zone_ok = False
        motion_ok = True
        if min_ball_velocity > 0.0:
            # T1-r5: ball must be moving across window (p90-p10 range).
            # D-37: bx_range is None when the window has <5 valid samples --
            # poor radar quality. No measurement = no press: the gate must
            # FAIL here, not silently bypass the motion check (the bug let
            # 3 of the first 6 T1-r5 presses fire blind at n=2-3 moments).
            if bx_range is None or by_range is None:
                out["reason"] = "no_ball_motion_data"
                motion_ok = False
            elif bx_range < min_ball_velocity and by_range < min_ball_velocity:
                out["reason"] = "ball_static"
                motion_ok = False
        if zone_ok and motion_ok:
            out.update(ok=True, reason="ok")
    return out


def gate_changed(decide_ctx, keydown_ctx):
    """True when the gate verdict/phase flipped between the decide-time and
    keydown-time evaluations (T1-r6 stale-gate diagnostic, D-44). None when
    either snapshot is missing."""
    if not decide_ctx or not keydown_ctx:
        return None
    return (decide_ctx.get("ok") != keydown_ctx.get("ok")
            or decide_ctx.get("phase") != keydown_ctx.get("phase")
            or decide_ctx.get("reason") != keydown_ctx.get("reason"))


def recheck_skip_reason(ctx):
    """Fail-closed skip reason when the t_keydown re-evaluation vetoes a press
    (factorial arms B/D). Same code family as the decide-time gate:
    condition_timeout:<reason>. None -> the recheck passed."""
    if ctx is not None and not ctx.get("ok"):
        return f"condition_timeout:{ctx.get('reason') or 'gate_failed'}"
    return None


def ball_kinematics(samples, t_now, win=DEF_CTX_WIN):
    """Ball state + velocity over a window (T1-r6 instrumentation, D-44).

    Returns {"bx","by","vx","vy","speed","zone","conf","n"}:
      bx,by  median ball position (radar-frac)
      vx,vy  least-squares velocity (radar-frac/s) over the window
      speed  hypot(vx, vy)
      zone   distance of the ball from the OWN goal line on x (side left ->
             bx, right -> 1-bx; None when the side is undetermined) --
             smaller = deeper in the danger zone
      conf   fraction of in-window samples that were usable (ok + ball)
      n      usable sample count
    """
    lo, hi = t_now + win[0], t_now + win[1]
    in_win = [s for s in (samples or ()) if lo <= s["t"] <= hi]
    valid = [s for s in in_win if s.get("ok") and s.get("ball")]
    out = {"bx": None, "by": None, "vx": None, "vy": None, "speed": None,
           "zone": None, "conf": None, "n": len(valid)}
    if in_win:
        out["conf"] = round(len(valid) / len(in_win), 3)
    if not valid:
        return out
    bx = _med(s["ball"]["x"] for s in valid)
    by = _med(s["ball"]["y"] for s in valid)
    out["bx"], out["by"] = round(bx, 4), round(by, 4)
    n = len(valid)
    if n >= 2:
        ts = [s["t"] for s in valid]
        t_bar = sum(ts) / n
        den = sum((t - t_bar) ** 2 for t in ts)
        if den > 1e-9:
            vx = sum((s["t"] - t_bar) * (s["ball"]["x"] - bx)
                     for s in valid) / den
            vy = sum((s["t"] - t_bar) * (s["ball"]["y"] - by)
                     for s in valid) / den
        else:
            vx = vy = 0.0
        out["vx"], out["vy"] = round(vx, 4), round(vy, 4)
        out["speed"] = round(math.hypot(vx, vy), 4)
    side = own_goal_side([b for s in valid for b in (s.get("own") or ())])
    if side == "left":
        out["zone"] = round(bx, 4)
    elif side == "right":
        out["zone"] = round(1.0 - bx, 4)
    return out


class SwitchTracker:
    """Diagnostic ring buffer of radar observations around the LB keydown
    (T-106; spec: 3.5 s before + 3.5 s after, ~53 rows/side at 15 Hz).

    push(t, marker, ok, ref) stores one row per radar sample:
    {"t","x","y","conf","rx","ry"} -- monotonic obs time, normalized marker
    position (None = cursor lost), tracking confidence (1.0 marked / 0.0
    lost) and a camera reference point (own-blob centroid, else ball) so
    tracker_evaluate can cancel whole-radar translation (cuts/pans are not
    switches). mark_event(t, name) injects {"t","ev"} keydown/keyup markers
    into the same buffer (same-name duplicates inside TRACK_EVENT_DEDUP_S
    are dropped, first occurrence kept). snapshot(anchor) freezes the
    +/-TRACK_PRE_S/TRACK_POST_S window, sorted by t, as
    {"anchor","window","samples","events"}.

    The player-marker identity tag ("mid") is assigned inside
    tracker_evaluate, NOT on push: confirming a rebind needs lookahead
    (does the jump persist?) that a streaming assigner cannot do honestly --
    single-sample flicker noise reaches 0.70 radar-frac on pad_run_s3_dc1
    and would mint false identity changes on every trial.
    """

    def __init__(self, keep_s=TRACK_KEEP_S):
        self.keep_s = keep_s
        self.buf = deque()

    def _prune(self):
        cut = self.buf[-1]["t"] - self.keep_s
        while self.buf and self.buf[0]["t"] < cut:
            self.buf.popleft()

    def push(self, t, marker=None, ok=True, ref=None):
        marker, ref = marker or {}, ref or {}
        x, y = marker.get("x"), marker.get("y")
        self.buf.append({"t": float(t), "x": x, "y": y,
                         "conf": 1.0 if (ok and x is not None and y is not None)
                         else 0.0,
                         "rx": ref.get("x"), "ry": ref.get("y")})
        self._prune()

    def mark_event(self, t, name):
        for e in self.buf:
            if e.get("ev") == name and abs(e["t"] - t) <= TRACK_EVENT_DEDUP_S:
                return e               # duplicate event marker -> keep first
        self.buf.append({"t": float(t), "ev": name})
        self._prune()
        return self.buf[-1]

    def snapshot(self, anchor):
        if anchor is None:
            return {"anchor": None, "window": None, "samples": [], "events": []}
        lo, hi = anchor - TRACK_PRE_S, anchor + TRACK_POST_S
        rows = sorted((r for r in self.buf if lo <= r["t"] <= hi),
                      key=lambda r: r["t"])
        return {"anchor": anchor, "window": (lo, hi),
                "samples": [r for r in rows if "ev" not in r],
                "events": [r for r in rows if "ev" in r]}


def _dist2(a, b):
    """hypot on (x, y) tuples -- the tracker works on raw position pairs."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _trk_row(s):
    """Normalize one window sample to {t,x,y,conf,rx,ry,marked}.

    Accepts tracker rows ({"t","x","y","conf","rx","ry"}) and raw radar rows
    ({"t","ok","marker","ball"}: marker -> position, ball -> camera ref).
    """
    if "marker" in s or "ball" in s:
        m, b = s.get("marker") or {}, s.get("ball") or {}
        x, y = m.get("x"), m.get("y")
        rx, ry = b.get("x"), b.get("y")
        fallback = 1.0 if (s.get("ok", True) and x is not None) else 0.0
    else:
        x, y = s.get("x"), s.get("y")
        rx, ry = s.get("rx"), s.get("ry")
        fallback = 1.0 if x is not None else 0.0
    c = s.get("conf")
    conf = float(c) if c is not None else fallback
    return {"t": float(s["t"]), "x": x, "y": y, "rx": rx, "ry": ry,
            "conf": conf, "marked": x is not None and y is not None}


def tracker_evaluate(win, events=None, anchor=None, t_keydown=None,
                     pressed=False, l3=None):
    """Evaluate one frozen +/-3.5 s window around the keydown (T-106 diag).

    win: a SwitchTracker.snapshot() dict {"samples","events","anchor",
    "window"} or a bare list of samples (tracker rows or raw radar rows;
    sorted internally, so out-of-order timesteps are safe). events:
    [{"t","ev"}] keydown/keyup markers (defaults to the snapshot's).
    anchor: window centre (keydown for press trials, t_cmd for controls);
    t_keydown: the real keydown t or None; pressed: True only when the
    press was actually submitted (kind=press AND l2_vigem_submitted);
    l3: the l3_evaluate dict -- its jump_max is mirrored verbatim and its
    thresh drives the net-displacement rule (legacy computation kept).

    Returns the full metric dict. The ten records.jsonl keys are a subset;
    apply_tracker_result copies them up to the record's top level.

    Evidence classes (all computed on camera-compensated positions):
      'teleport'  confirmed cursor rebind: a single step >= TRACK_TELEPORT
                  that persists within TRACK_CONFIRM_R -> marker_id_change
      'drift'     no rebind but net_displacement >= jump thresh -- the
                  Sếp-observed SLOW switch the instant-jump metric misses
      'ambiguous' a sustained step in [TRACK_AMBIG, TRACK_TELEPORT): the
                  markers overlap/are extremely close, identity unresolvable
      None        nothing switch-like. cumulative_displacement is a
                  SUPPORTING signal only and never proves a switch alone.
    Censoring (radar loss inside the window): insufficient_samples,
    insufficient_pre_window, match_end_in_window (loss ran to the window
    end), radar_drop_mid_window, insufficient_post_window -- any of them
    sets evaluable=False. The key-hold sampling pause is excused.
    """
    if isinstance(win, dict):
        snap = win
        samples = snap.get("samples") or []
        if events is None:
            events = snap.get("events")
        if anchor is None:
            anchor = snap.get("anchor")
        window = snap.get("window")
    else:
        samples, window = win or [], None
    rows = sorted((_trk_row(s) for s in samples if "ev" not in s),
                  key=lambda r: r["t"])
    evs = sorted((e for e in (events or ())
                  if e.get("ev") and e.get("t") is not None),
                 key=lambda e: e["t"])
    if anchor is None:
        anchor = t_keydown
    if window is None:
        window = ((anchor - TRACK_PRE_S, anchor + TRACK_POST_S)
                  if anchor is not None else
                  ((rows[0]["t"], rows[-1]["t"]) if rows else (0.0, 0.0)))
    if anchor is None:
        anchor = (window[0] + window[1]) / 2.0
    wlo, whi = float(window[0]), float(window[1])

    marked = [r for r in rows if r["marked"]]
    for r in marked:
        r["_p"] = ((r["x"] - r["rx"], r["y"] - r["ry"])
                   if r["rx"] is not None and r["ry"] is not None
                   else (r["x"], r["y"]))
    n_pre = sum(1 for r in marked if r["t"] < anchor)
    n_post = len(marked) - n_pre
    gap_ms = (round(max(rows[i + 1]["t"] - rows[i]["t"]
                        for i in range(len(rows) - 1)) * 1000.0, 1)
              if len(rows) > 1 else None)

    # ---- censoring ---------------------------------------------------------
    # The hold blind spot: sampling pauses between keydown and keyup (the
    # hold sleep blocks the pump, <=500 ms). A stretch fully explained by
    # that pause is excused; loss beyond it is real radar loss.
    kd = next((e["t"] for e in evs if e["ev"] == "keydown"), t_keydown)
    ku = next((e["t"] for e in evs if e["ev"] == "keyup"), None)
    hold = ((kd, ku + TRACK_HOLD_EXCUSE_S)
            if kd is not None and ku is not None else None)

    def _stretch(a, b):
        d = b - a
        if hold and a < hold[1] and b > hold[0]:
            d -= min(b, hold[1]) - max(a, hold[0])
        return d

    censored = None
    if len(marked) < TRACK_MIN_MARKED:
        censored = "insufficient_samples"
    elif n_pre < TRACK_MIN_SIDE \
            or _stretch(wlo, marked[0]["t"]) >= TRACK_CENSOR_S:
        censored = "insufficient_pre_window"
    elif _stretch(marked[-1]["t"], whi) >= TRACK_CENSOR_S:
        censored = "match_end_in_window"
    elif any(_stretch(marked[i]["t"], marked[i + 1]["t"]) >= TRACK_CENSOR_S
             for i in range(len(marked) - 1)):
        censored = "radar_drop_mid_window"
    elif n_post < TRACK_MIN_SIDE:
        censored = "insufficient_post_window"

    res = {"tracker_version": TRACKER_VERSION,
           "pre_window": [-TRACK_PRE_S, 0.0],
           "post_window": [0.0, TRACK_POST_S],
           "window": [round(wlo, 3), round(whi, 3)],
           "samples_observed": len(rows),
           "gap_ms": gap_ms,
           "censored_reason": censored,
           "evaluable": censored is None,
           "n_marked": len(marked), "n_marked_pre": n_pre,
           "n_marked_post": n_post,
           "marked_frac": (round(len(marked) / len(rows), 3)
                           if rows else 0.0),
           "anchor": round(anchor, 3) if anchor is not None else None,
           "anchor_pos": None, "camera_shift": None,
           "net_displacement": None, "net_displacement_raw": None,
           "cumulative_displacement": None,
           "max_jump": (l3 or {}).get("jump_max"),
           "marker_id_change": False,
           "t_onset": None, "t_settled": None,
           "first_change_latency_ms": None, "post_stability_ms": None,
           "evidence": None, "switch_candidate": False,
           "switch_confidence": 0.0, "switch_origin": None,
           "trace": None,
           "events": [{"t": round(e["t"], 3), "ev": e["ev"]} for e in evs]}

    if marked:
        refs = [(r["rx"], r["ry"]) for r in rows
                if r["rx"] is not None and r["ry"] is not None]
        if len(refs) >= 2:
            res["camera_shift"] = round(_dist2(refs[0], refs[-1]), 4)
        res["net_displacement"] = round(
            _dist2(marked[0]["_p"], marked[-1]["_p"]), 4)
        res["net_displacement_raw"] = round(math.hypot(
            marked[-1]["x"] - marked[0]["x"],
            marked[-1]["y"] - marked[0]["y"]), 4)

        # identity tags: a single-step jump >= TELEPORT that PERSISTS (next
        # marked rows stay near the new spot) AND lands >CONFIRM_R from the
        # tracked segment position is a rebind (mid += 1). A flicker fails
        # this twice: the jump out never persists, and the jump back lands
        # on the same segment position it left -- a return, not a rebind.
        # A sustained [AMBIG, TELEPORT) step away from the segment means the
        # markers overlap/extremely close -> flagged ambiguous, never id'd.
        cum, cur_mid, ambig = 0.0, 0, False
        seg_pos = marked[0]["_p"]
        marked[0]["mid"] = 0
        for i in range(1, len(marked)):
            d = _dist2(marked[i]["_p"], marked[i - 1]["_p"])
            cum += d
            ahead = marked[i + 1: i + 3]
            persisted = bool(ahead) and all(
                _dist2(m["_p"], marked[i]["_p"]) <= TRACK_CONFIRM_R
                for m in ahead)
            if d >= TRACK_TELEPORT:
                if persisted and _dist2(
                        marked[i]["_p"], seg_pos) > TRACK_CONFIRM_R:
                    cur_mid += 1
                    seg_pos = marked[i]["_p"]
            elif d >= TRACK_AMBIG:
                if persisted and _dist2(
                        marked[i]["_p"], seg_pos) >= TRACK_AMBIG:
                    ambig = True
            if _dist2(marked[i]["_p"], seg_pos) < TRACK_CONFIRM_R:
                seg_pos = marked[i]["_p"]   # drift-following segment anchor
            marked[i]["mid"] = cur_mid
        res["cumulative_displacement"] = round(cum, 4)
        res["marker_id_change"] = cur_mid > 0

        pre_marked = [r for r in marked if r["t"] < anchor]
        anchor_pos = ((_med(r["_p"][0] for r in pre_marked),
                       _med(r["_p"][1] for r in pre_marked))
                      if pre_marked else marked[0]["_p"])
        res["anchor_pos"] = [round(anchor_pos[0], 4), round(anchor_pos[1], 4)]

        # first SUSTAINED departure from the anchor = onset of the change;
        # one-off flicker samples cannot onset (median of the next 3 marked
        # departures must hold >= 75% of the onset radius).
        onset_i = None
        for i, r in enumerate(marked):
            if _dist2(r["_p"], anchor_pos) < TRACK_ONSET_R:
                continue
            ahead = [_dist2(m["_p"], anchor_pos) for m in marked[i: i + 3]]
            if _med(ahead) >= TRACK_ONSET_R * 0.75:
                onset_i = i
                break
        if onset_i is not None:
            res["t_onset"] = round(marked[onset_i]["t"], 3)
            if t_keydown is not None:
                res["first_change_latency_ms"] = round(
                    (marked[onset_i]["t"] - t_keydown) * 1000.0, 1)
            # settle: earliest t whose position is never left by >STAB_R for
            # the rest of the window -- for a slow drift this IS the switch
            # duration (teleport settles within a sample or two).
            for j in range(onset_i, len(marked)):
                pj = marked[j]["_p"]
                if all(_dist2(m["_p"], pj) <= TRACK_STAB_R
                       for m in marked[j:]):
                    res["t_settled"] = round(marked[j]["t"], 3)
                    res["post_stability_ms"] = round(
                        (marked[j]["t"] - marked[onset_i]["t"]) * 1000.0, 1)
                    break

        thresh = (l3 or {}).get("thresh") or JUMP_THRESH
        if res["marker_id_change"]:
            res["evidence"] = "teleport"
        elif res["net_displacement"] is not None \
                and res["net_displacement"] >= thresh:
            res["evidence"] = "drift"
        elif ambig:
            res["evidence"] = "ambiguous"
        res["switch_candidate"] = res["evidence"] is not None
        if res["switch_candidate"]:
            conf_w = {"teleport": 1.0, "drift": 0.8, "ambiguous": 0.4}
            res["switch_confidence"] = round(
                conf_w[res["evidence"]]
                * (0.35 + 0.65 * res["marked_frac"]), 3)
            if res["evidence"] == "ambiguous":
                res["switch_origin"] = "ambiguous"
            elif not pressed:
                res["switch_origin"] = "auto"
            elif t_keydown is None or res["t_onset"] is None:
                res["switch_origin"] = "unknown"
            elif res["t_onset"] <= t_keydown:
                res["switch_origin"] = "auto"
            else:
                res["switch_origin"] = "lb"

    # tag the row standing at each event marker, then freeze the trace
    for e in evs:
        nxt = next((r for r in rows if r["t"] >= e["t"]), None)
        if nxt is not None and nxt.get("ev") is None:
            nxt["ev"] = e["ev"]
    res["trace"] = [[round(r["t"], 3),
                     (r.get("mid") if r["marked"] else None),
                     (round(r["x"], 3) if r["x"] is not None else None),
                     (round(r["y"], 3) if r["y"] is not None else None),
                     r["conf"], r.get("ev")] for r in rows]
    return res


TRACKER_RECORD_KEYS = ("tracker_version", "pre_window", "post_window",
                       "samples_observed", "gap_ms", "switch_candidate",
                       "switch_confidence", "switch_origin",
                       "censored_reason", "evaluable")


def _tracker_defaults():
    """The T-106 records.jsonl keys, present from record creation (no-gap
    convention): defaults until tracker_evaluate runs -- skipped trials keep
    them because the observation window never formed."""
    return {"tracker_version": TRACKER_VERSION,
            "pre_window": [-TRACK_PRE_S, 0.0],
            "post_window": [0.0, TRACK_POST_S],
            "samples_observed": None, "gap_ms": None,
            "switch_candidate": False, "switch_confidence": None,
            "switch_origin": None, "censored_reason": None,
            "evaluable": False}


def apply_tracker_result(rec, res):
    """Copy the ten tracker record keys to the record's top level and attach
    the full result as rec['tracker'] (metrics, onset/settle, camera_shift,
    per-row trace with identity tags, events). Diagnostic only."""
    for k in TRACKER_RECORD_KEYS:
        rec[k] = res.get(k)
    rec["tracker"] = res
    return rec


def new_record(idx, trial, t_wall=None):
    """Base per-trial record incl. the T1-r6 D-44 instrumentation keys and
    the T-106 tracker keys (all present from the start; populated as the
    trial unfolds)."""
    rec = {"i": idx, "kind": trial["kind"], "hold_ms": trial["hold_ms"],
           "button": ((trial.get("button") or "LB")
                      if trial["kind"] == "press" else None),
           "arm": trial.get("arm"), "recheck": bool(trial.get("recheck")),
           "t_cmd": None, "t_wall": t_wall or time.strftime("%H:%M:%S"),
           "t_decide": None, "t_gate": None, "t_keydown": None,
           "t_keyup": None, "t_frame_capture": None, "t_response_first": None,
           "gate_at_decide": None, "gate_at_keydown": None,
           "gate_changed": None,
           "kinematics_decide": None, "kinematics_keydown": None,
           "reason": None,
           "l1_command_issued": False, "l2_vigem_submitted": None,
           "l2_error": None, "contaminated": None, "l3": None,
           "response": None,
           "tracker": None}
    rec.update(_tracker_defaults())
    return rec


def finalize_trial(rec):
    """Populate the D-44 response block + reason from rec['l3']/skip state.

    Runs for EVERY trial incl. skips: `response` keys are always present
    (None when there is nothing to report -- 'observe to the end, even when
    no switch is detected') and `reason` carries the fail-closed cause for
    skipped/non-evaluable trials."""
    l3 = rec.get("l3") or {}
    rec["response"] = {k: l3.get(k) for k in
                       ("jump_max", "jump_time_ms", "switch_detected",
                        "switch_latency_ms", "actor_before", "actor_after",
                        "track_conf")}
    rec["t_response_first"] = l3.get("t_response_first")
    if rec.get("skipped"):
        rec["reason"] = rec.get("skip_reason") or "skipped"
    elif l3:
        rec["reason"] = ("ok" if l3.get("evaluable")
                         else (l3.get("reason") or "non_evaluable"))
    return rec


def trial_contaminated(kb_events, t_cmd, pre=CONTAM_PRE_S, post=CONTAM_POST_S):
    """True when any logged key event falls in [t_cmd-pre, t_cmd+post].

    The T1 run had a human at the machine; a stray keypress near t_cmd could
    itself cause the 'response' the radar shows, so contaminated trials are
    excluded from every rate (still kept + reported)."""
    lo, hi = t_cmd - pre, t_cmd + post
    return any(lo <= float(e.get("t", -1e18)) <= hi for e in (kb_events or ()))


def build_schedule(holds=(200, 300, 500), reps=10, n_controls=15,
                   alt_button=None, alt_reps=0, alt_hold=None):
    """Deterministic interleaved trial list: [{"kind":"press","hold_ms":h,
    "button":b} ...] plus {"kind":"control"} entries spread evenly (a control
    after every len(presses)//n_controls presses). Hold times rotate
    round-robin so hold length is not confounded with match time. Every press
    carries "button" ("LB" by default); --alt-button probes (T1-r2: RB) are
    press trials at a fixed alt_hold (default the middle of `holds`) spread
    evenly across the schedule so they see the same match phases."""
    presses = [{"kind": "press", "hold_ms": holds[i % len(holds)], "button": "LB"}
               for i in range(reps * len(holds))]
    sched = presses
    if n_controls > 0:
        step = max(1, len(presses) // n_controls)
        sched, left = [], n_controls
        for i, p in enumerate(presses, 1):
            sched.append(p)
            if left and i % step == 0 and len(sched) < len(presses) + n_controls:
                sched.append({"kind": "control", "hold_ms": None})
                left -= 1
        sched.extend({"kind": "control", "hold_ms": None} for _ in range(left))
    if alt_button and alt_reps > 0:
        hold = alt_hold if alt_hold is not None else sorted(holds)[len(holds) // 2]
        n = len(sched)
        for k in range(alt_reps):
            pos = min((k + 1) * n // (alt_reps + 1) + k, len(sched))
            sched.insert(pos, {"kind": "press", "hold_ms": hold,
                               "button": alt_button})
    return sched


def build_factorial_schedule(arm_reps=10, n_controls=5, holds=(200, 400),
                             seed=None):
    """T1-r6 2x2 factorial schedule (D-44): {gate-recheck x hold} + control.

    Arms:  A={decide-gate, holds[0]}   B={recheck@t_keydown, holds[0]}
           C={decide-gate, holds[1]}   D={recheck@t_keydown, holds[1]}
    Presses are dealt in blocks of 4 — one of each arm per block, order
    shuffled by a seeded RNG — so no contiguous same-arm sub-sequence can
    exceed 2 (block boundary). Controls are interleaved one per
    len(presses)//n_controls chunk at a seeded-random position that always
    follows >=1 press of its chunk (controls are never adjacent). Same seed
    -> identical schedule; the seed is recorded in report meta.
    """
    if len(holds) != 2:
        raise ValueError("factorial design needs exactly 2 holds (D-44: 200,400)")
    rng = random.Random(seed)
    armdef = {"A": (holds[0], False), "B": (holds[0], True),
              "C": (holds[1], False), "D": (holds[1], True)}
    presses = []
    for _ in range(arm_reps):
        order = list(armdef)
        rng.shuffle(order)
        for a in order:
            h, rc = armdef[a]
            presses.append({"kind": "press", "arm": a, "hold_ms": h,
                            "recheck": rc, "button": "LB"})
    if n_controls <= 0:
        return presses
    sched, idx, left = [], 0, len(presses)
    for g in range(n_controls):
        take = left // (n_controls - g)
        chunk = presses[idx: idx + take]
        idx += take
        left -= take
        pos = rng.randrange(1, len(chunk) + 1)
        sched.extend(chunk[:pos])
        sched.append({"kind": "control", "arm": "CONTROL", "hold_ms": None,
                      "recheck": False})
        sched.extend(chunk[pos:])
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


def _record_latency(r):
    """switch_latency_ms for a record: prefer the response block, fall back
    to the l3 dict (records written before the response block existed)."""
    lat = (r.get("response") or {}).get("switch_latency_ms")
    if lat is None:
        lat = (r.get("l3") or {}).get("switch_latency_ms")
    return lat


def summarize(records, pass_min=PASS_MIN):
    """records -> verdict. Layer semantics (computed on LB presses only):
      FAIL_L2    any press failed at the ViGEm submit layer -> pad/driver broken
      NO_L3_DATA no evaluable press trial (marker never seen around presses)
      FAIL_L3    press response rate <= control rate + 0.10 -> no effect over background
      PASS       press response rate >= pass_min on evaluable trials
      PARTIAL    measurable effect but below the gate
    T1-r2: skipped trials (defense-gate timeout) never enter any rate;
    contaminated trials (key event near t_cmd) are excluded from every rate
    but counted + reported; alt-button probes (RB) get their own rate and
    never affect the verdict.
    """
    lb = [r for r in records if r.get("kind") == "press" and not r.get("skipped")
          and r.get("button", "LB") in (None, "LB")]
    alts = [r for r in records if r.get("kind") == "press" and not r.get("skipped")
            and r.get("button") not in (None, "LB")]
    controls = [r for r in records if r.get("kind") == "control"]
    skipped = [r for r in records if r.get("skipped")]
    contaminated = [r for r in records if r.get("contaminated") is True]

    def _rate(rs):
        ev = [r for r in rs if (r.get("l3") or {}).get("evaluable")
              and r.get("contaminated") is not True]
        if not ev:
            return None, 0, 0
        resp = sum(1 for r in ev if r["l3"]["responded"])
        return resp / len(ev), resp, len(ev)

    l2_fail = sum(1 for r in lb + alts if r.get("l2_vigem_submitted") is False)
    l2_missing = sum(1 for r in lb + alts if r.get("l2_vigem_submitted") is None)
    press_rate, n_resp, n_ev = _rate(lb)
    ctrl_rate, n_cresp, n_cev = _rate(controls)
    alt_rate, n_aresp, n_aev = _rate(alts)
    n_contam_resp = sum(1 for r in contaminated
                        if (r.get("l3") or {}).get("responded") is True)

    per_hold = {}
    for r in lb:
        k = str(r.get("hold_ms"))
        d = per_hold.setdefault(k, {"n": 0, "evaluable": 0, "responded": 0, "rate": None})
        d["n"] += 1
        if (r.get("l3") or {}).get("evaluable") and r.get("contaminated") is not True:
            d["evaluable"] += 1
            d["responded"] += 1 if r["l3"]["responded"] else 0
    for d in per_hold.values():
        d["rate"] = round(d["responded"] / d["evaluable"], 4) if d["evaluable"] else None

    skip_reasons = {}
    for r in skipped:
        k = r.get("skip_reason") or "unknown"
        skip_reasons[k] = skip_reasons.get(k, 0) + 1

    alt_names = sorted({r.get("button") for r in alts})
    alt_button = alt_names[0] if len(alt_names) == 1 else (alt_names or None)
    alt_note = None  # spec: alt>LB -> mapping khac UI; alt==control -> nghi (e)
    if alt_rate is not None:
        if ctrl_rate is not None and alt_rate <= ctrl_rate + 0.10:
            alt_note = "alt_matches_background"
        elif press_rate is not None and alt_rate > press_rate + 0.10:
            alt_note = "alt_above_press"
        else:
            alt_note = "alt_similar_to_press"

    best = None
    for k, d in per_hold.items():
        if d["rate"] is not None and d["rate"] >= pass_min and k.isdigit():
            best = int(k) if best is None else min(best, int(k))

    # ---- T1-r6 D-44 metrics -------------------------------------------------
    def _lat_stats(lat_vals):
        vals = sorted(float(v) for v in lat_vals)
        if not vals:
            return {"p50_ms": None, "p90_ms": None, "n": 0}
        return {"p50_ms": round(_med(vals), 1),
                "p90_ms": round(vals[int(0.9 * (len(vals) - 1))], 1),
                "n": len(vals)}

    responders = [r for r in lb if (r.get("l3") or {}).get("responded")
                  and r.get("contaminated") is not True]
    switch_latency = _lat_stats(_record_latency(r) for r in responders
                                if _record_latency(r) is not None)
    evaluable_rate = round(n_ev / len(lb), 4) if lb else None

    per_arm = {a: {"trials": 0, "skipped": 0, "fired": 0, "evaluable": 0,
                   "responded": 0, "gate_changed": 0, "_lat": []}
               for a in ("A", "B", "C", "D", "CONTROL")}
    for r in records:
        arm = r.get("arm") or ("CONTROL" if r.get("kind") == "control" else None)
        if arm not in per_arm:
            continue
        d = per_arm[arm]
        d["trials"] += 1
        if r.get("skipped"):
            d["skipped"] += 1
            continue
        d["fired"] += 1
        if r.get("gate_changed"):
            d["gate_changed"] += 1
        if (r.get("l3") or {}).get("evaluable") and r.get("contaminated") is not True:
            d["evaluable"] += 1
            if r["l3"]["responded"]:
                d["responded"] += 1
                lat = _record_latency(r)
                if lat is not None:
                    d["_lat"].append(lat)
    for d in per_arm.values():
        lats = d.pop("_lat")
        d["response_rate"] = (round(d["responded"] / d["evaluable"], 4)
                              if d["evaluable"] else None)
        d["evaluable_rate"] = (round(d["evaluable"] / d["fired"], 4)
                               if d["fired"] else None)
        st = _lat_stats(lats)
        d["switch_latency_p50_ms"] = st["p50_ms"]
        d["switch_latency_p90_ms"] = st["p90_ms"]

    non_eval_reasons = {}
    for r in records:
        if not r.get("skipped") and not (r.get("l3") or {}).get("evaluable") \
                and r.get("l3") is not None:
            k = r.get("reason") or (r["l3"] or {}).get("reason") or "unknown"
            non_eval_reasons[k] = non_eval_reasons.get(k, 0) + 1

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
            "press_trials": len(lb), "control_trials": len(controls),
            "l2_failures": l2_fail, "l2_missing": l2_missing,
            "evaluable_press": n_ev, "responded": n_resp,
            "response_rate": round(press_rate, 4) if press_rate is not None else None,
            "evaluable_control": n_cev, "control_responded": n_cresp,
            "control_rate": round(ctrl_rate, 4) if ctrl_rate is not None else None,
            "alt_button": alt_button, "alt_trials": len(alts),
            "alt_evaluable": n_aev, "alt_responded": n_aresp,
            "alt_rate": round(alt_rate, 4) if alt_rate is not None else None,
            "alt_note": alt_note,
            "skipped_trials": len(skipped), "skip_reasons": skip_reasons,
            "contaminated_trials": len(contaminated),
            "contaminated_responded": n_contam_resp,
            "per_hold": per_hold, "best_hold_ms": best, "pass_min": pass_min,
            # T1-r6 (D-44): separate rates + latency + per-arm breakdown
            "evaluable_rate": evaluable_rate,
            "false_switch_rate": (round(ctrl_rate, 4)
                                  if ctrl_rate is not None else None),
            "switch_latency": switch_latency,
            "per_arm": per_arm,
            "non_evaluable_reasons": non_eval_reasons}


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
              "evaluable_rate", "control_trials", "evaluable_control",
              "control_responded", "control_rate", "false_switch_rate",
              "switch_latency", "l2_failures", "l2_missing", "best_hold_ms",
              "pass_min", "skipped_trials", "contaminated_trials",
              "contaminated_responded", "alt_button", "alt_trials",
              "alt_evaluable", "alt_responded", "alt_rate", "alt_note"):
        lines.append(f"- {k}: `{s.get(k)}`")
    if s.get("skip_reasons"):
        lines.append(f"- skip_reasons: `{s['skip_reasons']}`")
    if s.get("non_evaluable_reasons"):
        lines.append(f"- non_evaluable_reasons: `{s['non_evaluable_reasons']}`")
    if s.get("per_arm"):
        lines += ["", "## per-arm response (T1-r6)", "",
                  "| arm | trials | fired | evaluable | responded | rate | lat p50 | lat p90 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for a, d in s["per_arm"].items():
            if not d["trials"]:
                continue
            lines.append(f"| {a} | {d['trials']} | {d['fired']} | {d['evaluable']} "
                         f"| {d['responded']} | {d['response_rate']} "
                         f"| {d['switch_latency_p50_ms']} "
                         f"| {d['switch_latency_p90_ms']} |")
    lines += ["", "## per-hold_ms response (LB)", "",
              "| hold_ms | n | evaluable | responded | rate |",
              "|---|---|---|---|---|"]
    for h, d in sorted((s.get("per_hold") or {}).items()):
        lines.append(f"| {h} | {d['n']} | {d['evaluable']} | {d['responded']} | {d['rate']} |")
    lines += ["", "## records", "",
              "| i | kind | arm | btn | hold | L1 | L2 | jump | responded | ctx | flags |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        l3 = r.get("l3") or {}
        ctx = r.get("defense_context") or {}
        ctx_s = (f"{ctx.get('phase')} d={ctx.get('dist_marker_ball')}"
                 if ctx else "")
        flags = " ".join(x for x in (
            "contaminated" if r.get("contaminated") else None,
            f"skip:{r.get('skip_reason')}" if r.get("skipped") else None) if x)
        lines.append(f"| {r.get('i')} | {r.get('kind')} | {r.get('arm') or '-'} "
                     f"| {r.get('button') or '-'} "
                     f"| {r.get('hold_ms')} | {r.get('l1_command_issued')} "
                     f"| {r.get('l2_vigem_submitted')} | {l3.get('jump')} "
                     f"| {l3.get('responded')} | {ctx_s} | {flags} |")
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


class KbMonitor:
    """~30 Hz GetAsyncKeyState poller -> kb_log.jsonl (T1-r2 contamination).

    A human was at the machine during the FAIL_L3 run, so stray keys are a
    live hypothesis (b). Every poll logs a {"t","wall","vk"} row per
    currently-down VK (t on the same perf_counter clock as t_cmd), and keeps
    the same rows in self.events for trial_contaminated(). Windows-only;
    callers treat construction/start as best-effort (kb=None on failure).
    """
    POLL_HZ = 30.0

    def __init__(self, out_path, t0=None):
        self.out_path = Path(out_path)
        self.t0 = time.perf_counter() if t0 is None else t0
        self.events = []
        self._stop = threading.Event()
        self._thread = None

    def _poll_once(self):
        import ctypes
        gaks = ctypes.windll.user32.GetAsyncKeyState
        t = time.perf_counter() - self.t0
        wall = time.strftime("%H:%M:%S")
        for vk in range(1, 0xFF):
            if gaks(vk) & 0x8000:
                self.events.append({"t": round(t, 3), "wall": wall, "vk": vk})

    def _run(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("w", encoding="utf-8") as fp:
            while not self._stop.is_set():
                tick, n0 = time.perf_counter(), len(self.events)
                try:
                    self._poll_once()
                except Exception:
                    pass
                for ev in self.events[n0:]:
                    fp.write(json.dumps(ev, ensure_ascii=False) + "\n")
                fp.flush()
                time.sleep(max(0.005, 1.0 / self.POLL_HZ
                               - (time.perf_counter() - tick)))

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="kb-monitor")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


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
    ap.add_argument("--condition", choices=("none", "defense"), default="none",
                    help="gate press trials on radar context: 'defense' requires ball "
                         "on own half + dist(marker,ball)>%.2f (T1-r2)" % DEF_MIN_DIST)
    ap.add_argument("--condition-wait", type=float, default=CTX_WAIT_S,
                    help="max seconds per press trial to wait for the context")
    ap.add_argument("--ball-zone-x-max", type=float, default=1.0,
                    help="T1-r4 marker-tracking: ball must be within this distance "
                         "(0..0.5) of the own goal line on the x-axis to pass the "
                         "defense gate. Default 1.0 = no zone restriction. Set to "
                         "e.g. 0.35 to require ball deep in own half (danger zone).")
    ap.add_argument("--min-ball-velocity", type=float, default=0.0,
                    help="T1-r5 moving-ball: ball.x range (p90-p10) across the window "
                         "must exceed this (radar-frac) to pass the gate. Default 0.0 = "
                         "no moving-ball check. Set to e.g. 0.05 to require ball moving. "
                         "AND-combines with --ball-zone-x-max if both are set.")
    ap.add_argument("--alt-button", choices=sorted(BUTTON_BY_NAME), default=None,
                    help="also probe this shoulder button through the same L3 eval "
                         "(T1-r2: separate rate in the report)")
    ap.add_argument("--alt-reps", type=int, default=5,
                    help="alt-button trials in the run (spec: 5)")
    ap.add_argument("--alt-hold", type=int, default=None,
                    help="hold_ms for alt-button trials (default: middle of --holds)")
    ap.add_argument("--design", choices=("legacy", "factorial"), default="legacy",
                    help="T1-r6 (D-44): 'factorial' = 2x2 {gate-recheck x hold} "
                         "arms A/B/C/D + control arm; 'legacy' = --holds/--reps")
    ap.add_argument("--seed", type=int, default=None,
                    help="factorial RNG seed for arm order (default: derived "
                         "from time; always recorded in meta)")
    ap.add_argument("--arm-reps", type=int, default=10,
                    help="factorial: press trials per arm (D-44: 10)")
    ap.add_argument("--factorial-controls", type=int, default=5,
                    help="factorial: no-press control trials (D-44: 5)")
    ap.add_argument("--factorial-holds", default="200,400",
                    help="factorial: the two hold_ms levels (D-44: 200,400)")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.resume or args.out or (REPO / "out" / "fc" / f"actuator_test_{ts}"))
    meta = {"argv": sys.argv[1:], "started": ts, "jump_thresh": args.jump_thresh,
            "holds": args.holds, "reps": args.reps, "controls": args.controls,
            "spacing": args.spacing, "no_press": args.no_press, "title": args.title,
            "condition": args.condition, "condition_wait": args.condition_wait,
            "alt_button": args.alt_button, "alt_reps": args.alt_reps,
            "alt_hold": args.alt_hold, "kb_monitor": None,
            "design": args.design, "seed": args.seed, "arm_reps": args.arm_reps,
            "factorial_controls": args.factorial_controls,
            "factorial_holds": args.factorial_holds,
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
    samples = []           # {"t","ok","marker","ball","own"} -- light, whole run
    crops = []             # (t, bgr crop) -- heavy, pruned to ~last 4 s
    records = []
    tracker = SwitchTracker()   # T-106 diagnostic ring (never feeds verdicts)
    pad = None
    kb = None
    t0 = time.perf_counter()

    def _sample_once():
        frame = cap.grab()
        if frame is None:
            return None
        res = radar_extract(frame, box=RADAR_BOX)
        t = time.perf_counter() - t0
        mk = pick_marker(res["blobs"], res.get("ball")) if res.get("ok") else None
        own = [{"x": b["x"], "y": b["y"]} for b in res.get("blobs") or ()
               if b.get("cls") == "own"] if res.get("ok") else []
        samples.append({"t": t, "ok": bool(res.get("ok")), "marker": mk,
                        "ball": res.get("ball") if res.get("ok") else None,
                        "own": own})
        # T-106: camera reference = own-team centroid (most stable), else ball
        ref = None
        if res.get("ok"):
            if len(own) >= 3:
                ref = {"x": _med(b["x"] for b in own),
                       "y": _med(b["y"] for b in own)}
            elif res.get("ball"):
                ref = res["ball"]
        tracker.push(t, mk, ok=bool(res.get("ok")), ref=ref)
        crops.append((t, cv2.cvtColor(crop_radar(frame, RADAR_BOX), cv2.COLOR_RGB2BGR)))
        if len(crops) > 6 * args.poll_hz + 8:
            del crops[: len(crops) - int(6 * args.poll_hz)]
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
        return (best[0], best[1]) if best is not None else (None, None)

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
        if args.design == "factorial":
            seed = args.seed if args.seed is not None else int(time.time())
            fholds = tuple(int(h) for h in args.factorial_holds.split(",")
                           if h.strip())
            sched = build_factorial_schedule(arm_reps=args.arm_reps,
                                             n_controls=args.factorial_controls,
                                             holds=fholds, seed=seed)
            meta["seed"] = seed          # materialised seed -> reproducible
            meta["design"] = "factorial_2x2"
        else:
            sched = build_schedule(holds, args.reps,
                                   args.controls if not args.no_press else args.controls,
                                   alt_button=args.alt_button, alt_reps=args.alt_reps,
                                   alt_hold=args.alt_hold)
        if args.no_press:
            sched = [{"kind": "control", "hold_ms": None} for _ in sched]

        rec_fp = (out_dir / "records.jsonl")
        out_dir.mkdir(parents=True, exist_ok=True)
        last_cmd = -1e9
        match_deadline = time.perf_counter() + args.wait_match
        BTN = {name: getattr(vg.XUSB_BUTTON, attr)
               for name, attr in BUTTON_BY_NAME.items()} if vg else {}

        try:
            kb = KbMonitor(out_dir / "kb_log.jsonl", t0=t0)
            kb.start()
            meta["kb_monitor"] = "kb_log.jsonl"
        except Exception as exc:
            kb = None
            meta["notes"].append(f"kb monitor unavailable: {exc!r}")

        with rec_fp.open("w", encoding="utf-8") as rfp:
            def _emit_skip(rec):
                finalize_trial(rec)
                records.append(rec)
                rfp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rfp.flush()
                print(f"[act] {rec['i']}/{len(sched)} {rec['kind']} "
                      f"{rec.get('button') or '-'} arm={rec.get('arm') or '-'} "
                      f"SKIPPED: {rec['skip_reason']}", flush=True)

            for idx, trial in enumerate(sched, 1):
                # re-verify the match is still on; if lost, wait again (bounded)
                if not _valid(_sample_once()):
                    print(f"[act] trial {idx}: radar lost, re-waiting match", flush=True)
                    if not _wait_match(max(30.0, match_deadline - time.perf_counter())):
                        meta["notes"].append(f"match lost before trial {idx}; partial run")
                        break
                while time.perf_counter() - t0 - last_cmd < args.spacing:
                    _pump(0.05)

                btn_name = trial.get("button") or "LB"
                rec = new_record(idx, trial)

                # --condition defense: only press when the context licenses a
                # visible switch; wait up to --condition-wait s, else skip.
                if args.condition == "defense":
                    if trial["kind"] == "press":
                        ctx, deadline = None, time.perf_counter() + args.condition_wait
                        while True:
                            ctx = defense_context(samples, time.perf_counter() - t0,
                                                  ball_zone_x_max=args.ball_zone_x_max,
                                                  min_ball_velocity=args.min_ball_velocity)
                            if ctx["ok"] or time.perf_counter() >= deadline:
                                break
                            _pump(0.1)
                        rec["defense_context"] = ctx
                        t_decide = time.perf_counter() - t0
                        rec["t_decide"] = round(t_decide, 3)
                        rec["t_gate"] = rec["t_decide"]
                        rec["gate_at_decide"] = ctx
                        rec["kinematics_decide"] = ball_kinematics(samples, t_decide)
                        if not ctx["ok"]:
                            rec["skipped"] = True
                            rec["skip_reason"] = f"condition_timeout:{ctx['reason']}"
                            _emit_skip(rec)
                            continue
                    else:  # controls: unconditioned per spec, but record the context
                        rec["defense_context"] = defense_context(
                            samples, time.perf_counter() - t0)
                        rec["gate_at_decide"] = rec["defense_context"]

                # T1-r6 (D-44): keydown-time gate snapshot — always instrumented
                # for press trials under --condition defense, ENFORCED only on
                # recheck arms (B/D): a failed re-check vetoes the press with
                # the same fail-closed reason code, just a later timestamp.
                if trial["kind"] == "press" and args.condition == "defense":
                    t_pre = time.perf_counter() - t0
                    ctx2 = defense_context(samples, t_pre,
                                           ball_zone_x_max=args.ball_zone_x_max,
                                           min_ball_velocity=args.min_ball_velocity)
                    rec["gate_at_keydown"] = ctx2
                    rec["kinematics_keydown"] = ball_kinematics(samples, t_pre)
                    rec["gate_changed"] = gate_changed(rec["gate_at_decide"], ctx2)
                    if trial.get("recheck"):
                        rec["t_gate"] = round(t_pre, 3)
                        skip = recheck_skip_reason(ctx2)
                        if skip is not None:
                            rec["skipped"] = True
                            rec["skip_reason"] = skip
                            _emit_skip(rec)
                            continue

                t_cmd = time.perf_counter() - t0
                rec["t_cmd"] = round(t_cmd, 3)
                if rec["t_decide"] is None:
                    rec["t_decide"] = rec["t_cmd"]
                if rec["t_gate"] is None:
                    rec["t_gate"] = rec["t_decide"]
                if rec["kinematics_decide"] is None:
                    rec["kinematics_decide"] = ball_kinematics(samples, t_cmd)
                if rec["kinematics_keydown"] is None:
                    rec["kinematics_keydown"] = ball_kinematics(samples, t_cmd)
                if trial["kind"] == "press":
                    rec["l1_command_issued"] = True
                    try:
                        pad.reset()
                        pad.press_button(button=BTN[btn_name])
                        pad.update()
                        rec["t_keydown"] = round(time.perf_counter() - t0, 3)
                        tracker.mark_event(rec["t_keydown"], "keydown")
                        time.sleep(trial["hold_ms"] / 1000.0)
                        pad.reset()
                        pad.update()
                        rec["t_keyup"] = round(time.perf_counter() - t0, 3)
                        tracker.mark_event(rec["t_keyup"], "keyup")
                        rec["l2_vigem_submitted"] = True
                    except Exception as exc:  # ViGEm/driver failure = layer 2
                        rec["l2_vigem_submitted"] = False
                        rec["l2_error"] = repr(exc)
                last_cmd = time.perf_counter() - t0
                # D-44: observe post-keydown through AFTER3 (~3.65 s) for EVERY
                # trial, switch detected or not (covers the >=1 s rule).
                _pump(max(AFTER3_WIN[1] + 0.15, CONTAM_POST_S + 0.05))

                rec["l3"] = l3_evaluate(samples, t_cmd, jump_thresh=args.jump_thresh)
                # T-106 diagnostic tracker around the keydown (t_cmd for
                # controls): observes + records only, never feeds the verdict.
                t_anchor = (rec["t_keydown"] if rec["t_keydown"] is not None
                            else t_cmd)
                apply_tracker_result(
                    rec,
                    tracker_evaluate(
                        tracker.snapshot(t_anchor),
                        t_keydown=rec["t_keydown"],
                        pressed=(trial["kind"] == "press"
                                 and rec["l2_vigem_submitted"] is True),
                        l3=rec["l3"]))
                finalize_trial(rec)
                rec["contaminated"] = (trial_contaminated(kb.events, t_cmd)
                                       if kb is not None else None)
                # audit #6: the "after" PNG moves into the LATER window (~+3 s)
                # so the marker reflects the rebind (t35 class of gap).
                for tag, dt in (("before", -1.0), ("after", AFTER3_WIN[0] + 0.5)):
                    ct, img = _crop_near(t_cmd + dt)
                    if img is not None:
                        name = f"t{idx:03d}_{trial['kind']}_{trial['hold_ms']}_{tag}.png"
                        cv2.imwrite(str(out_dir / name), img)
                        rec[f"png_{tag}"] = name
                        if tag == "after":
                            rec["t_frame_capture"] = round(ct, 3)
                records.append(rec)
                rfp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rfp.flush()
                print(f"[act] {idx}/{len(sched)} {trial['kind']} "
                      f"{btn_name if trial['kind'] == 'press' else '-'} "
                      f"arm={trial.get('arm') or '-'} hold={trial['hold_ms']} "
                      f"L2={rec['l2_vigem_submitted']} "
                      f"jump={rec['l3'].get('jump')} resp={rec['l3'].get('responded')} "
                      f"contam={rec['contaminated']}", flush=True)

        summary = summarize(records)
        meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return _finish(records, summary, 0)
    except KeyboardInterrupt:
        meta["notes"].append("interrupted")
        return _finish(records, {}, 4, verdict="INTERRUPTED")
    finally:
        try:
            if kb is not None:
                kb.stop()
        except Exception:
            pass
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
