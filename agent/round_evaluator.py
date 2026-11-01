"""Round evaluator — turn one finished bot round dir into a metrics report + G1/G2
verdicts so the supervisor loop can decide promote/continue/park without hand-parsing
logs (job T-107, GPT consult docs/gpt_consult_upgrade_loop_20261101.md §1-2).

Reads (READ-ONLY — never writes into the evidence dir):
  <round>/episode.jsonl   per gated frame: {i,t,buttons[],held[],lt,rt,lx,ly,gate,lat_ms}
  <round>/probs.jsonl     {i,t,lat_ms,p[21],lx_raw,ly_raw}             (optional)
  <round>/radar.jsonl     {i,t,ok,n,blobs[{x,y,area,r,g,b,cls}]}       (optional, --radar-log)
  <round>/records.jsonl | trials.jsonl | tracker.jsonl                (optional trials)
  <round>/phases/phase_log.jsonl                                      (optional)
  <round>/meta.json, <round>/summary.json                             (optional)
  stdout logs: <name>.stdout.log, <name>_stdout.log beside the dir, or *.log inside it.

Two verdicts:
  G1  data health     PASS | FAIL | NOT_EVALUABLE  -- can this evidence be trusted?
  G2  in-match perf   PASS | FAIL | SKIPPED        -- only runs when the round was
      actually IN_MATCH with acceptable data quality.

    python -m agent.round_evaluator out/fc/bot_round_X [--json out.json]
    python -m agent.round_evaluator --aggregate dir1 dir2 ... [--json out.json]

IN_MATCH semantics mirror agent/matchmaker_fsm.py: a frame is 'live' when the recorded
radar says ok=True AND a cls=="marker" blob (the yellow '+' cursor) is present; the
pitch gate alone cannot confirm it (menu greens leak through -- play_bc_pad.py:362).
Hysteresis of IN_MATCH_STABLE (2) frames applies on both edges, same rule as the FSM.

Pure stdlib on purpose: importable and testable without torch/cv2/vgamepad, like
agent/defense_controller.py / agent/matchmaker_fsm.py. The T-106 tracker contract
(TRACKER_RECORD_KEYS) is imported from agent/actuator_test.py so this module tracks
the contract automatically; a literal fallback keeps it standalone-importable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

try:                                   # the T-106 record contract, single source
    from agent.actuator_test import TRACKER_RECORD_KEYS as _TRK
except Exception:                      # pragma: no cover - flat/standalone import
    try:
        from actuator_test import TRACKER_RECORD_KEYS as _TRK
    except Exception:
        _TRK = None
TRACKER_RECORD_KEYS = tuple(_TRK) if _TRK else (
    "tracker_version", "pre_window", "post_window", "samples_observed",
    "gap_ms", "switch_candidate", "switch_confidence", "switch_origin",
    "censored_reason", "evaluable")

SCHEMA_VERSION = 1

# ------------------------------------------------------------------ contract
# Episode rows written by play_bc_pad.py:436 -- the base record contract every
# frame row must satisfy (record completeness check).
EPISODE_REQUIRED = {"i": "int", "t": "num", "buttons": "list", "held": "list",
                    "lt": "num", "rt": "num", "lx": "num", "ly": "num",
                    "gate": "num", "lat_ms": "num"}

SWITCH_BUTTON = "LEFT_SHOULDER"          # LB = the player-switch button
LB_ALIASES = {"LB", "LEFT_SHOULDER"}

# ---------------------------------------------------------------- thresholds
# Named at module top so the supervisor can tune the gates without hunting code.
MONO_EPS_S = 1e-6            # t regression smaller than this is float noise
SAME_CLOCK_WARN_S = 0.5      # median |t_aux - t_episode| beyond = different clock
GAP_WARN_S = 1.0             # consecutive-row dt counted as a frame gap
IN_MATCH_STABLE = 2          # hysteresis frames to enter/exit IN_MATCH (FSM parity)
MIN_IN_MATCH_S = 10.0        # shorter in-match evidence -> G2 cannot judge play
MIN_MATCH_AVAIL = 0.20       # G2: share of frames verifiably IN_MATCH
RADAR_MIN_COVER = 0.50       # G2 data-quality floor: radar rows per episode frame
STUCK_MIN_S = 4.0            # identical command sustained this long = stuck
MAX_STUCK_RATIO = 0.25       # G2: tolerated stuck-frame share
MIN_SWITCH_PROXY = 0.50      # G2: tracker-confirmed / evaluable LB presses
DEF_RECOVERY_S = 5.0         # possession regained within this window = recovery
HOLD_BIN_EDGES = (0.1, 0.3, 0.5, 1.0, 2.0, 5.0)   # hold-duration histogram edges (s)
AGGREGATE_MIN_ROUNDS = 3     # >=3 valid rounds before cross-round claims (spec)
TRACKER_FILES = ("records.jsonl", "trials.jsonl", "tracker.jsonl")


# ------------------------------------------------------------------- helpers
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _load_jsonl(path: Path) -> tuple[list[dict], int]:
    """All parsed object rows + count of lines that did not parse as an object."""
    rows, bad = [], 0
    if not path.exists():
        return rows, bad
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _nm(reason: str) -> dict:
    return {"status": "NOT_MEASURED", "reason": reason}


def _mv(value, **extra) -> dict:
    out = {"status": "MEASURED", "value": value}
    out.update(extra)
    return out


def _pct(vals: list[float], p: float):
    """Linear-interpolation percentile (numpy 'linear' method)."""
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    k = (len(xs) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(xs[int(k)], 4)
    return round(xs[f] * (c - k) + xs[c] * (k - f), 4)


def _find_stdout_logs(round_dir: Path) -> list[Path]:
    """The runner's stdout is a SIBLING of the round dir in two historical spellings
    (<name>.stdout.log and <name>_stdout.log); also accept *.log inside the dir."""
    name = round_dir.name
    cands = [round_dir.parent / f"{name}.stdout.log",
             round_dir.parent / f"{name}_stdout.log"]
    if round_dir.is_dir():
        cands += sorted(round_dir.glob("*.log"))
        cands += sorted(round_dir.glob("*stdout*"))
    seen, out = set(), []
    for c in cands:
        if c.is_file() and c.resolve() not in seen:
            seen.add(c.resolve())
            out.append(c)
    return out


def _schema_bad(row: dict) -> list[str]:
    """Missing/wrong-typed base-contract keys on one episode row."""
    errs = []
    for k, kind in EPISODE_REQUIRED.items():
        if k not in row:
            errs.append(f"missing:{k}")
            continue
        v = row[k]
        ok = (isinstance(v, int) and not isinstance(v, bool)) if kind == "int" else \
            (_num(v) if kind == "num" else isinstance(v, list))
        if not ok:
            errs.append(f"type:{k}")
    return errs


def _monotonic_regressions(rows: list[dict]) -> list[dict]:
    """Index pairs where the shared perf_counter clock went backwards."""
    out = []
    prev_t = None
    for r in rows:
        t = r.get("t")
        if not _num(t):
            continue
        if prev_t is not None and t < prev_t - MONO_EPS_S:
            out.append({"i": r.get("i"), "t": t, "t_prev": prev_t})
        prev_t = t
    return out


def _clock_offset(ep_by_i: dict, aux_rows: list[dict]) -> dict:
    """Median |t_aux - t_episode| over i-matched rows: ~0 when both files share the
    perf_counter clock, >>0 when a different clock origin leaked in."""
    deltas = [a["t"] - ep_by_i[a["i"]]["t"] for a in aux_rows
              if _num(a.get("t")) and a.get("i") in ep_by_i]
    return {"matched": len(deltas),
            "median_offset_s": _pct([abs(d) for d in deltas], 50) if deltas else None}


def _runs(flags: list[bool]):
    """Yield (start_idx, end_idx_inclusive) of every maximal True run."""
    i, n = 0, len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        yield i, j
        i = j + 1


def _in_match_mask(live: list[bool], stable: int = IN_MATCH_STABLE) -> list[bool]:
    """FSM-parity hysteresis: enter IN_MATCH after `stable` consecutive live frames,
    leave after `stable` consecutive non-live. A lone blip never opens a segment."""
    state, pend = False, 0
    out = []
    for f in live:
        if f == state:
            pend = 0
        else:
            pend += 1
            if pend >= stable:
                state, pend = not state, 0
        out.append(state)
    return out


def _command_key(r: dict):
    """What the pad actually held this frame: buttons commanded down (the union of
    the pressed + min-hold sets) plus sticks/triggers. held[] alone is bookkeeping,
    so a press flowing into its hold reads as ONE continuous command."""
    btns = sorted(set(r.get("buttons") or ()) | set(r.get("held") or ()))
    return (tuple(btns), round(float(r.get("lx") or 0), 2),
            round(float(r.get("ly") or 0), 2),
            round(float(r.get("lt") or 0), 2), round(float(r.get("rt") or 0), 2))


def _run_duration(rows: list[dict], a: int, b: int, med_dt: float) -> float:
    """Wall seconds the run [a..b] held: last-frame t minus first-frame t, plus the
    dt at which the run ended (next row's arrival, or median dt at EOF)."""
    dur = rows[b]["t"] - rows[a]["t"]
    tail = (rows[b + 1]["t"] - rows[b]["t"]) if b + 1 < len(rows) else med_dt
    return dur + max(tail, 0.0)


def _bin_label(dur: float) -> str:
    lo = 0.0
    for e in HOLD_BIN_EDGES:
        if dur < e:
            return f"<{e}" if lo == 0.0 else f"{lo}-{e}"
        lo = e
    return f">={HOLD_BIN_EDGES[-1]}"


_POSSESSION = {"home": "home", "own": "home", "us": "home", "ally": "home",
               "away": "away", "opp": "away", "them": "away", "enemy": "away",
               "none": "none", "neutral": "none", "loose": "none"}


def _possession_of(r: dict):
    v = r.get("possession")
    if v is None and isinstance(r.get("state"), dict):
        v = r["state"].get("possession")
    if isinstance(v, str):
        return _POSSESSION.get(v.strip().lower())
    return None


def _score_of(r: dict):
    """Explicit scoreboard evidence only: a 'score' field as {home,away} or 'a-b'."""
    v = r.get("score")
    if v is None and isinstance(r.get("state"), dict):
        v = r["state"].get("score")
    if isinstance(v, dict) and _num(v.get("home")) and _num(v.get("away")):
        return float(v["home"]), float(v["away"])
    if isinstance(v, str):
        parts = v.replace(":", "-").split("-")
        if len(parts) == 2 and all(p.strip().isdigit() for p in parts):
            return float(parts[0]), float(parts[1])
    return None


def _lb_press_events(rows: list[dict]) -> list[dict]:
    """One event per contiguous LEFT_SHOULDER run in the episode stream. The first
    row of the run that carries T-106 tracker keys donates them to the event --
    jump_max/l3/response fields are deliberately ignored (spec: tracker only)."""
    events, cur = [], None
    for r in rows:
        down = SWITCH_BUTTON in set(r.get("buttons") or ()) | set(r.get("held") or ())
        if down and cur is None:
            cur = {"t": r.get("t"), "i": r.get("i"), "tracker": None, "row": r}
            events.append(cur)
        elif not down:
            cur = None
        if cur is not None and cur["tracker"] is None and \
                any(k in r for k in TRACKER_RECORD_KEYS):
            tr = {k: r.get(k) for k in TRACKER_RECORD_KEYS}
            if isinstance(r.get("tracker"), dict):
                tr["first_change_latency_ms"] = r["tracker"].get("first_change_latency_ms")
            elif _num(r.get("first_change_latency_ms")):
                tr["first_change_latency_ms"] = r["first_change_latency_ms"]
            cur["tracker"] = tr
    return events


def _lb_press_from_records(recs: list[dict]) -> list[dict]:
    """Trial-style rows (actuator records.jsonl): kind=press, button LB."""
    out = []
    for r in recs:
        if r.get("kind") != "press":
            continue
        btn = str(r.get("button") or "").upper()
        if btn not in LB_ALIASES:
            continue
        tr = {k: r.get(k) for k in TRACKER_RECORD_KEYS}
        if isinstance(r.get("tracker"), dict):
            tr["first_change_latency_ms"] = r["tracker"].get("first_change_latency_ms")
        out.append({"t": r.get("t_cmd") or r.get("t"), "i": r.get("i"),
                    "tracker": tr, "row": r})
    return out


# ------------------------------------------------------------- per-file loads
def _load_round(round_dir: Path) -> dict:
    ep, ep_bad = _load_jsonl(round_dir / "episode.jsonl")
    probs, probs_bad = _load_jsonl(round_dir / "probs.jsonl")
    radar, radar_bad = _load_jsonl(round_dir / "radar.jsonl")
    recs, recs_bad = [], 0
    rec_sources = []
    for name in TRACKER_FILES:
        rows, bad = _load_jsonl(round_dir / name)
        if rows or (round_dir / name).exists():
            recs += rows
            recs_bad += bad
            rec_sources.append(name)
    phase_log, _ = _load_jsonl(round_dir / "phases" / "phase_log.jsonl")
    dc_log, _ = _load_jsonl(round_dir / "dc_log.jsonl")
    return {"ep": ep, "ep_bad": ep_bad, "probs": probs, "probs_bad": probs_bad,
            "radar": radar, "radar_bad": radar_bad, "records": recs,
            "records_bad": recs_bad, "record_sources": rec_sources,
            "phase_log": phase_log, "dc_log": dc_log,
            "meta": _load_json(round_dir / "meta.json"),
            "summary": _load_json(round_dir / "summary.json"),
            "stdout_logs": _find_stdout_logs(round_dir)}


# ----------------------------------------------------------------- evaluation
def evaluate_round(round_dir) -> dict:
    """Full G1/G2 evaluation of one round dir. Read-only: opens every artefact for
    reading only; the returned dict is JSON-serialisable."""
    d = Path(round_dir)
    rep = {"schema_version": SCHEMA_VERSION, "round": str(d), "name": d.name,
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "constants": {"IN_MATCH_STABLE": IN_MATCH_STABLE,
                         "MIN_IN_MATCH_S": MIN_IN_MATCH_S,
                         "MIN_MATCH_AVAIL": MIN_MATCH_AVAIL,
                         "RADAR_MIN_COVER": RADAR_MIN_COVER,
                         "STUCK_MIN_S": STUCK_MIN_S,
                         "MAX_STUCK_RATIO": MAX_STUCK_RATIO,
                         "MIN_SWITCH_PROXY": MIN_SWITCH_PROXY},
           "inputs": {}, "g1": {}, "metrics": {}, "g2": {}}
    if not d.is_dir():
        rep["g1"] = {"verdict": "NOT_EVALUABLE", "reasons": ["round dir missing"],
                     "checks": {}}
        rep["g2"] = {"verdict": "SKIPPED", "reasons": ["g1_not_pass"], "checks": {}}
        return rep

    L = _load_round(d)
    ep, probs, radar, recs = L["ep"], L["probs"], L["radar"], L["records"]
    rep["inputs"] = {
        "episode_rows": len(ep), "episode_bad_lines": L["ep_bad"],
        "probs_rows": len(probs), "radar_rows": len(radar),
        "record_rows": len(recs), "record_sources": L["record_sources"],
        "phase_log_rows": len(L["phase_log"]), "dc_log_rows": len(L["dc_log"]),
        "meta": L["meta"] is not None, "summary": L["summary"] is not None,
        "stdout_logs": [p.name for p in L["stdout_logs"]]}

    # ---------------- G1 checks ----------------
    reasons, checks = [], {}

    if not (d / "episode.jsonl").exists():
        rep["g1"] = {"verdict": "NOT_EVALUABLE",
                     "reasons": ["episode.jsonl missing"], "checks": checks}
        rep["g2"] = {"verdict": "SKIPPED", "reasons": ["g1_not_pass"], "checks": {}}
        return rep
    if not ep:
        rep["g1"] = {"verdict": "NOT_EVALUABLE" if L["ep_bad"] == 0 else "FAIL",
                     "reasons": ["episode.jsonl has no usable rows"],
                     "checks": checks}
        rep["g2"] = {"verdict": "SKIPPED", "reasons": ["g1_not_pass"], "checks": {}}
        return rep

    bad_rows, err_samples = 0, []
    for r in ep:
        errs = _schema_bad(r)
        if errs:
            bad_rows += 1
            if len(err_samples) < 5:
                err_samples.append({"i": r.get("i"), "errors": errs})
    aux_bad = L["probs_bad"] + L["radar_bad"] + L["records_bad"]
    checks["schema"] = {"ok": bad_rows == 0 and L["ep_bad"] == 0 and aux_bad == 0,
                        "rows": len(ep), "bad_rows": bad_rows,
                        "unparseable_lines": L["ep_bad"],
                        "aux_unparseable_lines": aux_bad, "errors": err_samples}
    if bad_rows or L["ep_bad"] or aux_bad:
        reasons.append(f"episode schema: {bad_rows} bad rows + "
                       f"{L['ep_bad']} unparseable lines"
                       + (f" (+{aux_bad} bad aux lines)" if aux_bad else ""))

    ep_regs = _monotonic_regressions(ep)
    aux = {"probs": probs, "radar": radar}
    ep_by_i = {r["i"]: r for r in ep if _num(r.get("t")) and _num(r.get("i"))}
    clock_offsets, aux_regs = {}, 0
    clock_mismatch = False
    for name, rows in aux.items():
        if not rows:
            continue
        aux_regs += len(_monotonic_regressions(rows))
        off = _clock_offset(ep_by_i, rows)
        clock_offsets[name] = off
        if off["median_offset_s"] is not None and \
                off["median_offset_s"] > SAME_CLOCK_WARN_S:
            clock_mismatch = True
    regs = len(ep_regs) + aux_regs
    checks["timestamps"] = {"ok": regs == 0 and not clock_mismatch,
                            "regressions": regs,
                            "regression_samples": ep_regs[:5],
                            "same_clock": not clock_mismatch,
                            "clock_offsets": clock_offsets,
                            "aux_regressions": aux_regs}
    if regs:
        reasons.append(f"timestamp regressions: {regs}")
    if clock_mismatch:
        reasons.append("aux file on a different clock (median |dt| "
                       f">{SAME_CLOCK_WARN_S}s)")

    banners = 0
    for lp in L["stdout_logs"]:
        try:
            banners += lp.read_text(encoding="utf-8", errors="replace") \
                .count("[pad] policy=")
        except OSError:
            pass
    meta_pad = bool((L["meta"] or {}).get("pad"))
    owners = banners if banners else (1 if meta_pad else 0)
    checks["pad_lifecycle"] = {
        "ok": owners <= 1, "owners": owners, "flagged": owners > 1,
        "evidence": ([f"{len(L['stdout_logs'])} stdout log(s), "
                      f"{banners} [pad] policy= banner(s)"]
                     + (["meta.json pad field"] if meta_pad else [])
                     + ([] if (banners or meta_pad) else
                        ["no pad-owner evidence found"]))}
    if owners > 1:
        reasons.append(f"pad lifecycle: {owners} VX360 owners (>1)")

    trk_bearing, trk_incomplete, trk_ex = [], 0, []
    for src, rows in (("episode", ep), ("records", recs)):
        for r in rows:
            if any(k in r for k in TRACKER_RECORD_KEYS):
                trk_bearing.append(r)
                missing = [k for k in TRACKER_RECORD_KEYS if k not in r]
                if missing:
                    trk_incomplete += 1
                    if len(trk_ex) < 5:
                        trk_ex.append({"src": src, "i": r.get("i"),
                                       "missing": missing})
    checks["record_completeness"] = {
        "ok": trk_incomplete == 0, "tracker_records": len(trk_bearing),
        "incomplete": trk_incomplete, "examples": trk_ex,
        "contract": list(TRACKER_RECORD_KEYS)}
    if trk_incomplete:
        reasons.append(f"tracker contract: {trk_incomplete} incomplete records")

    g1 = "FAIL" if reasons else "PASS"
    rep["g1"] = {"verdict": g1, "reasons": reasons, "checks": checks}

    # ---------------- metrics ----------------
    ts = [r["t"] for r in ep]
    dts = [b - a for a, b in zip(ts, ts[1:])]
    med_dt = _pct(dts, 50) or 0.0
    span = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    gaps = [(i, dt) for i, dt in enumerate(dts) if dt > GAP_WARN_S]
    iseq = [r["i"] for r in ep if isinstance(r.get("i"), int)]
    missing_i = (max(iseq) - min(iseq) + 1 - len(iseq)) if iseq else 0
    gate_pitch = sum(1 for r in ep if r.get("gate") == 1) / len(ep) * 100.0
    metrics = {
        "frames": len(ep), "seconds": round(span, 2),
        "fps": round(len(ep) / span, 2) if span > 0 else None,
        "gate_pitch_pct": round(gate_pitch, 1),
        "frame_gaps": {"dt_median_s": round(med_dt, 4),
                       "dt_max_s": round(max(dts), 4) if dts else 0.0,
                       "dt_max_at_t": round(ts[dts.index(max(dts)) + 1], 3)
                       if dts else None,
                       "gaps_over_warn": len(gaps), "warn_s": GAP_WARN_S,
                       "missing_i": max(0, missing_i)}}

    # radar coverage --------------------------------------------------
    radar_by_i = {r["i"]: r for r in radar if _num(r.get("i"))}
    matched = [radar_by_i[r["i"]] for r in ep if r.get("i") in radar_by_i]
    ok_rows = [r for r in matched if r.get("ok")]
    if not radar:
        cov = _nm("no radar.jsonl (runner needs --radar-log)")
    elif not matched:
        cov = _nm("radar.jsonl present but no rows align to episode i")
    else:
        cov = _mv(round(len(matched) / len(ep), 4))
    metrics["radar"] = {"rows": len(radar), "matched_rows": len(matched),
                        "ok_rows": len(ok_rows), "coverage": cov,
                        "ok_frac": (round(len(ok_rows) / len(matched), 4)
                                    if matched else None)}

    # IN_MATCH segmentation (radar marker = FSM 'live') ---------------
    if cov["status"] != "MEASURED":
        match_av = _nm("no radar marker evidence; gate=1 cannot confirm "
                       "IN_MATCH (menu greens pass the pitch gate)")
        in_mask = [False] * len(ep)
        n_seg = 0
    else:
        live = [bool((rr := radar_by_i.get(r.get("i"))) and rr.get("ok")
                     and any(b.get("cls") == "marker" for b in rr.get("blobs") or ()))
                for r in ep]
        in_mask = _in_match_mask(live)
        n_seg = sum(1 for _ in _runs(in_mask))
        match_av = _mv(round(sum(in_mask) / len(ep), 4))
    frame_dt = dts + [med_dt]                       # duration each row represents
    in_match_s = sum(dt for dt, m in zip(frame_dt, in_mask) if m)
    metrics["match"] = {"source": "radar_marker" if radar else None,
                        "in_match_frames": sum(in_mask),
                        "in_match_seconds": round(in_match_s, 2),
                        "segments": n_seg,
                        "match_availability": match_av}

    # switch metrics (T-106 tracker fields ONLY) ----------------------
    ep_events = _lb_press_events(ep)
    rec_events = _lb_press_from_records(recs)
    events = ep_events + rec_events
    srcs = ([ "episode" ] if ep_events else []) + (["records"] if rec_events else [])
    eval_n, conf_n, lat = 0, 0, []
    origins = {}
    for e in events:
        tr = e["tracker"]
        if tr is None or tr.get("evaluable") is not True:
            continue
        eval_n += 1
        if tr.get("switch_candidate") is True:
            conf_n += 1
            o = tr.get("switch_origin") or "unknown"
            origins[o] = origins.get(o, 0) + 1
            if _num(tr.get("first_change_latency_ms")):
                lat.append(float(tr["first_change_latency_ms"]))
    if not events:
        proxy, lat_p50 = _nm("no LB presses recorded"), _nm("no LB presses recorded")
    elif eval_n == 0:
        why = ("no T-106 tracker fields on LB presses"
               if all(e["tracker"] is None for e in events)
               else "no evaluable LB presses (all censored)")
        proxy, lat_p50 = _nm(why), _nm(why)
    else:
        proxy = _mv(round(conf_n / eval_n, 4),
                    note="proxy only: auto-switches not excluded "
                         "(switch_origin kept in 'origins')")
        lat_p50 = (_mv(_pct(lat, 50)) if lat else
                   _nm("no first_change_latency_ms on confirmed presses"))
    metrics["switch"] = {"lb_presses": len(events),
                         "evaluable_presses": eval_n, "tracker_confirmed": conf_n,
                         "origins": origins, "source": "+".join(srcs) or None,
                         "switch_success_proxy": proxy,
                         "switch_latency_p50_ms": lat_p50}

    # stuck actions ----------------------------------------------------
    keys = [_command_key(r) for r in ep]
    nonempty = [bool(k[0]) or any(abs(v) > 0 for v in k[1:]) for k in keys]
    same = [m and (keys[i] == keys[i - 1]) and nonempty[i - 1]
            for i, m in enumerate(nonempty)]
    same[0] = False
    stuck_frames, events_st = 0, []
    for a, b in _runs(same):
        a -= 1                                        # run includes the opener row
        dur = _run_duration(ep, a, b, med_dt)
        if dur >= STUCK_MIN_S:
            stuck_frames += b - a + 1
            events_st.append({"start_s": round(ep[a]["t"], 2),
                              "seconds": round(dur, 2),
                              "command": list(keys[a][0]),
                              "lx": keys[a][1], "ly": keys[a][2]})
    metrics["stuck"] = {"ratio": round(stuck_frames / len(ep), 4),
                        "stuck_frames": stuck_frames,
                        "events": sorted(events_st, key=lambda e: -e["seconds"])[:50],
                        "threshold_s": STUCK_MIN_S}

    # hold-duration histogram ------------------------------------------
    buttons_seen = sorted({b for r in ep for b in
                           set(r.get("buttons") or ()) | set(r.get("held") or ())})
    hold = {}
    for name in buttons_seen:
        durs = []
        down = [name in set(r.get("buttons") or ()) | set(r.get("held") or ())
                for r in ep]
        for a, b in _runs(down):
            durs.append(_run_duration(ep, a, b, med_dt))
        bins = {}
        for dur in durs:
            bins[_bin_label(dur)] = bins.get(_bin_label(dur), 0) + 1
        hold[name] = {"holds": len(durs),
                      "p50_s": _pct(durs, 50), "p90_s": _pct(durs, 90),
                      "max_s": round(max(durs), 3) if durs else 0.0,
                      "bins": bins}
    metrics["hold_histogram"] = hold

    # possession / defensive recovery ----------------------------------
    poss = [_possession_of(r) for r in ep]
    labelled = [(r["t"], p) for r, p in zip(ep, poss) if p is not None]
    if not labelled:
        metrics["possession_share"] = _nm(
            "team side unknown: no possession signal in episode rows; "
            "never inferred from ball position alone")
        metrics["defensive_recovery"] = _nm(
            "no possession signal -> losses/recoveries undefined")
    else:
        from collections import Counter
        cnt = Counter(p for _, p in labelled)
        metrics["possession_share"] = _mv(
            {k: round(v / len(labelled), 4) for k, v in sorted(cnt.items())},
            labelled_frames=len(labelled))
        losses, recovered = [], 0
        prev = None
        for t, p in labelled:
            if prev == "home" and p in ("away", "none"):
                losses.append(t)
            prev = p
        for lt_ in losses:
            if any(p == "home" and 0 < t - lt_ <= DEF_RECOVERY_S
                   for t, p in labelled if t > lt_):
                recovered += 1
        rate = round(recovered / len(losses), 4) if losses else None
        metrics["defensive_recovery"] = _mv(
            rate, rate=rate, losses=len(losses), recovered=recovered,
            window_s=DEF_RECOVERY_S,
            note=("no possession losses observed" if not losses else
                  "share of losses regained within window"))

    # score differential ------------------------------------------------
    sc = None
    for r in reversed(ep):
        sc = _score_of(r)
        if sc is not None:
            break
    if sc is None:
        for side in ("score.json", "score_events.json"):
            v = _load_json(d / side)
            if isinstance(v, dict) and _num(v.get("home")) and _num(v.get("away")):
                sc = (float(v["home"]), float(v["away"]))
                break
            if isinstance(v, list):
                for row in reversed(v):
                    if isinstance(row, dict):
                        sc = _score_of(row) or \
                            ((float(row["home"]), float(row["away"]))
                             if _num(row.get("home")) and _num(row.get("away"))
                             else None)
                    if sc is not None:
                        break
            if sc is not None:
                break
    metrics["score_differential"] = (
        _mv(round(sc[0] - sc[1], 1), final=f"{int(sc[0])}-{int(sc[1])}")
        if sc is not None else
        _nm("no scoreboard signal recorded (hud OCR is out of evaluator scope; "
            "log a score field or provide score.json)"))

    metrics["pad"] = {"owners": owners,
                      "flagged": checks["pad_lifecycle"]["flagged"]}
    rep["metrics"] = metrics

    # ---------------- G2 verdict ----------------
    g2_reasons, g2_checks = [], {}
    if g1 != "PASS":
        rep["g2"] = {"verdict": "SKIPPED", "reasons": ["g1_not_pass"],
                     "checks": g2_checks}
        return rep
    if match_av["status"] != "MEASURED":
        rep["g2"] = {"verdict": "SKIPPED",
                     "reasons": ["match availability not measurable: "
                                 + match_av["reason"]], "checks": g2_checks}
        return rep
    if metrics["match"]["in_match_frames"] == 0:
        rep["g2"] = {"verdict": "SKIPPED",
                     "reasons": ["no IN_MATCH evidence (radar marker never "
                                 "stable)"], "checks": g2_checks}
        return rep
    if in_match_s < MIN_IN_MATCH_S:
        rep["g2"] = {"verdict": "SKIPPED",
                     "reasons": [f"in-match evidence too short "
                                 f"({in_match_s:.1f}s < {MIN_IN_MATCH_S}s)"],
                     "checks": g2_checks}
        return rep
    if cov["value"] < RADAR_MIN_COVER:
        rep["g2"] = {"verdict": "SKIPPED",
                     "reasons": [f"radar coverage {cov['value']:.2f} below "
                                 f"quality floor {RADAR_MIN_COVER}"],
                     "checks": g2_checks}
        return rep

    g2_checks["match_availability"] = {
        "value": match_av["value"], "min": MIN_MATCH_AVAIL,
        "ok": match_av["value"] >= MIN_MATCH_AVAIL}
    g2_checks["stuck_action_ratio"] = {
        "value": metrics["stuck"]["ratio"], "max": MAX_STUCK_RATIO,
        "ok": metrics["stuck"]["ratio"] <= MAX_STUCK_RATIO}
    if proxy["status"] == "MEASURED":
        g2_checks["switch_success_proxy"] = {
            "value": proxy["value"], "min": MIN_SWITCH_PROXY,
            "ok": proxy["value"] >= MIN_SWITCH_PROXY}
    fails = [k for k, c in g2_checks.items() if not c["ok"]]
    rep["g2"] = {"verdict": "FAIL" if fails else "PASS",
                 "reasons": ([f"{k}={g2_checks[k]['value']}" for k in fails]
                             if fails else ["all checks within bounds"]),
                 "checks": g2_checks}
    return rep


# ------------------------------------------------------------------ aggregate
def aggregate_rounds(dirs) -> dict:
    """Cross-round comparison. >=AGGREGATE_MIN_ROUNDS rounds with G1=PASS are
    required before any cross-round claim is made (the >=3 valid rounds rule)."""
    evals = [(Path(d), evaluate_round(d)) for d in dirs]
    usable = [d.name for d, r in evals if r["g1"]["verdict"] == "PASS"]
    skipped = [d.name for d, r in evals if r["g1"]["verdict"] != "PASS"]

    def _val(rep, *path):
        cur = rep
        for k in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    metric_paths = {
        "match_availability": ("metrics", "match", "match_availability", "value"),
        "in_match_seconds": ("metrics", "match", "in_match_seconds"),
        "radar_coverage": ("metrics", "radar", "coverage", "value"),
        "stuck_action_ratio": ("metrics", "stuck", "ratio"),
        "switch_success_proxy": ("metrics", "switch", "switch_success_proxy", "value"),
        "switch_latency_p50_ms": ("metrics", "switch", "switch_latency_p50_ms", "value"),
    }
    drivers = []
    for name, path in metric_paths.items():
        vals = [(d.name, _val(r, *path)) for d, r in evals
                if r["g1"]["verdict"] == "PASS"]
        vals = [(n, v) for n, v in vals if isinstance(v, (int, float))]
        if len(vals) < 2:
            continue
        series = [v for _, v in vals]
        if max(series) - min(series) <= 0:
            continue                          # identical everywhere: not a driver
        lo_i, hi_i = series.index(min(series)), series.index(max(series))
        drivers.append({"metric": name,
                        "min": round(min(series), 4), "max": round(max(series), 4),
                        "median": _pct(series, 50),
                        "min_round": vals[lo_i][0], "max_round": vals[hi_i][0],
                        "spread": round(max(series) - min(series), 4)})
    drivers.sort(key=lambda x: -x["spread"])

    verdicts = {}
    for d, r in evals:
        if r["g1"]["verdict"] == "PASS":
            verdicts[r["g2"]["verdict"]] = verdicts.get(r["g2"]["verdict"], 0) + 1
    table = []
    for d, r in evals:
        table.append({"round": d.name, "g1": r["g1"]["verdict"],
                      "g2": r["g2"]["verdict"],
                      "match_availability": _val(r, "metrics", "match",
                                                 "match_availability"),
                      "stuck_ratio": _val(r, "metrics", "stuck", "ratio"),
                      "switch_proxy": _val(r, "metrics", "switch",
                                           "switch_success_proxy")})
    return {"schema_version": SCHEMA_VERSION, "kind": "aggregate",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": "OK" if len(usable) >= AGGREGATE_MIN_ROUNDS
                      else "INSUFFICIENT_ROUNDS",
            "min_rounds": AGGREGATE_MIN_ROUNDS,
            "usable_rounds": usable, "skipped_rounds": skipped,
            "g2_verdicts": verdicts, "rounds": table,
            "drivers_of_difference": drivers}


# -------------------------------------------------------------------- output
def _fmt_metric(m, fmt="{:.3f}") -> str:
    if not isinstance(m, dict):
        return str(m)
    if m.get("status") == "NOT_MEASURED":
        return f"NOT_MEASURED ({m.get('reason', '')})"
    if m.get("status") == "MEASURED":
        return fmt.format(m["value"]) if isinstance(m.get("value"), (int, float)) \
            else str(m["value"])
    return str(m)


def _print_report(rep: dict) -> None:
    print(f"== round_evaluator v{rep['schema_version']}: {rep['round']}")
    i = rep.get("inputs") or {}
    if i:
        print(f"inputs: episode={i.get('episode_rows')}r(+{i.get('episode_bad_lines')}bad) "
              f"probs={i.get('probs_rows')} radar={i.get('radar_rows')} "
              f"records={i.get('record_rows')} meta={'yes' if i.get('meta') else 'no'} "
              f"summary={'yes' if i.get('summary') else 'no'} "
              f"stdout={i.get('stdout_logs')}")
    g1, g2 = rep.get("g1", {}), rep.get("g2", {})
    print(f"G1={g1.get('verdict')}  G2={g2.get('verdict')}")
    for tag, g in (("G1", g1), ("G2", g2)):
        for rsn in g.get("reasons") or []:
            print(f"  {tag}: {rsn}")
    m = rep.get("metrics")
    if not m:
        return
    fg = m["frame_gaps"]
    print(f"frames={m['frames']} span={m['seconds']}s fps={m['fps']} "
          f"gate_pitch={m['gate_pitch_pct']}%")
    print(f"frame_gaps: dt_med={fg['dt_median_s']}s max={fg['dt_max_s']}s"
          f"@{fg['dt_max_at_t']} missing_i={fg['missing_i']} "
          f"gaps>{fg['warn_s']}s={fg['gaps_over_warn']}")
    print(f"pad: owners={m['pad']['owners']} flagged={m['pad']['flagged']}")
    ma = m["match"]
    print(f"match: in_match_frames={ma['in_match_frames']} "
          f"in_match_s={ma['in_match_seconds']} segments={ma['segments']} "
          f"availability={_fmt_metric(ma['match_availability'])}")
    print(f"radar_coverage={_fmt_metric(m['radar']['coverage'], '{:.2f}')} "
          f"(rows={m['radar']['rows']} matched={m['radar']['matched_rows']})")
    sw = m["switch"]
    lat = sw["switch_latency_p50_ms"]
    lat_s = (f"{lat['value']:.1f}ms" if lat.get("status") == "MEASURED"
           else _fmt_metric(lat))
    print(f"switch: lb_presses={sw['lb_presses']} evaluable={sw['evaluable_presses']} "
          f"confirmed={sw['tracker_confirmed']} origins={sw['origins']} "
          f"proxy={_fmt_metric(sw['switch_success_proxy'], '{:.3f}')} "
          f"latency_p50={lat_s}")
    st = m["stuck"]
    print(f"stuck: ratio={st['ratio']} frames={st['stuck_frames']} "
          f"events={len(st['events'])} (thresh {st['threshold_s']}s)")
    for name, h in m["hold_histogram"].items():
        print(f"hold {name}: holds={h['holds']} p50={h['p50_s']}s p90={h['p90_s']}s "
              f"max={h['max_s']}s bins={h['bins']}")
    print(f"possession_share={_fmt_metric(m['possession_share'])}")
    print(f"defensive_recovery={_fmt_metric(m['defensive_recovery'])}")
    print(f"score_differential={_fmt_metric(m['score_differential'], '{:.1f}')}")


def _print_aggregate(rep: dict) -> None:
    print(f"== round_evaluator aggregate: {len(rep['rounds'])} round(s), "
          f"status={rep['status']} (need >={rep['min_rounds']})")
    print(f"usable={rep['usable_rounds']} skipped={rep['skipped_rounds']} "
          f"g2={rep['g2_verdicts']}")
    for row in rep["rounds"]:
        print(f"  {row['round']:32s} G1={row['g1']:14s} G2={row['g2']:8s} "
              f"avail={_fmt_metric(row['match_availability'], '{:.3f}')} "
              f"stuck={row['stuck_ratio']} proxy={_fmt_metric(row['switch_proxy'], '{:.3f}')}")
    if rep["drivers_of_difference"]:
        print("drivers of difference:")
        for d in rep["drivers_of_difference"]:
            print(f"  {d['metric']:24s} spread={d['spread']} "
                  f"[{d['min']}@{d['min_round']} .. {d['max']}@{d['max_round']}] "
                  f"median={d['median']}")
    if rep["status"] != "OK":
        print(f"note: <{rep['min_rounds']} G1-PASS rounds -- comparison is "
              "descriptive only, no cross-round verdict")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m agent.round_evaluator",
        description="Evaluate finished bot round dirs -> metrics + G1/G2 verdicts "
                    "(read-only on evidence).")
    ap.add_argument("dirs", nargs="*", help="round dir(s)")
    ap.add_argument("--aggregate", action="store_true",
                    help="compare all positional dirs (>=3 valid rounds rule)")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write the full report JSON here")
    args = ap.parse_args(argv)

    if args.aggregate:
        if not args.dirs:
            ap.error("--aggregate needs at least one round dir")
        rep = aggregate_rounds([Path(x) for x in args.dirs])
        _print_aggregate(rep)
    else:
        if len(args.dirs) != 1:
            ap.error("provide exactly one round dir (or use --aggregate)")
        d = Path(args.dirs[0])
        if not d.is_dir():
            print(f"[err] not a directory: {d}", file=sys.stderr)
            return 2
        rep = evaluate_round(d)
        _print_report(rep)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[json] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
