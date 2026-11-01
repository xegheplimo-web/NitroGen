"""No-match auto-park watcher for the FC Online supervisor loop (job T-108).

Authority: GPT consult docs/gpt_consult_upgrade_loop_20261101.md §4 — 'No-Match
Auto-Park GO: n rounds không match → PARKED_NO_MATCH, notify 1 lần'. The PARKED
terminal-state vocabulary is REUSED from agent/matchmaker_fsm.py (T-105) — same
semantics (fail-closed, never auto-exits, resume only on valid IN_MATCH or an
owner command); this module adds the ROUND-level counter that decides when the
overnight supervisor should stop launching segments.

After each finished play_bc_pad round the watcher asks one question: did the
round actually reach a match? The answer comes from agent/round_evaluator.py
(read-only import — the same FSM-parity IN_MATCH segmentation): the radar.jsonl
'marker' blob is the only trusted live-match signal, because the pitch gate
alone leaks menu greens (play_bc_pad.py:362). Missing radar.jsonl -> zero
in-match seconds -> the round counts as NO_MATCH (fail-closed, per spec).

Rule: MAX_NO_MATCH_ROUNDS (default 2, configurable) CONSECUTIVE no-match rounds
-> park. Parking writes the marker out/fc/autonomous_park_ready.json
ATOMICALLY (tmp + os.replace — phoenix file: rewritten on disposition change,
never hard-deleted), emits exactly one 'PARKED_NO_MATCH reason=...' notify
(stdout line + optional append to out/fc/notify.log — one per park episode, no
spam), and exits EXIT_PARKED (3) when run as a process so the supervisor stops.

A round still being written (no summary.json + artefacts fresher than
IN_PROGRESS_GRACE_S) is skipped entirely — never counted, never parked on.
A crashed round (no summary.json, artefacts cold) IS counted: it already had
its chance to produce a match.

Recovery: a later finished round with in_match_seconds >= MIN_IN_MATCH_S clears
the park — the marker is rewritten to CLEARED and one 'PARK_CLEARED' notify is
emitted ('resume chỉ khi FSM thấy IN_MATCH hợp lệ hoặc lệnh owner'). The owner
lane is `--reset`. The supervisor never exits silently: every disposition change
leaves a log line and a state-file entry.

    python -m agent.auto_park --round out/fc/overnight/seg_1102_030000
    python -m agent.auto_park --status            # prints current disposition
    python -m agent.auto_park --reset             # owner resume command

Exit codes (documented): 0 = keep going (WATCHING / CLEARED / IN_PROGRESS /
not-parked), 3 = PARKED_NO_MATCH (also for --status while parked), 2 = usage.

GPT §4 log fields covered at round level: reason, last_in_match_at,
last_valid_radar_at, consecutive_no_match_rounds, pad_owner_count,
recovery_attempts, episode_paths. Frame-level fields (phase_history,
phase_confidence, last_ui_cues, focus_status, last_action) are owned by the
in-round FSM park path in matchmaker_fsm.py — not duplicated here.

Pure stdlib on purpose: importable and testable without cv2/torch/vgamepad,
same contract as agent/round_evaluator.py / agent/matchmaker_fsm.py.

    .venv/Scripts/python.exe -m unittest agent.auto_park_test -v   (from repo root)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

try:                                   # read-only import: the metrics source
    from agent import round_evaluator as _rev
except Exception:                      # pragma: no cover - flat/standalone import
    try:
        import round_evaluator as _rev
    except Exception:
        _rev = None

try:                                   # PARKED vocabulary single-sourced (T-105)
    from agent.matchmaker_fsm import PARKED
except Exception:                      # pragma: no cover
    try:
        from matchmaker_fsm import PARKED
    except Exception:
        PARKED = "PARKED"

SCHEMA_VERSION = 1

# ------------------------------------------------------------------ contract
MAX_NO_MATCH_ROUNDS = 2                    # GPT 'n rounds' — n=2 default, tunable
MIN_IN_MATCH_S = getattr(_rev, "MIN_IN_MATCH_S", 10.0)   # same bar as the evaluator
IN_PROGRESS_GRACE_S = 30.0                 # artefact mtime fresher than this = live write
HISTORY_LEN = 20                           # per-round evidence kept in the state file

DEFAULT_STATE_DIR = REPO / "out" / "fc"
STATE_NAME = "autonomous_park_state.json"      # counters + history (every check)
MARKER_NAME = "autonomous_park_ready.json"     # the park signal (phoenix file)
NOTIFY_NAME = "notify.log"                     # one line per disposition change

EXIT_OK = 0
EXIT_PARKED = 3                              # documented: process exit while parked
EXIT_USAGE = 2

# Dispositions. PARKED is the T-105 terminal state; the rest are watcher-local.
WATCHING = "WATCHING"        # counting; below the park threshold
CLEARED = "CLEARED"          # was parked (or reset), then a real match / owner resumed
IN_PROGRESS = "IN_PROGRESS"  # the round dir is still being written — not counted

PARK_REASON = "PARKED_NO_MATCH"
CLEAR_REASON = "match_resumed"
RESET_REASON = "owner_reset"


# ------------------------------------------------------------------- helpers
def _iso(epoch=None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S",
                         time.localtime(time.time() if epoch is None else epoch))


def _atomic_write_json(path: Path, obj: dict) -> None:
    """tmp + os.replace in the same directory — a reader never sees a partial
    file, and the marker is a phoenix file: rewritten, never hard-deleted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_state(state_dir) -> dict:
    """Persistent counters. Torn/missing files start clean (fail-open for the
    counter is safe: the worst case is recounting a streak, never hiding one —
    a fresh counter can only delay a park, and history preserves the trail)."""
    st = _read_json(Path(state_dir) / STATE_NAME)
    if isinstance(st, dict):
        base = _default_state()
        base.update(st)
        return base
    return _default_state()


def _default_state() -> dict:
    return {"schema_version": SCHEMA_VERSION,
            "disposition": WATCHING,
            "consecutive_no_match_rounds": 0,
            "notified": False,            # current park episode already notified
            "parked_at": None,
            "last_in_match_at": None,
            "last_valid_radar_at": None,
            "recovery_attempts": 0,       # checks evaluated while parked
            "history": [],                # last HISTORY_LEN round verdicts
            "updated_at": None}


def _save_state(state_dir, st: dict) -> None:
    st["updated_at"] = _iso()
    _atomic_write_json(Path(state_dir) / STATE_NAME, st)


def _append_notify(notify_log, line: str) -> None:
    """One line per disposition change — the appender the supervisor/operator
    tails. notify_log=None disables the file (stdout still gets the line)."""
    if notify_log is None:
        return
    p = Path(notify_log)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _notify(line: str, notify_log) -> None:
    print(line, flush=True)
    _append_notify(notify_log, line)


# ------------------------------------------------------------------ evidence
def round_in_progress(round_dir, now=None, grace_s=IN_PROGRESS_GRACE_S) -> bool:
    """Still being written? summary.json is the runner's seal (written last);
    without it, a fresh artefact mtime means a live writer is mid-round. Cold
    artefacts without a seal = a crashed round, which is finished for our
    purposes (and counted as no-match — it produced no match evidence)."""
    d = Path(round_dir)
    if not d.is_dir():
        return False
    if (d / "summary.json").exists():
        return False
    now = time.time() if now is None else now
    for name in ("episode.jsonl", "radar.jsonl", "probs.jsonl", "meta.json"):
        p = d / name
        try:
            if p.exists() and now - p.stat().st_mtime <= grace_s:
                return True
        except OSError:
            pass
    return False


def evaluate_no_match(round_dir, min_in_match_s=MIN_IN_MATCH_S) -> dict:
    """Did this round reach a match? Reuses round_evaluator's FSM-parity
    IN_MATCH segmentation (read-only). in_match_seconds >= min -> match.
    Any absent/unevaluable evidence collapses to no_match=True (fail-closed)."""
    out = {"in_match_seconds": None, "no_match": True,
           "evidence": "round_dir_missing",
           "radar_rows": 0, "pad_owners": None, "g1": None}
    d = Path(round_dir)
    if not d.is_dir():
        return out
    if _rev is None:                      # pragma: no cover - evaluator import failed
        out["evidence"] = "evaluator_unavailable"
        return out
    rep = _rev.evaluate_round(d)
    out["g1"] = (rep.get("g1") or {}).get("verdict")
    m = rep.get("metrics") or {}
    out["radar_rows"] = (m.get("radar") or {}).get("rows", 0)
    out["pad_owners"] = (m.get("pad") or {}).get("owners")
    s = (m.get("match") or {}).get("in_match_seconds")
    if s is None:
        out["evidence"] = "episode_missing_or_unevaluable"
        return out
    out["in_match_seconds"] = s
    out["no_match"] = not s >= min_in_match_s
    if out["no_match"]:
        out["evidence"] = ("radar_no_marker" if out["radar_rows"]
                           else "no_radar_evidence")
    else:
        out["evidence"] = "radar_marker"
    return out


# -------------------------------------------------------------------- marker
def _marker_path(state_dir) -> Path:
    return Path(state_dir) / MARKER_NAME


def _write_marker(state_dir, payload: dict) -> str:
    _atomic_write_json(_marker_path(state_dir), payload)
    return str(_marker_path(state_dir))


def _park_payload(st: dict, ev: dict, now: float, max_consecutive: int,
                  min_in_match_s: float) -> dict:
    """GPT §4 park record — round-level fields only (see module docstring)."""
    return {"schema_version": SCHEMA_VERSION,
            "state": PARKED,
            "reason": PARK_REASON,
            "consecutive_no_match_rounds": st["consecutive_no_match_rounds"],
            "max_no_match_rounds": max_consecutive,
            "min_in_match_s": min_in_match_s,
            "last_in_match_at": st.get("last_in_match_at"),
            "last_valid_radar_at": st.get("last_valid_radar_at"),
            "pad_owner_count": ev.get("pad_owners"),
            "recovery_attempts": st.get("recovery_attempts", 0),
            "episode_paths": [h["round"] for h in st["history"][-max_consecutive:]],
            "history": list(st["history"][-HISTORY_LEN:]),
            "created_at": st.get("parked_at") or _iso(now),
            "updated_at": _iso(now),
            "recovery": ("auto-clears when a finished round shows "
                         "in_match_seconds >= min_in_match_s, or on owner "
                         "`--reset`")}


def _clear_payload(st: dict, reason: str, now: float, round_name=None) -> dict:
    return {"schema_version": SCHEMA_VERSION,
            "state": CLEARED,
            "reason": reason,
            "cleared_at": _iso(now),
            "cleared_by_round": round_name,
            "previous_parked_at": st.get("parked_at"),
            "consecutive_no_match_rounds": 0,
            "history": list(st["history"][-HISTORY_LEN:]),
            "updated_at": _iso(now)}


# -------------------------------------------------------------------- verdict
def _verdict(state: str, exit_code: int, st: dict, ev=None, **extra) -> dict:
    v = {"schema_version": SCHEMA_VERSION, "state": state,
         "exit_code": exit_code,
         "consecutive_no_match_rounds": st.get("consecutive_no_match_rounds", 0),
         "notified_now": False}
    if ev is not None:
        v.update({"no_match": ev["no_match"],
                  "in_match_seconds": ev["in_match_seconds"],
                  "evidence": ev["evidence"]})
    v.update(extra)
    return v


def check_round(round_dir, state_dir=None, notify_log=None,
                max_consecutive=MAX_NO_MATCH_ROUNDS,
                min_in_match_s=MIN_IN_MATCH_S, now=None) -> dict:
    """Evaluate one finished round dir and advance the park state machine.

    Returns a verdict dict; verdict["exit_code"] is what a caller process
    should exit with (EXIT_PARKED=3 while parked, else 0). Never raises on
    missing/corrupt artefacts — they collapse to the no-match branch.
    """
    state_dir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    round_dir = Path(round_dir)
    now = time.time() if now is None else now

    if round_in_progress(round_dir, now=now):
        return {"schema_version": SCHEMA_VERSION, "state": IN_PROGRESS,
                "exit_code": EXIT_OK, "round": str(round_dir),
                "reason": "round still being written (no summary.json, "
                          "fresh artefacts) — not counted",
                "consecutive_no_match_rounds":
                    _load_state(state_dir)["consecutive_no_match_rounds"],
                "notified_now": False}

    st = _load_state(state_dir)
    ev = evaluate_no_match(round_dir, min_in_match_s=min_in_match_s)
    st["history"].append({"round": round_dir.name, "path": str(round_dir),
                          "in_match_seconds": ev["in_match_seconds"],
                          "no_match": ev["no_match"],
                          "evidence": ev["evidence"],
                          "checked_at": _iso(now)})
    st["history"] = st["history"][-HISTORY_LEN:]
    if ev["radar_rows"]:
        st["last_valid_radar_at"] = _iso(
            (round_dir / "radar.jsonl").stat().st_mtime)

    if not ev["no_match"]:
        # ---------------- a real match: streak resets; park clears ----------------
        was_parked = st["disposition"] == PARKED
        st["consecutive_no_match_rounds"] = 0
        st["last_in_match_at"] = _iso(now)
        if was_parked:
            st["disposition"] = CLEARED
            st["notified"] = False              # next park episode notifies anew
            marker = _write_marker(
                state_dir, _clear_payload(st, CLEAR_REASON, now, round_dir.name))
            _notify(f"PARK_CLEARED reason={CLEAR_REASON} "
                    f"round={round_dir.name} "
                    f"in_match_seconds={ev['in_match_seconds']}", notify_log)
            _save_state(state_dir, st)
            return _verdict(CLEARED, EXIT_OK, st, ev, marker=marker)
        _save_state(state_dir, st)
        return _verdict(WATCHING, EXIT_OK, st, ev)

    # ---------------- no-match round --------------------------------------
    st["consecutive_no_match_rounds"] += 1
    if st["disposition"] == PARKED:
        st["recovery_attempts"] += 1

    if st["consecutive_no_match_rounds"] >= max_consecutive:
        if st["disposition"] != PARKED:          # fresh park transition
            st["disposition"] = PARKED
            st["parked_at"] = _iso(now)
        marker = _write_marker(
            state_dir, _park_payload(st, ev, now, max_consecutive, min_in_match_s))
        line = (f"PARKED_NO_MATCH reason=no_match_rounds>={max_consecutive} "
                f"consecutive={st['consecutive_no_match_rounds']} "
                f"round={round_dir.name} "
                f"in_match_seconds={ev['in_match_seconds']} "
                f"evidence={ev['evidence']}")
        notified_now = False
        if not st["notified"]:
            _notify(line, notify_log)
            st["notified"] = True
            notified_now = True
        else:
            print(line + " (already notified)", flush=True)
        _save_state(state_dir, st)
        return _verdict(PARKED, EXIT_PARKED, st, ev,
                        marker=marker, notified_now=notified_now)

    _save_state(state_dir, st)
    return _verdict(WATCHING, EXIT_OK, st, ev)


# ------------------------------------------------------------------ queries
def is_parked(state_dir=None) -> bool:
    """Programmatic check for external loops: is the park signal live?"""
    m = _read_json(_marker_path(state_dir or DEFAULT_STATE_DIR))
    return isinstance(m, dict) and m.get("state") == PARKED


def reset(state_dir=None, notify_log=None, now=None) -> dict:
    """Owner resume ('lệnh owner'): clears a park without needing a match
    round. Rewrites the marker to CLEARED, resets counters, one notify line."""
    state_dir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    now = time.time() if now is None else now
    st = _load_state(state_dir)
    was_parked = st["disposition"] == PARKED or is_parked(state_dir)
    st["consecutive_no_match_rounds"] = 0
    st["notified"] = False
    if was_parked:
        st["disposition"] = CLEARED
        marker = _write_marker(state_dir,
                               _clear_payload(st, RESET_REASON, now))
        _notify(f"PARK_CLEARED reason={RESET_REASON}", notify_log)
        st["parked_at"] = None
        _save_state(state_dir, st)
        return {"state": CLEARED, "cleared": True, "marker": marker,
                "exit_code": EXIT_OK}
    st["disposition"] = WATCHING
    _save_state(state_dir, st)
    return {"state": WATCHING, "cleared": False, "exit_code": EXIT_OK}


def status(state_dir=None) -> dict:
    """Current disposition for humans/scripts: marker + counters merged."""
    state_dir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    st = _load_state(state_dir)
    m = _read_json(_marker_path(state_dir))
    return {"parked": is_parked(state_dir),
            "disposition": st["disposition"],
            "consecutive_no_match_rounds": st["consecutive_no_match_rounds"],
            "last_in_match_at": st.get("last_in_match_at"),
            "last_valid_radar_at": st.get("last_valid_radar_at"),
            "marker": m}


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(
        prog="python -m agent.auto_park",
        description="T-108 no-match auto-park watcher. Exit 0 = keep going, "
                    "3 = PARKED_NO_MATCH (also for --status while parked).")
    ap_.add_argument("--round", dest="round_dir", default=None,
                     help="finished play_bc_pad round dir to evaluate")
    ap_.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR),
                     help="where autonomous_park_state.json / "
                          "autonomous_park_ready.json live (default out/fc)")
    ap_.add_argument("--notify-log", default=None,
                     help="append one line per disposition change "
                          "(default <state-dir>/notify.log; "
                          "'none' disables the file)")
    ap_.add_argument("--max-no-match", type=int, default=MAX_NO_MATCH_ROUNDS,
                     help=f"consecutive no-match rounds before parking "
                          f"(default {MAX_NO_MATCH_ROUNDS})")
    ap_.add_argument("--min-in-match-s", type=float, default=MIN_IN_MATCH_S,
                     help=f"in-match seconds bar for 'a real match' "
                          f"(default {MIN_IN_MATCH_S})")
    ap_.add_argument("--reset", action="store_true",
                     help="owner resume: clear the park without a match round")
    ap_.add_argument("--status", action="store_true",
                     help="print the current disposition")
    ap_.add_argument("--json", action="store_true",
                     help="print the verdict/disposition as JSON")
    args = ap_.parse_args(argv)

    state_dir = Path(args.state_dir)
    notify_log = None
    if args.notify_log != "none":
        notify_log = Path(args.notify_log) if args.notify_log \
            else state_dir / NOTIFY_NAME

    if args.reset:
        r = reset(state_dir, notify_log=notify_log)
        if args.json:
            print(json.dumps(r, indent=2))
        elif not r["cleared"]:
            print("PARK_RESET reason=owner_reset state=not_parked")
        return r["exit_code"]

    if args.status:
        s = status(state_dir)
        if args.json:
            print(json.dumps(s, indent=2))
        else:
            print(f"state={'PARKED' if s['parked'] else s['disposition']} "
                  f"consecutive_no_match_rounds={s['consecutive_no_match_rounds']} "
                  f"last_in_match_at={s['last_in_match_at']}")
        return EXIT_PARKED if s["parked"] else EXIT_OK

    if not args.round_dir:
        ap_.error("one of --round / --status / --reset is required")

    v = check_round(args.round_dir, state_dir=state_dir, notify_log=notify_log,
                    max_consecutive=args.max_no_match,
                    min_in_match_s=args.min_in_match_s)
    if args.json:
        print(json.dumps(v, indent=2))
    else:
        print(f"auto_park state={v['state']} "
              f"consecutive={v['consecutive_no_match_rounds']} "
              f"in_match_seconds={v.get('in_match_seconds')} "
              f"evidence={v.get('evidence', v.get('reason'))}")
    return v["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
