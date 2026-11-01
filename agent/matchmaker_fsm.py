"""Deterministic, fail-closed FSM that walks FC Online from the current screen into an
active match, then returns control to the actuator/orchestrator (job T-105).

Why this exists: two T-104 campaigns starved at 11-13/45 records because no match was
available when the trial window opened. This module is the safe half of the fix -- it
brings the game to IN_MATCH (or parks with an audit trail) without ever sending an
unsafe input.

Hard rules (D-014/D-016 lineage, GPT co-analysis docs/gpt_consult_arch_20261101.md §3):

- Signals come from what is already proven: radar.extract() presence fields
  (ok / marker blob / ball candidate) + the PhaseSkipper prompt vocabulary
  (match_prompt labels like "bo qua", "het hiep", "xac nhan"). NO arbitrary OCR.
- Hysteresis: a state change is accepted only after STABLE_FRAMES (>=2) consecutive
  observations of the same evidence; single-frame noise is rejected. The same
  edge-debounce applies to every fail condition (focus loss, signal loss, unclassified
  evidence).
- Action allowlist per state: the ONLY executable action is one "advance" press --
  the same verified continue/skip button press PhaseSkipper performs (press_b_fn).
  START / BACK / d-pad / stick menu navigation are NOT in the allowlist: when the
  screen demands one (required_input hint from the harness), the FSM transitions to
  OWNER_APPROVAL_REQUIRED, logs an audit record, presses NOTHING, and parks.
- Fail-closed: unclassifiable evidence, state dwell timeout, radar loss mid-match,
  focus loss and capture loss all end in PARKED + an fsm_fail audit row. The FSM
  never falls through to a guessed press.
- Watchdog: at most MAX_RETRIES (3) advance presses against one unchanged screen,
  then PARKED permanently. Retries are spaced by press_retry_s.
- Every step appends an audit row {t, from_state, to_state, evidence, action,
  action_result}; rows are also streamed to log_path (jsonl) when configured.

Snapshot schema (what the harness must produce per poll):

    {"t": float|None,          # monotonic seconds; absent -> FSM uses its own clock
     "focused": bool,          # game window is foreground; absent -> treated as LOST
     "radar_ok": bool,         # radar.extract()["ok"]  (radar panel detected)
     "marker": bool,           # any blob with cls=="marker" (the '+' cursor = live match)
     "ball": bool,             # radar.extract()["ball"] is not None
     "n": int|None,            # blob count (audit evidence only)
     "phase": str|None,        # PhaseSkipper.match_prompt label, else None
     "required_input": str|None}  # harness hint: key the current screen demands
                                  # (e.g. "START", "DPAD", "STICK"); None/"A"/"B"/
                                  # "ADVANCE" are in-allowlist, anything else parks.

A raw radar.extract() dict may be passed under "radar" instead of the flat
radar_ok/marker/ball/n fields -- the FSM derives them (flat fields win if both exist).

Pure stdlib on purpose: importable + unit-testable without torch/cv2/vgamepad, and it
must NOT import agent/radar.py or agent/phase_skip.py -- the harness runs them and
hands the results in. `press_b_fn(action_label)` is injected the same way; tests pass
a recorder lambda.

    fsm = MatchmakerFSM(snapshot_fn=my_capture_and_classify, press_b_fn=pad_advance)
    result = fsm.run(seconds=300, poll_hz=5)
    # -> {"final_state": ..., "transitions": [...], "owner_approval_required": [...]}

    .venv/Scripts/python.exe -m unittest agent.matchmaker_fsm_test -v   (from repo root)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- states / reasons
# Nominal supply chain: UNKNOWN -> MENU -> MATCH_SETUP -> MATCHMAKING -> LOADING ->
# IN_MATCH -> MATCH_END -> RECOVERY -> MENU (next supply cycle). Terminal side
# states: OWNER_APPROVAL_REQUIRED (a disallowed input kind is needed; human lane)
# and PARKED (fail-closed; never auto-exits).
UNKNOWN = "UNKNOWN"
MENU = "MENU"
MATCH_SETUP = "MATCH_SETUP"
MATCHMAKING = "MATCHMAKING"
LOADING = "LOADING"
IN_MATCH = "IN_MATCH"
MATCH_END = "MATCH_END"
RECOVERY = "RECOVERY"
OWNER_APPROVAL_REQUIRED = "OWNER_APPROVAL_REQUIRED"
PARKED = "PARKED"

MATCHMAKER_STATES = (
    UNKNOWN, MENU, MATCH_SETUP, MATCHMAKING, LOADING, IN_MATCH, MATCH_END,
    RECOVERY, OWNER_APPROVAL_REQUIRED, PARKED,
)

TERMINAL_STATES = frozenset({PARKED, OWNER_APPROVAL_REQUIRED})

FSM_REASON_UNKNOWN_STATE = "unknown_state"          # evidence unclassifiable >= stable_frames
FSM_REASON_DWELL_TIMEOUT = "dwell_timeout"          # state dwell exceeded its budget
FSM_REASON_RADAR_LOST = "radar_lost"                # radar died mid-match without a prompt
FSM_REASON_FOCUS_LOST = "focus_lost"                # game window not foreground
FSM_REASON_SIGNAL_LOST = "signal_lost"              # snapshot_fn returned nothing usable
FSM_REASON_RETRIES_EXHAUSTED = "retries_exhausted"  # MAX_RETRIES presses, screen never moved
FSM_REASON_OWNER_INPUT = "owner_input_required"     # needed input is outside the allowlist

# ---------------------------------------------------------------- prompt vocabulary
# Every label PhaseSkipper.match_prompt can return (ADVANCE_PROMPTS + FUSED_PROMPTS).
# A phase value outside this set is out-of-vocabulary -> unclassifiable -> fail-closed.
KNOWN_PHASES = frozenset({
    "tiep tuc", "continue", "bo qua", "skip", "het hiep", "hiep 2", "hiep 1",
    "thay nguoi", "goi cau", "doi hinh", "xem lai", "replay", "nhan nut",
    "bat dau", "xac nhan",
})

# Stage split of the same vocabulary, resolved with the match-context flag:
#   pre-match  (ctx "pre"):  LOADING_PROMPTS -> LOADING (entrance walkouts, period
#                            banners), everything else -> MATCH_SETUP (lineup /
#                            confirm / press-any-key boards).
#   in-match   (ctx "in"):   END_PROMPTS -> MATCH_END (result boards), everything
#                            else -> IN_MATCH (halftime/sub/replay waiting screens --
#                            still inside the match session).
#   post-match (ctx "post"): END_PROMPTS -> MATCH_END, everything else -> RECOVERY
#                            (highlights/cards on the walk back to the menu).
LOADING_PROMPTS = frozenset({"bo qua", "skip", "xem lai", "replay",
                             "het hiep", "hiep 1", "hiep 2"})
END_PROMPTS = frozenset({"tiep tuc", "continue", "nhan nut", "xac nhan",
                         "doi hinh", "bat dau"})

# Action allowlist per state: which prompt labels may be advanced with the verified
# press while sitting in that state. Anything else is observe-only. MENU and
# MATCHMAKING get no presses at all (menu navigation needs stick/d-pad/START ->
# owner lane; the search spinner is not ours to touch).
_PRESSABLE = {
    MENU: frozenset(),
    MATCH_SETUP: KNOWN_PHASES - LOADING_PROMPTS,
    MATCHMAKING: frozenset(),
    LOADING: LOADING_PROMPTS,
    IN_MATCH: KNOWN_PHASES - END_PROMPTS,
    MATCH_END: END_PROMPTS,
    RECOVERY: KNOWN_PHASES,
    UNKNOWN: frozenset(),
    OWNER_APPROVAL_REQUIRED: frozenset(),
    PARKED: frozenset(),
}

# required_input values that map onto the single allowed "advance" press class.
_INPUT_OK = frozenset({"", "A", "B", "ADVANCE"})


@dataclass
class MatchmakerConfig:
    stable_frames: int = 2           # consecutive identical observations to accept a state
    focus_lost_frames: int = 2       # debounce for focus loss
    signal_lost_frames: int = 2      # debounce for capture loss
    signal_lost_s: float = 3.0       # ... that must also span this many seconds
    radar_lost_frames: int = 2       # debounce for mid-match radar loss
    radar_lost_s: float = 5.0        # unexplained no-radar span while IN_MATCH -> park
    recovery_blank_s: float = 8.0    # post-match blank span concluded as "back at menu"
    press_cooldown_s: float = 3.0    # global minimum spacing between presses
    press_retry_s: float = 4.0       # re-press interval while the SAME screen won't move
    max_retries: int = 3             # bounded retries per transition, then park (<=3)
    dwell_s: dict = field(default_factory=lambda: {
        UNKNOWN: 30.0,               # boot must classify quickly
        MENU: 120.0,
        MATCH_SETUP: 180.0,
        MATCHMAKING: 300.0,          # searches are the bottleneck; generous but bounded
        LOADING: 180.0,
        IN_MATCH: 1800.0,            # a match session (~2x6 min + replays) fits inside
        MATCH_END: 240.0,
        RECOVERY: 120.0,
    })


class MatchmakerFSM:
    """One deterministic step per snapshot; see module docstring for the rules."""

    def __init__(self, snapshot_fn, press_b_fn,
                 config: MatchmakerConfig | None = None,
                 log_path: "Path | str | None" = None):
        self.snapshot_fn = snapshot_fn
        self.press_b_fn = press_b_fn
        self.cfg = config or MatchmakerConfig()
        self.log_path = Path(log_path) if log_path else None
        self._log_fp = self.log_path.open("a", encoding="utf-8") if self.log_path else None

        self.state = UNKNOWN
        self._ctx = "pre"              # prompt-vocabulary context: pre | in | post
        self._entered_t = None         # monotonic/snapshot time the current state began
        self._last_t = float("-inf")   # last accepted snapshot t (late/dup guard)
        self._pend_cand = None         # hysteresis: candidate under confirmation
        self._pend_n = 0
        self._focus_n = 0              # debounce counters
        self._sig_n = 0
        self._sig_t0 = None
        self._unknown_n = 0
        self._radar_lost_n = 0
        self._radar_lost_t0 = None
        self._blank_n = 0              # post-match blank -> menu conclusion
        self._blank_t0 = None
        self._ev_key = None            # current screen evidence key (obs, phase)
        self._ev_n = 0                 # consecutive sightings of that key
        self._press_n = 0              # presses spent on THIS screen instance
        self._last_press_t = float("-inf")
        self._park_reason = None

        self.transitions: list[dict] = []              # audit rows where from != to
        self.owner_approval_required: list[dict] = []  # OAR audit rows

    # ---------------------------------------------------------------- public API
    def step(self, snapshot) -> tuple[str, str, dict]:
        """Advance the FSM with one snapshot.

        Returns (new_state, action_performed, audit_row). Never raises for bad
        snapshots -- malformed input is just more unclassifiable evidence and takes
        the fail-closed path like everything else.
        """
        prev = self.state
        t = self._snap_t(snapshot)

        if self.state in TERMINAL_STATES:
            return self._finish(prev, t, self._evidence(None), "parked",
                              self._park_reason or "")

        if t is not None and t <= self._last_t:
            return self._finish(prev, t, self._evidence(snapshot),
                                "dedup", "late_or_duplicate")
        if t is not None:
            self._last_t = t
        # One effective clock for every timer: the snapshot's own t when present; in a
        # dated stream an undated frame keeps the last known t (it proves nothing new
        # about elapsed time); otherwise the monotonic clock. Mixing clocks would
        # corrupt dwell/span checks (an undated frame after dated ones would read as
        # a gigantic dwell -> spurious timeout).
        now = t if t is not None else (
            self._last_t if self._last_t > float("-inf") else time.monotonic())
        if self._entered_t is None:
            self._entered_t = now

        obs, ev = self._observe(snapshot)
        self._track_evidence_key(obs, ev)

        # ---- fail conditions (all edge-debounced) ----------------------------
        if obs == "focus_lost":
            self._focus_n += 1
        else:
            self._focus_n = 0
        if obs == "no_signal":
            if self._sig_n == 0:
                self._sig_t0 = t      # undated frame -> t0 None -> span +inf ->
            self._sig_n += 1          # fires on the frame-debounce alone (fail-closed)
        else:
            self._sig_n, self._sig_t0 = 0, None
        if obs == "unknown":
            self._unknown_n += 1
        else:
            self._unknown_n = 0

        if self.state == IN_MATCH and obs == "blank":
            if self._radar_lost_n == 0:
                self._radar_lost_t0 = t   # same undated -> +inf rule as signal loss
            self._radar_lost_n += 1
        elif obs in ("live", "prompt"):
            self._radar_lost_n, self._radar_lost_t0 = 0, None
        fail = None
        if self._focus_n >= self.cfg.focus_lost_frames:
            fail = FSM_REASON_FOCUS_LOST
        elif (self._sig_n >= self.cfg.signal_lost_frames
              and self._span(self._sig_t0, now) >= self.cfg.signal_lost_s):
            fail = FSM_REASON_SIGNAL_LOST
        elif self._unknown_n >= self.cfg.stable_frames:
            fail = FSM_REASON_UNKNOWN_STATE
        elif (self._radar_lost_n >= self.cfg.radar_lost_frames
              and self._span(self._radar_lost_t0, now) >= self.cfg.radar_lost_s):
            fail = FSM_REASON_RADAR_LOST
        if fail is not None:
            return self._fail(prev, t, ev, fail)

        # ---- candidate resolution + hysteresis -------------------------------
        cand = MENU if self._post_match_blank(obs, now) else self._resolve(obs, ev)
        if cand is not None and cand != self.state:
            if cand == self._pend_cand:
                self._pend_n += 1
            else:
                self._pend_cand, self._pend_n = cand, 1
            if self._pend_n >= self.cfg.stable_frames:
                self._pend_cand, self._pend_n = None, 0
                self._accept(cand, t)
                if self.state in TERMINAL_STATES:
                    return self._finish(prev, t, ev,
                                        "owner_approval_required"
                                        if self.state == OWNER_APPROVAL_REQUIRED
                                        else "fsm_fail",
                                        ev.get("required_input")
                                        or self._park_reason or "")
        else:
            self._pend_cand, self._pend_n = None, 0

        # ---- dwell watchdog ----------------------------------------------------
        dwell = self.cfg.dwell_s.get(self.state)
        if dwell is not None and now - self._entered_t > dwell:
            return self._fail(prev, t, ev, FSM_REASON_DWELL_TIMEOUT)

        # ---- the only executable action: the verified advance press ------------
        action, result = self._maybe_press(obs, ev, now)
        return self._finish(prev, t, ev, action, result)

    def run(self, seconds: float, poll_hz: float = 5.0,
            stop_on_match: bool = True) -> dict:
        """Poll snapshot_fn and step until the budget ends or the FSM settles.

        Stops early on a terminal state (PARKED / OWNER_APPROVAL_REQUIRED) or, with
        stop_on_match=True (default), the moment IN_MATCH is reached -- returning
        control to the orchestrator is the whole point of the run. A dead
        snapshot_fn is folded into the signal_lost fail path like a None snapshot.
        """
        interval = 1.0 / max(float(poll_hz), 0.001)
        deadline = time.monotonic() + float(seconds)
        while time.monotonic() < deadline:
            try:
                snap = self.snapshot_fn()
            except Exception:
                snap = None
            self.step(snap)
            if self.state in TERMINAL_STATES:
                break
            if stop_on_match and self.state == IN_MATCH:
                break
            time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
        out = {"final_state": self.state,
               "transitions": list(self.transitions),
               "owner_approval_required": list(self.owner_approval_required)}
        if self._park_reason:
            out["reason"] = self._park_reason
        return out

    def close(self) -> None:
        if self._log_fp is not None:
            self._log_fp.close()
            self._log_fp = None

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _snap_t(snapshot) -> "float | None":
        if isinstance(snapshot, dict):
            t = snapshot.get("t")
            if isinstance(t, (int, float)):
                return float(t)
        return None

    @staticmethod
    def _span(t0, t1) -> float:
        # Undated snapshots carry no duration evidence: report +inf so time-gated
        # guards fire on their frame-debounce alone (the fail-closed direction).
        if t0 is None or t1 is None:
            return float("inf")
        return t1 - t0

    def _observe(self, snapshot) -> tuple[str, dict]:
        """Snapshot -> (observation class, normalized evidence dict).

        Observation classes: live | prompt | blank | focus_lost | no_signal | unknown.
        'unknown' = evidence we refuse to act on (out-of-vocabulary phase label, or a
        snapshot that contradicts itself) -- never 'a menu we don't recognise'.
        """
        ev = self._evidence(snapshot)
        if snapshot is None or not isinstance(snapshot, dict):
            return "no_signal", ev
        if ev["focused"] is not True:
            return "focus_lost", ev
        if (ev["marker"] or ev["ball"]) and not ev["radar_ok"]:
            return "unknown", ev                    # cursor/ball without a radar = lies
        if ev["phase"] is not None and ev["phase"] not in KNOWN_PHASES:
            return "unknown", ev                    # outside the proven vocabulary
        if ev["radar_ok"] and ev["n"] == 0:
            return "unknown", ev                    # ok=True with zero blobs = lies
        if ev["radar_ok"] and ev["marker"]:
            return "live", ev                       # cursor rendered = live match
        if ev["phase"] is not None:
            return "prompt", ev
        return "blank", ev

    @staticmethod
    def _evidence(snapshot) -> dict:
        ev = {"marker": None, "ball": None, "phase": None,
              "radar_ok": None, "focused": None, "n": None,
              "required_input": None}
        if not isinstance(snapshot, dict):
            return ev
        rad = snapshot.get("radar")
        flat = any(k in snapshot for k in ("radar_ok", "marker", "ball", "n"))
        if not flat and isinstance(rad, dict):
            blobs = rad.get("blobs") or []
            ev["radar_ok"] = bool(rad.get("ok"))
            ev["marker"] = any(b.get("cls") == "marker" for b in blobs)
            ev["ball"] = rad.get("ball") is not None
            ev["n"] = rad.get("n", len(blobs))
        else:
            ev["radar_ok"] = bool(snapshot.get("radar_ok"))
            ev["marker"] = bool(snapshot.get("marker"))
            ev["ball"] = bool(snapshot.get("ball"))
            ev["n"] = snapshot.get("n")
        ev["focused"] = snapshot.get("focused")
        ph = snapshot.get("phase")
        ev["phase"] = ph if isinstance(ph, str) else None
        req = snapshot.get("required_input")
        ev["required_input"] = str(req).strip().upper() if req else None
        return ev

    def _track_evidence_key(self, obs: str, ev: dict) -> None:
        """Screen-instance tracking: a changed (obs, phase) key = a NEW screen, so the
        per-screen press budget resets; an unchanged key is one continuous screen."""
        key = (obs, ev.get("phase"))
        if key != self._ev_key:
            self._ev_key = key
            self._ev_n = 1
            self._press_n = 0
        else:
            self._ev_n += 1

    def _resolve(self, obs: str, ev: dict) -> "str | None":
        """(current state, observation) -> candidate state. None = no candidate this
        step (handled by counters above, or 'stay put')."""
        req = ev.get("required_input")
        if req is not None and req not in _INPUT_OK:
            return OWNER_APPROVAL_REQUIRED          # START/d-pad/stick lane -> human
        if obs == "live":
            return IN_MATCH
        if obs == "prompt":
            lab = ev["phase"]
            if self._ctx == "pre":
                return LOADING if lab in LOADING_PROMPTS else MATCH_SETUP
            if self._ctx == "in":
                return MATCH_END if lab in END_PROMPTS else IN_MATCH
            return MATCH_END if lab in END_PROMPTS else RECOVERY   # ctx "post"
        if obs == "blank":
            if self.state in (IN_MATCH, MATCH_END):
                return None                         # radar-loss / blank-post watch
            if self.state == RECOVERY:
                return None                         # blank-post watch handles it
            if self.state in (MATCH_SETUP, MATCHMAKING):
                return MATCHMAKING                  # search spinner = promptless wait
            if self.state in (UNKNOWN, MENU, LOADING):
                return MENU if self.state != LOADING else LOADING
            return self.state
        return None                                   # focus_lost / no_signal / unknown

    def _accept(self, cand: str, t) -> None:
        """Commit a confirmed transition and update match-context bookkeeping."""
        self.state = cand
        self._entered_t = t if t is not None else time.monotonic()
        if cand == IN_MATCH:
            self._ctx = "in"
        elif cand == MATCH_END:
            self._ctx = "post"
        elif cand == MENU:
            self._ctx = "pre"                       # fresh supply cycle
        if cand == OWNER_APPROVAL_REQUIRED:
            self._park_reason = FSM_REASON_OWNER_INPUT

    def _maybe_press(self, obs: str, ev: dict, now: float) -> tuple[str, str]:
        """Issue the advance press when allowed; bounded retries on a stuck screen."""
        if obs != "prompt":
            return "observe", "ok"
        lab = ev["phase"]
        req = ev.get("required_input")
        if (req is not None and req not in _INPUT_OK
                or lab not in _PRESSABLE.get(self.state, frozenset())):
            return "observe", "not_allowed"
        if self._ev_n < self.cfg.stable_frames:
            return "observe", "wait_confirm"        # same 2-tick rule as PhaseSkipper
        if self._press_n == 0:
            if now - self._last_press_t < self.cfg.press_cooldown_s:
                return "observe", "cooldown"
        else:
            # The screen never moved after our press: bounded retry, then park.
            if now - self._last_press_t < self.cfg.press_retry_s:
                return "observe", "pressed_wait"
            if self._press_n >= self.cfg.max_retries:
                return "fsm_fail", FSM_REASON_RETRIES_EXHAUSTED
        return self._press(now)

    def _press(self, now: float) -> tuple[str, str]:
        self._press_n += 1
        self._last_press_t = now
        try:
            r = self.press_b_fn("advance")
            return "press_advance", "rejected" if r is False else "pressed"
        except Exception as exc:                    # pad error: still counts as spent
            return "press_advance", f"error:{exc}"

    def _post_match_blank(self, obs: str, now: float) -> bool:
        """Post-match helper: a long uninterrupted blank after MATCH_END is how the
        game reads 'back at the menu' (interstitials are <1 s). Returns True while
        that conclusion holds; the hysteresis layer still needs its 2 frames, and the
        counters reset once MENU is accepted (ctx flips back to "pre")."""
        counting = (self._ctx == "post" and obs == "blank"
                    and self.state in (MATCH_END, RECOVERY))
        if not counting:
            self._blank_n, self._blank_t0 = 0, None
            return False
        if self._blank_n == 0:
            self._blank_t0 = now
        self._blank_n += 1
        return (self._blank_n >= self.cfg.stable_frames
                and self._span(self._blank_t0, now) >= self.cfg.recovery_blank_s)

    def _fail(self, prev: str, t, ev: dict, reason: str):
        self.state = PARKED
        self._park_reason = reason
        row = self._finish(prev, t, ev, "fsm_fail", reason)
        return row

    def _finish(self, prev: str, t, ev: dict, action: str, result: str):
        # retries-exhausted arrives here as (fsm_fail, reason) from _maybe_press --
        # park on it like every other fail.
        if action == "fsm_fail" and self.state != PARKED:
            self.state = PARKED
            self._park_reason = result
        row = {"t": t, "from_state": prev, "to_state": self.state,
               "evidence": {"marker": ev.get("marker"), "ball": ev.get("ball"),
                            "phase": ev.get("phase"), "radar_ok": ev.get("radar_ok"),
                            "focused": ev.get("focused")},
               "action": action, "action_result": result}
        if prev != self.state or action in ("fsm_fail", "owner_approval_required"):
            self.transitions.append(row)
        if action == "owner_approval_required":
            self.owner_approval_required.append(row)
        if self._log_fp is not None:
            self._log_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._log_fp.flush()
        return self.state, action, row


def _demo() -> int:
    """Synthetic smoke run -- no game, no pad; exercises the happy path end to end."""
    script = (
        [{"t": 0.2 * k, "focused": True} for k in range(4)] +                       # menu
        [{"t": 1.0 + 0.2 * k, "focused": True, "phase": "nhan nut"} for k in range(3)] +
        [{"t": 2.0 + 0.2 * k, "focused": True} for k in range(3)] +                 # spinner
        [{"t": 3.0 + 0.2 * k, "focused": True, "phase": "bo qua"} for k in range(3)] +
        [{"t": 4.0 + 0.2 * k, "focused": True, "radar_ok": True, "marker": True,
          "ball": True, "n": 23} for k in range(3)]                                 # kickoff
    )
    it = iter(script)
    presses = []
    fsm = MatchmakerFSM(lambda: next(it, script[-1]), lambda a: presses.append(a))
    out = fsm.run(seconds=10, poll_hz=100)
    print(json.dumps({"final_state": out["final_state"], "presses": presses,
                      "n_transitions": len(out["transitions"])}, ensure_ascii=False))
    for row in out["transitions"]:
        print(f"  {row['from_state']:>10} -> {row['to_state']:<24} {row['action']}")
    return 0 if out["final_state"] == IN_MATCH else 1


if __name__ == "__main__":
    raise SystemExit(_demo())
