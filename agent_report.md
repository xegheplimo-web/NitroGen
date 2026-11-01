# Agent Report — T-105: Matchmaker FSM (safe menu/match supply; fail-closed)

## Status: DONE — implemented + unit-verified (175 tests green; live runs NOT attempted, per card)

Two T-104 campaigns starved at 11–13/45 records because no match was available when
the trial window opened. T-105 adds a deterministic FSM that walks the game from
whatever screen it is on to an active match — pressing only the one press class
PhaseSkipper already verifies — then returns control to the actuator/orchestrator.
**No existing file was touched**: the module is additive, pure-stdlib, and injects
all I/O (`snapshot_fn`, `press_b_fn`) so it is testable without game, pad, OCR, or
radar dependencies (same pattern as `agent/defense_controller.py`).

## Files

- `agent/matchmaker_fsm.py` (new, ~540 lines incl. docstrings) — the FSM + config +
  a `__main__` synthetic smoke demo (`python agent/matchmaker_fsm.py`, no game needed).
- `agent/matchmaker_fsm_test.py` (new, 23 tests) — all spec-mandated cases on
  synthetic snapshots with injected `t` (deterministic, sleep-free).
- `agent_report.md` (this file).

No other files. No `.devin/**`, no git commits, no pip installs. `git status`
shows only the two new `??` files.

## States (`MATCHMAKER_STATES`, all exported as module constants)

    UNKNOWN -> MENU -> MATCH_SETUP -> MATCHMAKING -> LOADING -> IN_MATCH
                       -> MATCH_END -> RECOVERY -> MENU (next supply cycle)
    terminal side states: OWNER_APPROVAL_REQUIRED, PARKED

`UNKNOWN` is the boot/unclassified state — the FSM never *acts* from it and parks
if evidence stays unclassifiable. `PARKED` and `OWNER_APPROVAL_REQUIRED` are
terminal: no auto-exit, control returns to the owner.

## Signal model (what a snapshot carries — no arbitrary OCR)

    {"t": float|None, "focused": bool, "radar_ok": bool, "marker": bool,
     "ball": bool, "n": int|None, "phase": str|None, "required_input": str|None}

- `radar_ok`/`marker`/`ball` = `radar.extract()` presence fields (`marker` = the '+'
  cursor blob → live match; `ball` = ball candidate present). A raw `extract()`
  dict may alternatively be passed under `"radar"` — fields are derived from it.
- `phase` = a `PhaseSkipper.match_prompt` label only (the proven vocabulary —
  `bo qua`, `het hiep`, `xac nhan`, …, 15 labels total, exported `KNOWN_PHASES`).
  Any other string is out-of-vocabulary → unclassifiable → fail-closed.
- `required_input` = harness hint naming the key the current screen demands.
  `None`/`"A"`/`"B"`/`"ADVANCE"` are in-allowlist; **START/BACK/d-pad/stick →
  OWNER_APPROVAL_REQUIRED**: audit record logged, zero presses, FSM parks.
- `focused` absent → treated as NOT focused (fail-closed default).
- `t` absent → FSM uses its own monotonic clock (and never mixes the two).

Observation classes: `live` (radar_ok & marker) | `prompt:<label>` | `blank`
(focused, no radar, no prompt) | `focus_lost` | `no_signal` | `unknown`
(out-of-vocabulary or self-contradictory evidence, e.g. marker/ball with
radar_ok=False).

## Transition rules (evidence → candidate, context-resolved)

Prompt labels resolve with a match-context flag (`pre` / `in` / `post`):

| context | `bo qua`/`skip`/`xem lai`/`replay`/`het hiep`/`hiep 1`/`hiep 2` | `tiep tuc`/`continue`/`nhan nut`/`xac nhan`/`doi hinh`/`bat dau` |
|---|---|---|
| pre-match | `LOADING` (entrance walkouts, period banners) | `MATCH_SETUP` (lineup/confirm/press-any-key boards) |
| in-match | `IN_MATCH` (halftime/sub/replay waiting screens — match continues) | `MATCH_END` (result boards) |
| post-match | `RECOVERY` (highlights/cards on the walk back) | `MATCH_END` |

Blank evidence: `MENU` stays `MENU`; `MATCH_SETUP`/`MATCHMAKING` blank →
`MATCHMAKING` (search spinner is a promptless wait); `LOADING` blank stays
`LOADING` (loading bar); `MATCH_END`/`RECOVERY` blank ≥ `recovery_blank_s` (8 s)
→ `MENU` (post-match interstitials are <1 s; a sustained blank = the menu is
back); `IN_MATCH` blank → no candidate — feeds the radar-loss guard instead.

**Hysteresis**: every state change needs ≥`stable_frames` (2) consecutive
identical observations; a single divergent frame resets the pending count. The
same edge-debounce guards every fail input (focus, signal, unclassifiable).

## Action allowlist matrix (the ONLY press = `press_b_fn("advance")`)

The one executable action is the verified continue/skip press PhaseSkipper
performs (its `KEY`, gamepad-A on the virtual pad); the ticket's `press_b_fn`
callback name is kept. It fires only when **(a)** the observed label is in the
current state's set below, **(b)** the screen has been stable ≥2 steps
(PhaseSkipper's WAIT_CONFIRMED rule), **(c)** the global `press_cooldown_s`
(3 s) elapsed, **(d)** no disallowed `required_input` is present on that screen.

| state | pressable labels |
|---|---|
| MENU, MATCHMAKING, UNKNOWN, OAR, PARKED | — none — |
| MATCH_SETUP | all labels except LOADING set (lineup/confirm boards) |
| LOADING | LOADING set (entrance/period-banner skips) |
| IN_MATCH | all labels except END set (replay/halftime/sub skips) |
| MATCH_END | END set (result boards) |
| RECOVERY | all labels |

Press-once per screen instance: a changed `(obs, phase)` evidence key = a new
screen (fresh press budget); the same key = one continuous screen. If a pressed
screen never advances, up to `max_retries` (3) presses at `press_retry_s` (4 s)
spacing, then `PARKED` (`retries_exhausted`) — the bounded-retry watchdog.

## Fail-closed guards (all → `PARKED` + `fsm_fail` audit row; never a guessed press)

| reason code | trigger |
|---|---|
| `FSM_REASON_FOCUS_LOST` | `focused` ≠ True for ≥2 consecutive snapshots |
| `FSM_REASON_SIGNAL_LOST` | snapshot_fn None/crash for ≥2 snapshots spanning ≥`signal_lost_s` (undated → frame count alone) |
| `FSM_REASON_UNKNOWN_STATE` | unclassifiable evidence ≥2 consecutive snapshots |
| `FSM_REASON_RADAR_LOST` | `IN_MATCH` + unexplained no-radar ≥2 frames spanning ≥`radar_lost_s` (5 s) |
| `FSM_REASON_DWELL_TIMEOUT` | `now − state_entered_t > dwell_s[state]` (MENU 120 s, SETUP 180 s, MATCHMAKING 300 s, LOADING 180 s, IN_MATCH 1800 s, MATCH_END 240 s, RECOVERY 120 s, UNKNOWN boot 30 s) |
| `FSM_REASON_RETRIES_EXHAUSTED` | 3 advance presses against one unchanged screen |
| `FSM_REASON_OWNER_INPUT` | `required_input` outside {A/B/ADVANCE} ≥2 snapshots → `OWNER_APPROVAL_REQUIRED` |

Late/duplicate snapshots (`t` ≤ last accepted `t`) are dropped before anything
else — no transition, no press, `action="dedup"` audit row.

## Public API (contract, as spec'd)

    fsm = MatchmakerFSM(snapshot_fn, press_b_fn, config=MatchmakerConfig(...), log_path=...)
    new_state, action, audit_row = fsm.step(snapshot)
    result = fsm.run(seconds, poll_hz=5, stop_on_match=True)
    # -> {"final_state", "transitions", "owner_approval_required"} (+ "reason" when parked)

`run` polls `snapshot_fn`, steps, and stops early on a terminal state or (default)
the moment `IN_MATCH` is reached — control returns to the orchestrator, which is
the point of the run. `log_path` streams every audit row to jsonl.

Audit row (every step; transition/fail rows also land in `fsm.transitions`):

    {"t": .., "from_state": .., "to_state": ..,
     "evidence": {"marker": .., "ball": .., "phase": .., "radar_ok": .., "focused": ..},
     "action": "observe" | "press_advance" | "dedup" | "fsm_fail"
               | "owner_approval_required" | "parked",
     "action_result": "ok" | "pressed" | "cooldown" | "not_allowed" | "wait_confirm"
                      | "pressed_wait" | <reason code> | <required input> | "error:.."}

## Spec → test mapping (23 tests)

| spec case | test |
|---|---|
| MENU→MATCH_SETUP→MATCHMAKING→LOADING→IN_MATCH | `TestHappyPath.test_full_chain_menu_to_in_match` (also asserts transition rows + 2 advances) |
| hysteresis rejects single-frame noise | `TestHysteresis.test_single_frame_noise_rejected` + `test_two_stable_frames_accept` |
| B-press allowlist, safe screens only | `TestAllowlist.test_no_presses_in_menu_or_matchmaking`, `test_only_advance_press_class_ever_sent`, `test_midmatch_waiting_prompt_pressed` |
| START-triggering snapshot → OAR, 0 disallowed presses | `TestOwnerApproval.test_start_hint_parks_without_press`, `test_dpad_hint_also_owner_lane`, `test_hint_suppresses_press_on_same_screen` |
| radar dropout → park + fail-closed | `TestFailClosed.test_radar_dropout_mid_match_parks` |
| focus loss → park | `TestFailClosed.test_focus_loss_parks` (incl. 1-frame debounce-then-recover) |
| state dwell timeout → park | `TestFailClosed.test_dwell_timeout_parks` |
| duplicate/late snapshots, no duplicate presses | `TestDuplicates.test_duplicate_and_late_snapshots_no_extra_press` + `test_press_once_per_screen_instance` |
| match-end → RECOVERY | `TestMatchEndRecovery.test_match_end_to_recovery_to_menu` (…→MENU→fresh cycle) |
| unknown/unclassifiable → park | `test_unknown_phase_label_parks`, `test_contradictory_radar_evidence_parks` |
| watchdog bounded retries ≤3 → park | `TestFailClosed.test_retries_bounded_then_park` (exactly 3 presses) |
| capture loss → park | `TestFailClosed.test_signal_loss_parks` |
| run() contract | `TestApiContract.test_run_returns_contract_dict` |
| audit row schema | `TestApiContract.test_audit_row_schema` |
| raw radar.extract() snapshot | `TestApiContract.test_nested_radar_dict_snapshot` |
| exports | `TestApiContract.test_exports` |

## Test counts (exact commands run)

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.matchmaker_fsm_test -v
      → Ran 23 tests — OK.
    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py"
      → Ran 175 tests — OK (skipped=7). 152 baseline + 23 new, 0 regressions.
    E:/NitroGen-main/.venv/Scripts/python.exe -m py_compile agent/matchmaker_fsm.py agent/matchmaker_fsm_test.py → exit 0
    E:/NitroGen-main/.venv/Scripts/python.exe agent/matchmaker_fsm.py
      → synthetic demo: UNKNOWN→MENU→MATCH_SETUP→MATCHMAKING→LOADING→IN_MATCH, final IN_MATCH.
    git status --short → only ?? agent/matchmaker_fsm.py, ?? agent/matchmaker_fsm_test.py.

Baseline before changes: 152 tests, 7 skips — unchanged.

## Assumptions / design choices (documented, open to review)

- **`marker` alone (not `ball`) gates `live`**: BallPicker deliberately drops
  static balls during dead-ball freezes ("no pick beats wrong ball"), so
  `ball=False` is legal mid-match; the '+' cursor is the reliable live signal.
  Contradictory evidence (marker/ball without radar_ok) is *untrusted*, not
  downgraded — parks as `unknown_state`.
- **`radar_ok` without `marker`** is *not* live (lineup dots can render pre-kickoff);
  it falls into `blank` handling — in-match that feeds the radar-loss guard,
  elsewhere it's a normal menu/spinner frame.
- **Mid-match waiting screens stay `IN_MATCH`**: halftime/sub/replay prompts are
  inside the match session; only END-set prompts mean `MATCH_END`. This keeps
  supply semantics clean (a halftime board is not a new match).
- **MENU and MATCHMAKING get zero presses**: real FO4 menu navigation needs
  stick/d-pad (owner lane); the search spinner is not ours to touch. The chain
  advances by *observing* boards the game surfaces and pressing them from the
  state they belong to — never from MENU.
- **Undated snapshots in a dated stream keep the last known `t`** for
  duration-permissive timers (dwell, retry pacing, menu-conclusion) — undated
  evidence can't prove elapsed time, so it neither extends nor triggers those.
  Safety timers (`signal_lost`, `radar_lost`) instead read the span as
  unbounded → they fire on their frame-debounce alone. Both are the fail-closed
  direction for their respective guards.
- **`required_input` suppresses even the safe press on that screen** — a board
  that needs START must not get an A press while the OAR transition confirms.
- **Retries re-press the unchanged screen** (bounded ≤3, spaced ≥`press_retry_s`),
  per the ticket's watchdog clause — narrower than PhaseSkipper's
  never-re-press-stalled rule, on purpose: a press eaten by the game is worth a
  bounded retry; a screen that ignores all 3 is a stuck condition → park.
- **Live trials intentionally NOT run** (orchestrator owns them). The module is
  standalone-importable — `python agent/matchmaker_fsm.py` runs a synthetic
  smoke demo; no interactive CLI or real pad needed.
