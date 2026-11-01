# Agent Report — T-113: Set-Piece Controller + Attack/Skill planner (deterministic rule layer)

## Status: DONE — implemented + unit-verified (278 tests green: 255 baseline + 23 new) + synthetic dry-run verified

GPT consult `docs/gpt_consult_setpiece_20261102.md` verdict: **CONDITIONAL GO —
rule layer first**, no training-weight changes. Sếp directive: the bot must take
its own throw-ins / corners / free kicks instead of idling until the game
auto-takes them, plus open-play attacking coordination and calibrated shooting.

Scope honoured strictly: **one new module + one new test file + this report**.
No edits to champion/policy weights, `play_bc_pad`, `play_core`, `radar.py`,
`phase_skip` (read-only imports elsewhere untouched). No commits, no installs,
no real game input — FC Online stays observation-only; the module emits
*decisions*, the pad stays with the caller.

## Files

- `agent/setpiece_controller.py` (new) — `SetPieceController` (FSM),
  `AttackingPlanner`, `ShootingController`, `demo_event_row`, `--demo` CLI.
  Pure stdlib (same contract as `defense_controller`): no cv2/numpy/torch,
  clock injected as `now_s`, golden-replayable over `radar.jsonl`.
- `agent/setpiece_controller_test.py` (new, 23 tests, all synthetic).
- `agent_report.md` (this file).

`git status` shows only the two `??` files plus this report.

## Interface (the whole seam)

    obs = {"ok": bool, "blobs": [{x,y,area,cls,...}], "ball": {"x","y"}|None,
           "ui": {"throw_in":..,"corner":..,"free_kick":..,"camera_sweep":..},
           "attack_dir": +1|-1|0, "pitch_gate": bool}
    dec = ctl.step(obs, now_s) -> {
        state, phase, action, buttons, hold_ms, aim, reason,
        phase_confidence, phase_source, phase_timeout, action_already_fired,
        flags{owner_notification, owner_approval_required, radar_lost,
              uncalibrated_shot},
        detail{candidate, plan, phase_duration_ms}}

Button tokens (verified `agent/record_pad.py` BUTTON_MASK_TO_TOKEN, l60-67):
SOUTH=A pass · EAST=B shoot · WEST=X lob/cross · NORTH=Y through (**unused** —
no long-throw/cross via Y-hold for the first 2 weeks, per Sếp/GPT).

## FSM

```
            candidate (>=2 signals)
        ┌───────────────────────────┐
        ▼                           │
   IN_MATCH ──► DETECT ──► PLAN ──► EXECUTE ──► VERIFY ──► COOLDOWN ──► IN_MATCH
        ▲          │same cand        │armed        │one shot    │resolved
        │          │x stable_frames  │             │(debounce)  │or timeout>3s
        │          ▼                 ▼             ▼            ▼
        │      cand lost/diff   plan computed  action fired   phase_timeout
        └──────────────────   (per phase)    once, never    +OWNER_NOTIFICATION
        candidate clears                       twice                    │
        ambiguity / weak-signal dwell >2.5s ──► UNKNOWN_SET_PIECE ───────┘
                                              (no blind press, notify)
        radar ok=False any time: DETECT/PLAN/EXECUTE/VERIFY → park,
        sustained loss >2s mid-episode → OWNER_NOTIFICATION, timeout → COOLDOWN
```

`state` in a decision = the state that handled that frame; transitions apply to
the next call. `action_already_fired` + COOLDOWN make double-press impossible
by construction (debounce is a state property, not a timer hack).

## Phase detection — signals available in radar.jsonl today

radar.jsonl rows carry `{i, t, ok, n, blobs[{x,y,area,r,g,b,cls}]}` — **no ball
column**, so the module derives its own stateless pick from blobs (a documented
port of `radar.pick_ball`'s per-frame bands; `BallPicker` is deliberately NOT
used — its ≥3-frame static rejection drops exactly the parked set-piece ball).

| derived signal (in-module) | rule |
|---|---|
| `ball_on_touchline` | ball y within `touchline_eps` (0.06) of 0/1, excluding corner zone |
| `ball_near_corner` | touchline AND x within `corner_x_eps` (0.08) of a goal line |
| `ball_stationary` | ball present + spread ≤ 0.01 over last 3 picks |
| `open_field` | not touchline/corner, not centre spot (0.08), not goal-box strip |
| `pitch_geometry_confidence` | 0.5 + 0.2·(own≥5) + 0.15·(opp≥3) + 0.15·ball → 0.5–1.0 |
| `phase_duration_ms` | exported in `detail` since candidate first seen |

UI/notes cues (`ui.throw_in/corner/free_kick` from overlays like "bỏ qua")
count as the second independent family; `camera_sweep` is supporting only and
never counted. Acceptance = **≥2 independent signals AND ≥3 consecutive frames
of the same candidate** (`min_signals`, `stable_frames`). Two candidates
accepted at once → ambiguous → fail closed to `UNKNOWN_SET_PIECE`; a lone
1-signal or ambiguous dwell >2.5 s → `UNKNOWN_SET_PIECE` + `OWNER_NOTIFICATION`
(GPT p15: no blind backup action).

## Per-set-piece policy

| phase | rule |
|---|---|
| THROW_IN | `_pick_teammate` scores own blobs: inwardness (toward centre) + opp clearance − pass distance; SOUTH tap aimed at winner. NORTH long-throw disabled. |
| CORNER | default **short** SOUTH to the safest nearby man. WEST cross only when `cross_mapping_verified` AND an own blob sits in the attacking box AND no opp within `box_guard_eps` — the fixed 2–4 s trigger is rejected (GPT). Defensive-half corner + known attack_dir → park (not ours). |
| FREE_KICK | dist_to_goal ≤ `fk_shoot_dist` (**0.22 heuristic, experimental**) AND `geo ≥ 0.8` AND attack_dir known AND shot cone ≤ 40° AND calibrated shooter → EAST shoot with `hold_for(dist, angle)`. Any verification leg fails → short SOUTH; uncalibrated shooter → short pass + `uncalibrated_shot` flag. |

Safety gates everywhere: any planned `hold_ms > hold_approve_ms` (2 s) →
blocked, `owner_approval_required`, straight to COOLDOWN. `park` = empty
buttons (radar lost, defensive corner, no receiver, unknown phase).

## AttackingPlanner (P1, same module — advisory only)

`plan(obs) -> {zone, action, target, aim, lane_risk, sequence, hold_ms, reason}`.
Zones by progress toward `attack_dir`: BUILD_UP <0.33 · MIDFIELD <0.66 ·
FINAL_THIRD <0.88 · BOX ≥0.88. Forward passes need point-to-segment clearance
≥ `lane_eps` (0.05) from every opp blob — **no pass through an opponent just
because it's short**. BOX + calibrated shooter → `box_shot` suggestion;
wide + box receiver + verified cross mapping → advisory `["PASS","RUN","CROSS"]`
(possession re-confirm between steps is the caller's job, GPT p9).

## ShootingController — hold_ms ↔ power

`ShootingController({200:0.2, 600:0.5, 1200:0.8, 1800:1.0})`: linear
interpolation both directions; `<2` table points → `calibrated=False` →
`hold_for` returns None and every shot path falls back to pass. The old
hard-coded 0.8–1.2 s band is gone: `required_power(dist, angle)` is a labelled
placeholder demand curve until Open Soccer calibration runs replace the table.

## Human-demo schema (mini-DAgger, GPT p11-12)

`demo_event_row(pre_state, human_action, duration_ms, outcome, phase_label,
phase_confidence, session_id, source="human")` → schema-v1 row.
`source="human"` → `ground_truth=True`; `source="bot"` → `diagnostic_only=True,
ground_truth=False` (bot actions are diagnostics, never labels). Budget target:
`DEMO_TARGET_RANGE = (30, 50)` human events per type, success + failure.

## Synthetic demo (dry-run — no real input)

    E:/NitroGen-main/.venv/Scripts/python.exe -m agent.setpiece_controller --demo

walks 4 scripted scenes. Excerpt (full run verified):

    === THROW_IN ===        t=0.4 EXECUTE  action=short_pass buttons=['SOUTH'] hold=120 aim=(-0.13, 0.99)
    === CORNER(short) ===   t=0.4 EXECUTE  action=short_pass buttons=['SOUTH']            # cross locked out
    === FREE_KICK(<22m) === t=0.4 EXECUTE  action=shoot      buttons=['EAST'] hold=997    # from calibration
    === AMBIGUOUS ===       t=2.8 DETECT   phase=UNKNOWN_SET_PIECE flags=owner_notification   # never presses

## Test map (spec → test)

| spec point | test |
|---|---|
| THROW_IN safe candidate (inward, low pressure, SOUTH) | `test_throw_in_safe_candidate` |
| ≥2 independent signals required | `test_throw_in_requires_two_signals` |
| ≥N stable frames before action | `test_stable_frames_required` |
| CORNER defaults short, no cross unverified | `test_corner_defaults_short` |
| cross only with verified mapping + receiver + space | `test_corner_cross_when_verified` |
| FK >22m → short pass | `test_free_kick_far_short_pass` |
| FK <22m goal unverified → short pass | `test_free_kick_close_unverified_short_pass` |
| FK <22m verified → calibrated EAST shot | `test_free_kick_close_verified_shoots` |
| uncalibrated shooter → fallback + flag | `test_free_kick_uncalibrated_shooter_short_pass` |
| phase ambiguity → NO input | `test_phase_ambiguity_no_input` |
| radar loss mid-episode → park + notify | `test_radar_loss_during_verify_parks` |
| debounce: exactly one press | `test_debounce_no_double_press` |
| cooldown prevents refire, re-arms after | `test_cooldown_prevents_refire` |
| >3s phase timeout → OWNER_NOTIFICATION, no retry | `test_phase_timeout_owner_notification` |
| weak-signal dwell → UNKNOWN + notify, no blind press | `test_unknown_setpiece_dwell_notifies` |
| hold >2s → OWNER_APPROVAL, never pressed | `test_hold_over_limit_requires_approval` |
| attacking zones BUILD_UP→BOX (+mirror) | `test_zones` |
| no pass through an opponent | `test_no_pass_through_opponent` |
| shooting calibration interpolate / refuse | `test_calibrated_interpolates`, `test_uncalibrated_refuses` |
| mini-DAgger schema + bot≠ground truth | `test_demo_event_schema` |
| exported decision schema | `test_decision_schema` |
| module-internal ball pick (radar.jsonl rows) | `test_ball_derived_from_blobs` |

## Commands

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.setpiece_controller_test -v
      → Ran 23 tests — OK
    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*_test.py"
      → Ran 278 tests — OK (skipped=7). 255 baseline + 23 new, 0 regressions.
      (ticket said "baseline 220 → ≥232"; T-109 merged +35 in between, so the
      real baseline was 255 → 278 ≥ 267 satisfies the ≥+12 intent.)

## Assumptions / design choices (documented, open to review)

- **Ball pick inside the module**: radar.jsonl has no ball column and
  `BallPicker` rejects ≥3-frame-static positions (the parked set-piece ball) —
  so `_derive_ball` ports `pick_ball`'s stateless bands only.
- **Corner zone outranks touchline**: a ball in the corner strip never counts
  as `radar:touchline`; throw-in and corner can't both be radar-true —
  ambiguity then only arises from contradictory UI, which correctly fails closed.
- **`weak` dwell only counts when nothing is accepted**: an accepted candidate
  with a leftover 1-signal vote elsewhere doesn't false-trigger UNKNOWN.
- **Defensive corner**: with a known `attack_dir`, a corner on the wrong half →
  `park` (not ours to take). Unknown direction → short pass only, never cross.
- **FK verification is conjunctive**: distance + geometry confidence + known
  attack direction + shot cone + calibration — all five, else short pass.
- **`ours` obs hint is not required**: detection is geometry+cues only; whose
  throw-in it is cannot be told from radar — flagged as the top open question
  for the caller wiring (a possession/arrow UI cue would close it).
- **Curriculum/GRU-BC deferred to T-110** per consult §5; this layer is the
  deterministic owner of input during verified phases only.
