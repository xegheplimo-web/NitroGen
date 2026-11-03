# T-125 — Hybrid movement controller (radar lstick + BC buttons)

Branch `task/T-125`, base `9feb2ba`. New files: `agent/movement_controller.py`,
`agent/movement_controller_test.py`. Modified: `agent/rule_overlay.py`,
`agent/rule_overlay_test.py`, `agent/play_core.py`, `agent/play_bc_pad.py`.

## 1. Lstick convention mirrored

Normalised `lx, ly ∈ [-1, +1]`; `y+` is UP (toward radar top edge `y=0`), `y−` is DOWN.

- `agent/play_bc_pad.py`: `pad.left_joystick_float(x_value_float=lx, y_value_float=ly)`
- `agent/menu_driver.py`: `LEFT → (-1.0, 0.0)`, `RIGHT → (1.0, 0.0)`,
  `UP → (0.0, 1.0)`, `DOWN → (0.0, -1.0)`
- `agent/play_core.py` (post-BC smoothing the movement output replaces 1:1):
  `ema_lx = stick_ema * ema_lx + (1-stick_ema) * lx_raw` (same for `ly`), then
  values below `stick_threshold` are zeroed.
- `agent/record_pad.py`: keyboard recording emits digital `lx/ly ∈ {-1,0,+1}`.
- `agent/radar.py` pitch coords: `x=0` left goal, `x=1` right goal,
  `y=0` top edge, `y=1` bottom edge (own side inferred from `own` blobs).

`MovementController.decide()` returns `{"lstick": (x,y), "reason", "mode"}` in
this convention — a drop-in replacement for the BC stick channel.

## 2. Priority / rate table and idle fallback

| channel | priority (high → low) | owner field |
|---|---|---|
| buttons | setpiece > defense > bc | `src` (unchanged from T-122) |
| lstick | setpiece > defense > movement > bc | `lstick_src` (new) |

Rules as implemented in `RuleOverlay.step` / `_overlay_out`:

- Exactly one lstick owner per tick (`lstick_src` is a single value; tests
  assert the invariant).
- Setpiece/defense-owned tick → `lstick=(0,0)`, `lstick_src=<owner>` so
  movement can never steer underneath a higher-priority source.
- Movement non-idle → `lstick_src="overlay:movement"`, `lstick=decision.lstick`.
- Movement idle (stale radar > 250 ms, ball behind own-goal line, no own-side
  inference, within deadzone) → `lstick_src="bc"`, `lstick_reason=
  "bc_stick_fallback"` (`"movement_off"` when no controller is wired).
- `lstick_applied` = movement decision reached the pad: true iff
  `lstick_src=="overlay:movement"` and `cfg.movement_mode=="active"` (or an
  overlay-owned tick applied). In `shadow` the same `lstick_src` arbitration is
  logged but `lstick_applied` stays False, so `PlayCore` keeps the BC stick.
- Hybrid contract: when `lstick_applied`, `PlayCore` replaces only `lx, ly`;
  BC buttons/triggers pass through in the same tick.
- Rate limits (unchanged): overlay button actions ≤ 2 per 1 s sliding window,
  LB gap ≥ 0.6 s, radar fresh ≤ 250 ms. Movement is a continuous steering
  channel, not a discrete action — it is gated by radar staleness + 12°
  hysteresis + magnitude ramp, not by the action budget.

## 3. Tests

- `agent/movement_controller_test.py` — 28 tests: synthetic direction math
  (attack toward ball, defend goal-side intercept, never-goalward), deadzone,
  12° hysteresis, magnitude ramp, stale `age_ms > 250` → idle, behind-own-goal
  → idle, edge clamps, determinism.
- `agent/rule_overlay_test.py` — new cases incl.
  `test_movement_steers_while_bc_keeps_buttons`,
  `test_setpiece_owned_tick_neutralises_stick`,
  `test_defense_owned_tick_neutralises_stick`,
  `test_movement_idle_explicit_bc_stick_fallback`, shadow-never-actuates,
  stale→idle, `test_hybrid_tick_pad_command`,
  `test_no_radar_bc_stick_unchanged`, `test_single_lstick_owner_invariant`.

Full suite (main venv `/e/NitroGen-main/.venv/Scripts/python.exe`):

```
python -m unittest discover -s agent -p "*test*.py"
Ran 581 tests in 9.488s
OK (skipped=7)
```

(543 pre-existing + 38 new.)

## 4. Live A/B commands (Hermes)

```
python agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt --seconds 90 \
    --record out/fc/mv_shadow --rule-overlay active --movement shadow

python agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt --seconds 90 \
    --record out/fc/mv_active --rule-overlay active --movement active
```

`--movement` auto-opens `radar.jsonl` even without `--radar-log`. Inspect:

- `"type":"movement"` rows: `{t_ms, src:"overlay:movement", action, reason,
  mode, lstick, applied}` — `applied` must be false in shadow, true in active.
- `"type":"overlay"` rows: `lstick_src` (`bc`/`overlay:movement`/<owner>),
  `lstick_reason` (`bc_stick_fallback` when movement idles), `lstick`.
- Health check: `lstick[0]` should never be negative while the ball sits on the
  attack half (no backwards-into-own-goal ticks); `bc_stick_fallback` ticks show
  where radar was stale/occluded.
- `python scripts/ab_rule_overlay.py --analyze <record>` summarises
  `src_counts`, `applied_ticks`, `overlay_actions` (verified on synthetic feed:
  shadow applied_ticks=0, active applied_ticks=36).

Synthetic 3 s feed (36 ticks @12fps, ball sweeping x=0.90→0.55): shadow —
36 movement rows logged, `applied=false`, emitted stick identical to pure-BC
reference on every tick; active — 36 non-zero `lstick` rows toward the ball,
0 goalward ticks, `lstick_src=overlay:movement` on all.

## 5. UNKNOWN / unverified

- **Live FC Online A/B not run** — requires the real client + Hermes. D-001
  flags XIGNCODE3 actuation risk; live pad actuation needs owner sign-off.
  UNKNOWN pending Hermes.
- Behaviour under real radar noise/occlusion verified only on synthetic blobs
  and unit fixtures, not a live match. UNKNOWN.
- `--movement shadow` `--rule-overlay off` combination: supported (movement
  lane activates the overlay core in shadow) but only covered by unit tests,
  not a live run. UNKNOWN.
- Movement is not rate-budgeted as an action — intentional (continuous
  steering); if live telemetry shows churn, revisit. UNKNOWN.
