# Agent Report — T-104 / T1-r6: L3 diagnosis via 2×2 factorial + temporal instrumentation

## Status: DONE — implemented + unit-verified (live 45-trial campaign intentionally NOT run, per card)

## What changed (file:function)

All changes confined to `agent/actuator_test.py` and `agent/actuator_test_test.py`.

### `agent/actuator_test.py`

- **imports** — added `random` (seeded RNG for arm order).
- **tunables** — added `AFTER3_WIN = (2.5, 3.5)` fallback response window. `JUMP_THRESH`,
  `MIN_SPACING_S`, `BEFORE_WIN`, `AFTER1_WIN`, `AFTER2_WIN`, `PASS_MIN` untouched.
- **`defense_context`** — audit #2 fix: motion proxy now ranges BOTH axes (`ball_y_range`
  added to the ctx dict). Ball counts as moving when EITHER axis p90-p10 range >=
  `min_ball_velocity`; both below → `ball_static`. Fail-closed preserved: <5 valid samples
  → `no_ball_motion_data` (D-37 unchanged).
- **`l3_evaluate`** — computes `marker_after3`/`jump3`; AFTER3 substitutes ONLY when both
  earlier after-windows are below the `window_median` min_n=3 floor (audit #6), never a
  third vote. New output fields: `reason` (`ok` / `marker_before_sparse` /
  `marker_after_sparse`), `jump_max`, `jump_time_ms` (argmax instantaneous displacement),
  `switch_detected` (== `responded`), `switch_latency_ms`, `t_response_first` (first
  instantaneous thresh crossing), `actor_before`/`actor_after` (before-median and
  max-jump-window median), `track_conf` (marked fraction over [t_cmd-1.3, t_cmd+3.5]).
  Existing keys/verdict semantics unchanged.
- **NEW `gate_changed(decide_ctx, keydown_ctx)`** — True when ok/phase/reason flipped
  between the two snapshots (stale-gate diagnostic); None when a snapshot is missing.
- **NEW `recheck_skip_reason(ctx)`** — `condition_timeout:<reason>` when the t_keydown
  re-evaluation fails; None when it passes. Same fail-closed reason family as the
  decide-time gate.
- **NEW `ball_kinematics(samples, t_now, win)`** — `{bx,by,vx,vy,speed,zone,conf,n}`:
  median position, least-squares velocity (radar-frac/s), speed, distance of ball from
  own goal line (`zone`), usable-sample fraction (`conf`).
- **NEW `new_record(idx, trial)`** — single source for the per-trial record schema incl.
  all D-44 keys (timings, gate snapshots, kinematics, `reason`, `response`, `arm`,
  `recheck`); every key present from creation, populated as the trial unfolds.
- **NEW `finalize_trial(rec)`** — builds the `response` block from `l3` and sets `reason`
  (skip reason on skips, l3 sparse reason on non-evaluable, `ok` otherwise). Response keys
  are present for EVERY trial — records include response fields even when
  `switch_detected=false`, per Sếp's "observe to 1 s, switch or not".
- **NEW `build_factorial_schedule(arm_reps=10, n_controls=5, holds=(200,400), seed)`** —
  arms `A{decide-gate,holds[0]}`, `B{recheck,holds[0]}`, `C{decide-gate,holds[1]}`,
  `D{recheck,holds[1]}` + `CONTROL`. Dealt in blocks of 4 (one of each arm, seeded-shuffle
  order) → same-arm runs can never exceed 2; controls interleaved one per 8-press chunk at
  a seeded position that always follows ≥1 press (never adjacent). Same seed → identical
  schedule.
- **`summarize`** — adds `evaluable_rate` (evaluable/fired presses), `false_switch_rate`
  (control-arm jump≥0.25 rate, = control_rate), `switch_latency` `{p50_ms,p90_ms,n}` over
  responders, `per_arm` breakdown keyed `A|B|C|D|CONTROL` (trials/skipped/fired/evaluable/
  responded/response_rate/evaluable_rate/latency p50+p90/`gate_changed` count), and
  `non_evaluable_reasons` histogram. Existing verdict/rate logic untouched.
- **`write_report`** — report.md lists the new summary keys, a per-arm table, and an `arm`
  column in the records table.
- **`main()`** — new args `--design {legacy,factorial}` (default `legacy`),
  `--seed` (materialized to `int(time.time())` when omitted, recorded in `meta.seed`),
  `--arm-reps` (10), `--factorial-controls` (5), `--factorial-holds` (200,400).
  Trial loop rewires as: decide-gate wait → `t_decide`/`t_gate`/`gate_at_decide`/
  `kinematics_decide` → keydown-time gate snapshot for EVERY press under
  `--condition defense` (`gate_at_keydown`/`kinematics_keydown`/`gate_changed`),
  ENFORCED only on recheck arms B/D via `recheck_skip_reason` → `t_keydown`/`t_keyup`
  around the ViGEm calls → pump extended to `max(AFTER3_WIN[1]+0.15, CONTAM_POST_S+0.05)`
  = 3.65 s → `l3_evaluate` + `finalize_trial` → PNGs at -1.0 s and +3.0 s (later window,
  audit #6) with `t_frame_capture` = the chosen crop's radar t. Crop retention raised
  4 s → 6 s so the +3.0 s frame exists at write time. Skips emit via `_emit_skip`
  (finalize + append + log), preserving the skip-record schema.

### `agent/actuator_test_test.py` (+20 tests, 65 total in module)

- `TestFactorialSchedule` — exactly 10/10/10/10/5, correct hold/recheck mapping per arm,
  no same-arm run >2, controls never adjacent, first control inside first 9 trials,
  seeded determinism (same seed identical, seed 1 ≠ seed 2).
- `TestRecheckArm` — `recheck_skip_reason` returns `condition_timeout:ball_static`
  (fail-closed) and None on pass/None; `gate_changed` semantics.
- `TestYMotionGate` — y-only motion accepted (x static, y range ≥0.05), both-axes-static
  still `ball_static`, sparse window still `no_ball_motion_data`.
- `TestAfter3Fallback` — after3 rescues all-sparse after-windows; after3 does NOT vote
  when after1/after2 carry data; `marker_before_sparse` reason populated.
- `TestT1R6Instrumentation` — all D-44 record keys present in a synthesized trial,
  kinematics keys + velocity math, `finalize_trial` response/reason on
  evaluable/skipped/non-evaluable paths, JSONL-serializability.
- `TestSummarizeR6` — summary exposes `response_rate`, `evaluable_rate`,
  `switch_latency.p50_ms/p90_ms`, `false_switch_rate`, `per_arm` (A–D + CONTROL),
  latency percentile math, skipped-arm accounting.

## Verification run (exact commands)

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py" -v
      → Ran 138 tests — OK (skipped=7). 118 pre-existing + 20 new, 0 failures.
    E:/NitroGen-main/.venv/Scripts/python.exe agent/actuator_test.py --help  → new args parse.
    git status --short → ONLY `M agent/actuator_test.py`, `M agent/actuator_test_test.py`.

Baseline before changes: 118 tests, same 7 skips — no regressions.

## D-44 binding conditions — each satisfied

1. **2×2, 40 press + 5 control, interleaved seeded order** — `build_factorial_schedule`:
   10 per arm, blocks of 4 guarantee no contiguous same-arm sub-sequences; seed recorded
   in `meta.seed` (+ `meta.design="factorial_2x2"`).
2. **Full timestamps + vx/vy + active-player state + non-evaluable cause** — `t_decide`,
   `t_gate`, `t_keydown`, `t_keyup`, `t_frame_capture`, `t_response_first`;
   `kinematics_decide`/`kinematics_keydown` with `vx,vy,speed,bx,by,zone,conf`;
   `actor_before`/`actor_after` (cursor positions before/after) + `track_conf`; `reason`
   + `l3.reason` + `summary.non_evaluable_reasons`.
3. **Observe post-keydown ≥1 s, switch or not** — pump runs to ~3.65 s for every trial;
   `response` fields populated even when `switch_detected=false`; third window 2.5–3.5 s
   added as sparsity fallback; after-PNG moved to ~+3.0 s.
4. **Separate response_rate / evaluable_rate / switch_latency / false_switch_rate** — all
   four in `summary`, plus `per_arm` breakdown keyed `A|B|C|D|CONTROL`.
5. **Champion + D-37/D-38 gates kept; no eval-driven tuning** — `window_median` min_n=3
   untouched; motion gate stays fail-closed (`no_ball_motion_data` on <5 samples);
   `JUMP_THRESH` untouched (no lowering, no auto-tuning); nothing outside the two
   whitelisted files modified.
6. **Stop condition support** — `INCONCLUSIVE` stop rule is an orchestrator verdict call;
   the implementation does not self-extend trials or adjust thresholds from eval results.

## Assumptions / risks

- `zone` in kinematics = radar-frac distance of ball.x from the OWN goal line (needs
  determinable goal side, else None); `conf` = usable-sample fraction in window. These
  are documented in `ball_kinematics`' docstring.
- `gate_at_keydown`/`gate_changed` for CONTROL trials stay None (no keydown exists);
  their `kinematics_keydown` is taken at t_cmd for schema parity.
- The recheck factor requires `--condition defense` (as in T1-r5); under `--condition
  none` arms B/D degrade gracefully to A/C behavior with instrumentation still recorded.
- `switch_latency_ms`/`t_response_first` are measured vs `t_cmd` (≈ t_keydown within ~ms)
  and are sample-level instantaneous crossings — diagnostic fields, not the
  median-based `responded` verdict.
- Decide→keydown gap is inherently small (gate wait loop exits into dispatch); the B/D
  recheck still captures decayed contexts, and `gate_at_keydown` on A/C arms records what
  the gate *would* have said at dispatch for the stale-gate analysis.
- Live campaign not run per card; real-match behavior (PNG timing, sample density at
  poll_hz=15 through the longer 3.65 s pump) is exercised only by construction.
