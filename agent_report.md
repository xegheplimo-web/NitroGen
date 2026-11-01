# Agent Report — T-106: Slow-switch tracker (diagnostic layer ONLY)

## Status: DONE — implemented + unit-verified (152 tests green; live trials NOT run, per card)

Sếp-observed ground truth: the LB press DOES switch players, but SLOWLY — the cursor
drifts onto the new player over ~1–2 s, so the instant `jump_max ≥ 0.25` check reads
`switch_detected=false` while the radar plainly walked. This card adds a pure-diagnostic
tracker around the keydown. **Nothing in the primary metric path changed**: `JUMP_THRESH`
(0.25), `l3_evaluate` semantics, `window_median` min_n=3, `defense_context` gates
(D-37/D-38), `summarize`/verdict logic, champion/policy files — all untouched.

## What changed (file:function)

### `agent/actuator_test.py` (additive only, ~+452 lines)

- **module docstring** — T-106 paragraph documenting the layer + updated the
  importable-core list. imports: `collections.deque`.
- **tunables** — `TRACKER_VERSION="t106.v1"`, `TRACK_PRE_S/TRACK_POST_S=3.5`,
  `TRACK_KEEP_S=9.0`, `TRACK_TELEPORT=0.10`, `TRACK_AMBIG=0.04`,
  `TRACK_CONFIRM_R=0.08`, `TRACK_ONSET_R=0.08`, `TRACK_STAB_R=0.03`,
  `TRACK_CENSOR_S=0.6`, `TRACK_MIN_SIDE=2`, `TRACK_MIN_MARKED=3`,
  `TRACK_HOLD_EXCUSE_S=0.15`, `TRACK_EVENT_DEDUP_S=0.5`. All primary tunables
  (`JUMP_THRESH`, windows, `PASS_MIN`, `DEF_*`, `CONTAM_*`) untouched.
- **NEW `class SwitchTracker`** — ring buffer (`deque`, pruned to `keep_s`)
  of radar observations. `push(t, marker, ok, ref)` stores
  `{t,x,y,conf,rx,ry}`: monotonic obs time, normalized marker position (None =
  lost), tracking confidence (1.0/0.0), camera reference point (own-blob
  centroid, else ball). `mark_event(t, name)` injects `{t,ev}` keydown/keyup
  markers into the same buffer; same-name duplicates inside
  `TRACK_EVENT_DEDUP_S` (0.5 s) are dropped keeping the first.
  `snapshot(anchor)` freezes the ±3.5 s window, **sorted by t** (out-of-order
  safe), as `{anchor, window, samples, events}`.
- **NEW `tracker_evaluate(win, events, anchor, t_keydown, pressed, l3)`** —
  the per-trial evaluator. Positions are camera-compensated (marker − ref) so
  whole-radar translation is not a switch. Identity tags (`mid`) are assigned
  here, not on push: a rebind needs the persistence lookahead a streaming
  assigner cannot do (flicker p99 = 0.70 radar-frac would mint false rebinds).
  Rebind = one step ≥ `TRACK_TELEPORT` that persists (next ≤2 marked rows
  within `TRACK_CONFIRM_R`) AND lands >`CONFIRM_R` from the tracked segment
  position — a flicker fails twice (jump-out never persists; jump-back lands
  on the same segment, a return not a rebind). A sustained step in
  [`TRACK_AMBIG`, `TELEPORT`) away from the segment = markers
  overlap/extremely close → `ambiguous` evidence, never an id.
- **NEW `_trk_row`, `_dist2`** — row normalizer (accepts tracker rows and raw
  radar rows `{t,ok,marker,ball}`) + hypot on tuples.
- **NEW `TRACKER_RECORD_KEYS`, `_tracker_defaults()`,
  `apply_tracker_result(rec, res)`** — the ten records.jsonl keys are copied
  to the record top level; the full result (metrics + trace) is attached as
  `rec["tracker"]`.
- **`new_record`** — gains the ten tracker keys (via `_tracker_defaults()`,
  all present from creation per the no-gap convention) + `"tracker": None`.
  Skipped trials keep the defaults: `evaluable=False`, everything else None —
  the observation window never formed.
- **`main()`** — instantiates `tracker` beside `samples`; `_sample_once`
  pushes every radar sample with ref = own-blob centroid (≥3 own blobs, most
  stable) else ball; keydown/keyup event markers stamped right after the
  `t_keydown`/`t_keyup` records; after `l3_evaluate` the trial evaluates the
  tracker window anchored on `t_keydown` (`t_cmd` for controls) with
  `pressed = (kind=="press" and l2_vigem_submitted is True)`, then
  `apply_tracker_result` — before `finalize_trial` (unchanged). No other live
  logic touched.

### `agent/actuator_test_test.py` (+14 tests, class `TestSlowSwitchTracker`)

Synthetic ~15 Hz tracks around a keydown at t=10.0 (helpers `_track`,
`_row`, `_snap`, `_eval`), one test per spec case + supporting rules.

## Metrics produced per trial (all inside `tracker` block; the ten record keys are the subset)

| field | meaning |
|---|---|
| `tracker_version` | `"t106.v1"` |
| `pre_window` / `post_window` | configured offsets `[-3.5, 0.0]` / `[0.0, 3.5]` vs anchor |
| `samples_observed` | rows inside the window (marked + lost) |
| `gap_ms` | largest inter-row timestamp gap inside the window (ms) |
| `net_displacement` | ‖p′_last − p′_first‖ over marked rows (camera-compensated) |
| `net_displacement_raw` | same without camera compensation (transparency) |
| `cumulative_displacement` | Σ‖p′ᵢ − p′ᵢ₋₁‖ — **SUPPORTING only, never standalone proof** |
| `max_jump` | mirrors `l3.jump_max` verbatim (legacy computation kept) |
| `marker_id_change` | ≥1 confirmed persisted rebind (identity tag count >1) |
| `first_change_latency_ms` | (t_onset − t_keydown)·1000; t_onset = first *sustained* departure ≥`TRACK_ONSET_R` from the pre-anchor (median of next-3 ≥ 75% radius, flicker-proof). None for controls / no onset. Negative = onset pre-keydown |
| `post_stability_ms` | onset → settled duration: earliest t whose position is never left by >`TRACK_STAB_R` for the rest of the window. **This is the slow-switch duration metric** (teleport ≈ 0, drift ≈ drift time). None if never settles |
| `t_onset` / `t_settled` / `anchor` / `anchor_pos` | timestamps + segment anchor used |
| `camera_shift` | net translation of the camera reference itself |
| `n_marked` / `n_marked_pre` / `n_marked_post` / `marked_frac` | coverage stats |
| `evidence` | `teleport` \| `drift` \| `ambiguous` \| None — drives the candidate |
| `switch_candidate` | evidence present: rebind OR net ≥ thresh OR sustained ambiguous-band step |
| `switch_confidence` | evidence weight (teleport 1.0 / drift 0.8 / ambiguous 0.4) × (0.35 + 0.65·marked_frac), else 0.0 |
| `switch_origin` | `lb` (onset > keydown, pressed) \| `auto` (onset ≤ keydown, or unpressed/control — game switched on its own) \| `ambiguous` (overlap evidence only) \| `unknown` (candidate but onset/keydown indeterminate) \| None |
| `censored_reason` | see matrix below; None when clean |
| `evaluable` | tracker-evaluable = no censor (**top-level, tracker-only**; `l3.evaluable` untouched) |
| `trace` | per-row `[t, mid, x, y, conf, ev]` + `events` list — the ring contents for post-hoc review |

## Censoring matrix (any hit → `evaluable=False`, metrics still computed on what was seen)

| `censored_reason` | trigger |
|---|---|
| `insufficient_samples` | < 3 marked rows in the whole window |
| `insufficient_pre_window` | < 2 marked rows pre-anchor, or ≥0.6 s unmarked leading stretch (no anchor/no pre context → lb-vs-auto unresolvable) |
| `match_end_in_window` | ≥0.6 s unmarked stretch reaching the post-window end (radar died and never returned — match end/cutscene) |
| `radar_drop_mid_window` | ≥0.6 s unmarked stretch strictly inside the window (radar loss with recovery) |
| `insufficient_post_window` | < 2 marked rows post-anchor |

The key-hold blind spot is **excused**: sampling pauses between keydown and
keyup (the hold sleep, ≤500 ms +0.15 s margin); only stretch length *beyond*
the hold overlap counts toward censoring. `gap_ms` still reports the raw
maximum (hold gap included) — honest stream description.

## Test counts (exact command run)

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py" -v
      → Ran 152 tests — OK (skipped=7). 138 baseline + 14 new, 0 failures.
    E:/NitroGen-main/.venv/Scripts/python.exe agent/actuator_test.py --help → parses.
    git status --short → ONLY `M agent/actuator_test.py`, `M agent/actuator_test_test.py`, `M agent_report.md`.

Baseline before changes: 138 tests, same 7 skips — no regressions.

## GPT-specified test case → test name mapping

| spec case | test |
|---|---|
| no-switch baseline | `test_no_switch_baseline` |
| slow-switch (gradual drift crossing 0.25 cumulative) | `test_slow_switch_gradual_drift` (also asserts `l3_evaluate` misses it — the bug this layer diagnoses) |
| immediate switch | `test_immediate_switch_teleport` |
| marker overlap (ambiguous) | `test_marker_overlap_ambiguous` |
| radar dropout mid-window (CENSORED) | `test_radar_dropout_mid_window_censored` |
| out-of-order timesteps | `test_out_of_order_timesteps` |
| camera move (whole-radar translation) | `test_camera_move_translation` |
| game auto-switch outside our LB window (origin=auto) | `test_auto_switch_outside_lb_window` (press-trial pre-keydown rebind + control-trial variant) |
| duplicate keydown events | `test_duplicate_keydown_events` |
| match-end inside window (CENSORED) | `test_match_end_inside_window_censored` |
| cumulative is supporting, never standalone | `test_cumulative_never_standalone_proof` |
| record schema (all 10 keys from creation + skipped defaults + JSONL-serializable) | `test_tracker_record_schema` |
| ring prune/sort/event separation | `test_ring_snapshot_prunes_sorts_separates` |
| flicker mints no rebind (0.70-frac noise floor) | `test_single_sample_flicker_not_a_rebind` |

## Assumptions / design choices (documented, open to review)

- `switch_origin` for a detected switch on a **failed-submission** press
  (`l2_vigem_submitted=False`) resolves to `auto` (our LB never reached the
  game; any switch is game-caused). RB probes are `pressed` trials like LB —
  `lb` reads as "our commanded press" for either shoulder.
- `evaluable` at record top level is the **tracker** evaluability (per card's
  key list); `l3.evaluable` inside the `l3` block keeps its meaning. Nothing
  downstream reads the top-level key (`summarize`, verify scripts use `l3.*`).
- `switch_candidate`/`origin` are still computed on censored trials (partial
  data is informative) — `evaluable=False` is the trust flag; consumers must
  check it before counting.
- A *sustained* [0.04, 0.10) step is inherently ambiguous (can't distinguish
  an overlapping-marker rebind from cursor noise) — flagged `ambiguous` for
  human review rather than silently dropped; never mints an identity change.
- `post_stability_ms` is defined as onset→settled latency (the "how slow was
  the switch" number), not the duration of post-change stability.
- Trace rows (~100/record) are embedded in `tracker.trace` — records.jsonl
  grows ~4 KB/trial, acceptable for a diagnostic layer and makes each record
  self-contained for post-hoc review.
- Live trials intentionally NOT run (orchestrator owns them). The live wiring
  is additive-only: `tracker.push` in `_sample_once`, two `mark_event` stamps,
  one evaluate+apply after `l3_evaluate`. `--no-press`, `--condition defense`,
  factorial and legacy designs all flow through the same path.
