# Agent Report — T-107: Episode Metrics & Round Evaluator (infra; NO train, NO champion touch)

## Status: DONE — implemented + unit-verified (220 tests green; reads existing round dirs read-only)

The supervisor loop needs promote/continue/park decisions per finished round without
hand-parsing logs (GPT consult `docs/gpt_consult_upgrade_loop_20261101.md` §1-2).
`agent/round_evaluator.py` turns a round dir (`episode.jsonl` + `probs.jsonl` +
`radar.jsonl`/`records.jsonl`/`meta.json`/`summary.json`/sibling stdout log — all
optional except episode) into a metrics report with two verdicts: **G1** (data health)
and **G2** (in-match performance). **No existing file was touched**: the module is
additive, pure-stdlib, and never writes into the evidence dir (test-verified).

## Files

- `agent/round_evaluator.py` (new, ~800 lines incl. docstrings) — evaluator + CLI.
- `agent/round_evaluator_test.py` (new, 45 tests) — all spec-mandated cases on
  synthetic round dirs fabricated in tempdirs (deterministic, no game/pad/radar).
- `agent_report.md` (this file).

No other files. `git status` shows only the two new `??` files plus this report.

## Commands

    python -m agent.round_evaluator out/fc/bot_round_X [--json out.json]
    python -m agent.round_evaluator --aggregate dir1 dir2 ... [--json out.json]

    .venv/Scripts/python.exe -m unittest agent.round_evaluator_test -v   # 45 tests
    .venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py" # 220 total

## Verdict definitions (constants at module top; tunable by supervisor)

**G1 — data health** (`PASS | FAIL | NOT_EVALUABLE`) — "can this evidence be trusted?"

| verdict | condition |
|---|---|
| `NOT_EVALUABLE` | round dir or `episode.jsonl` missing, or zero usable rows |
| `FAIL` | any unparseable line; any row failing the base contract (`i,t,buttons,held,lt,rt,lx,ly,gate,lat_ms`); any timestamp regression (`t[k+1] < t[k] − 1µs`, episode or aux); aux clock mismatch (median `|t_aux − t_ep|` > 0.5 s over i-matched rows); pad owners > 1; any tracker-bearing record missing ≥1 of the 10 `TRACKER_RECORD_KEYS` |
| `PASS` | otherwise (radar/probs/records absence is reported, never failed — the runner flags are optional) |

**G2 — in-match performance** (`PASS | FAIL | SKIPPED`) — only when the round was
actually IN_MATCH with acceptable data quality.

| verdict | condition |
|---|---|
| `SKIPPED` | `G1 ≠ PASS`; OR match availability `NOT_MEASURED` (no radar marker evidence — `gate=1` alone cannot confirm IN_MATCH, menu greens leak the pitch gate); OR `in_match_frames = 0`; OR in-match span < `MIN_IN_MATCH_S` (10 s); OR radar coverage < `RADAR_MIN_COVER` (0.50) |
| `FAIL` | `match_availability < 0.20`, OR `stuck_action_ratio > 0.25`, OR (`switch_success_proxy` measured AND < 0.50) |
| `PASS` | all evaluated checks within bounds. `NOT_MEASURED` metrics do not gate — availability is the only entry ticket |

**Aggregate** (`--aggregate`): `usable_rounds` = rounds with `G1=PASS`; status `OK`
only when ≥3 usable (`AGGREGATE_MIN_ROUNDS`, the spec's ≥3-valid-rounds rule), else
`INSUFFICIENT_ROUNDS` (table + drivers still emitted, marked descriptive-only).
`drivers_of_difference` = per-metric `{min,max,median,min_round,max_round,spread}`
over usable rounds, zero-spread metrics excluded, sorted by spread desc.

## Metric formulas

| metric | formula / rule |
|---|---|
| `match_availability` | frames inside IN_MATCH / episode frames. IN_MATCH = FSM-parity segmentation of `live` frames (`radar.ok` ∧ ∃ `cls=="marker"` blob), hysteresis 2 consecutive to enter/exit. `NOT_MEASURED` when no radar rows align — **not** inferred from `gate` |
| `radar coverage` | radar rows whose `i` matches an episode row / episode rows (`ok_frac` = share of matched rows with `ok=True`) |
| `frame_gaps` | `dt_median_s`, `dt_max_s` (+`@t`), `gaps>1 s`, `missing_i` (episode only logs gated frames, so dt gaps = menu/capture stretches) |
| `timestamps` | regression count; `same_clock` via median `|t_aux − t_ep|` for probs/radar |
| `pad_lifecycle` | `owners` = count of `[pad] policy=` banners across the round's stdout logs (`<name>.stdout.log`, `<name>_stdout.log`, `*.log` inside dir); `meta.json` `pad` field as fallback (=1); `>1` → flagged |
| `record_completeness` | any row (episode or `records/trials/tracker.jsonl`) carrying ≥1 `TRACKER_RECORD_KEYS` must carry all 10 — contract imported from `agent/actuator_test.py` (fallback literal) |
| `switch_success_proxy` | tracker-confirmed presses (`switch_candidate=True` ∧ `evaluable=True`) / evaluable LB presses. Presses = contiguous `LEFT_SHOULDER` runs in `buttons∪held`, or `records.jsonl` rows `kind=press, button=LB`. Uses **only** the T-106 tracker keys — `jump_max`/`l3`/`response` are deliberately ignored; `switch_origin` breakdown kept (`lb`/`auto`/`ambiguous`/`unknown`) because auto-switch contamination is exactly why this stays a *proxy* |
| `switch_latency_p50_ms` | median `tracker.first_change_latency_ms` over confirmed presses |
| `stuck_action_ratio` | frames inside runs of identical commanded state (`buttons∪held`, `lx,ly,lt,rt`) sustained ≥ `STUCK_MIN_S` (4 s), all-empty commands excluded / total frames |
| `hold_histogram` | per button: contiguous down-runs (`b ∈ buttons∪held`), duration = `t_end − t_start + dt_after` (next row's dt; median dt at EOF). `holds`, `p50_s`, `p90_s`, `max_s`, fixed bins (`<0.1,0.1-0.3,0.3-0.5,0.5-1.0,1.0-2.0,2.0-5.0,>=5.0` s) |
| `possession_share` | share of frames labelled `home`/`away`/`none` — computed **only** when rows carry an explicit possession field (`r.possession` or `r.state.possession`); `NOT_MEASURED` otherwise (never inferred from ball position, per spec) |
| `defensive_recovery` | losses = `home→away|none` transitions; recovered = `home` regained within `DEF_RECOVERY_S` (5 s); `rate` = recovered/losses. Same signal requirement as above |
| `score_differential` | `home − away` from the last explicit score evidence (row `score` field `{home,away}`/`"a-b"`, or `score.json`/`score_events.json` sidecar). `NOT_MEASURED` otherwise — HUD OCR (`eval_run.py`) writes temp files into the run dir, violating read-only, and is intentionally out of scope |

## Real invocation (existing evidence)

    E:/NitroGen-main/.venv/Scripts/python.exe -m agent.round_evaluator \
        E:/NitroGen-main/out/fc/bot_round_T106_standby --json /tmp/t106_standby_eval.json

Actual output (verbatim numbers):

    inputs: episode=13464r(+0bad) probs=13464 radar=0 records=0 meta=no
            summary=yes stdout=['bot_round_T106_standby_stdout.log']
    G1=PASS  G2=SKIPPED
      G2: match availability not measurable: no radar marker evidence;
          gate=1 cannot confirm IN_MATCH (menu greens pass the pitch gate)
    frames=13464 span=1799.44s fps=7.48 gate_pitch=100.0%
    frame_gaps: dt_med=0.084s max=79.851s@472.039 missing_i=0 gaps>1.0s=51
    pad: owners=1 flagged=False
    switch: lb_presses=0 -> proxy NOT_MEASURED (no LB presses recorded)
    stuck: ratio=0.002 frames=27 events=7
    hold SOUTH: holds=529 p50=0.657s p90=2.908s max=78.586s
    hold EAST:  holds=491 p50=0.497s p90=2.579s max=81.419s
    hold NORTH: holds=44  p50=0.251s p90=0.9184s
    hold RIGHT_TRIGGER: holds=35 p50=0.083s (tap-class presses)
    possession_share / defensive_recovery / score_differential = NOT_MEASURED

Aggregate over all five existing rounds (`bot_round_auto_run_{1,2,3}`,
`bot_round_T106_{standby,wait1}`): **status=OK, usable=5, skipped=0, G2={SKIPPED:5}**
— every round passed G1 and none logged radar, so the only driver of difference is
`stuck_action_ratio` spread 0.0025 (`bot_round_T106_wait1` 0.0 →
`bot_round_auto_run_1` 0.0025; median 0.0016). This is exactly the telemetry
bottleneck the GPT consult flagged: the runner never passed `--radar-log`
(`meta.json` is also written only under that flag, play_bc_pad.py:236), so no
existing round can evidence IN_MATCH. Fix is a runner-flag change, not evaluator work.

## Spec → test mapping (45 tests)

| spec case | test |
|---|---|
| schema fail → G1 FAIL | `TestG1DataHealth.test_schema_fail_g1_fail`, `test_unparseable_line_g1_fail` |
| fully valid episode → G1 PASS | `test_valid_episode_g1_pass` (+ `test_radar_absent_still_g1_pass`) |
| no IN_MATCH → G2 SKIPPED | `TestG2Verdicts.test_no_in_match_g2_skipped`, `test_no_radar_g2_skipped` |
| IN_MATCH + good data → G2 PASS | `test_in_match_good_data_g2_pass` |
| hold-duration histogram math | `TestHoldHistogram.test_hold_histogram_math`, `test_hold_single_row_run_uses_median_dt` |
| switch proxy uses tracker fields, not jump_max | `TestSwitchProxy.test_proxy_uses_tracker_not_jump_max`, `test_proxy_math_tracker_confirmed_over_evaluable`, `test_records_file_source`, `test_no_lb_presses_not_measured`, `test_switch_latency_p50` |
| NOT_MEASURED possession/defensive when team side unknown | `TestNotMeasuredPaths.test_possession_not_measured`, `test_defensive_not_measured` (+ positive paths `test_possession_measured_when_signal_present`, `test_defensive_recovery_window`) |
| aggregate <3 rounds rule | `TestAggregate.test_aggregate_lt3_insufficient`, `test_aggregate_ge3_ok_with_drivers`, `test_aggregate_excludes_g1_fail` |
| timestamp regression | `TestG1DataHealth.test_timestamp_regression_g1_fail` (+ `test_aux_clock_mismatch_g1_fail`) |
| pad owner >1 | `test_pad_owner_gt1_g1_fail`, `test_pad_owner_two_logs_g1_fail` |
| tracker contract completeness | `test_tracker_incomplete_g1_fail` |
| G2 fail paths | `test_g2_fail_low_match_availability`, `test_g2_fail_stuck` |
| IN_MATCH hysteresis + value | `test_hysteresis_single_marker_frame`, `test_match_availability_value` |
| stuck math / idle / held-flow | `TestStuckRatio` (3 tests) |
| misc | missing/empty episode → NOT_EVALUABLE (2), frame gaps + missing_i (2), radar coverage partial, score NOT_MEASURED + measured, CLI single/aggregate/missing-dir (3), read-only evidence dir |

## Test counts (exact commands run)

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.round_evaluator_test -v
      → Ran 45 tests — OK.
    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py"
      → Ran 220 tests — OK (skipped=7). 175 baseline + 45 new, 0 regressions.
    E:/NitroGen-main/.venv/Scripts/python.exe -m py_compile agent/round_evaluator.py agent/round_evaluator_test.py → exit 0

Baseline before changes: 175 tests, 7 skips — unchanged elsewhere.

## Assumptions / design choices (documented, open to review)

- **`gate=1` is not IN_MATCH evidence.** The episode only logs pitch-gated frames
  and green menu/replay screens pass the gate (play_bc_pad.py:362); the FSM's
  `live` rule (radar_ok ∧ marker) is the only proven signal, so availability is
  `NOT_MEASURED` rather than gate-derived when radar is absent.
- **IN_MATCH hysteresis = FSM parity** (`stable_frames=2` both edges); a lone
  marker blip never opens a segment — verified by test.
- **Tracker keys are opt-in per record.** Round pipelines don't emit them yet;
  the evaluator mines them wherever they appear (episode rows for future runners,
  `records.jsonl`-style trial files today) and checks the 10-key contract on every
  tracker-bearing row. Legacy `jump_max`/`l3`/`response` fields are never read.
- **`held[]` unions with `buttons[]`** for both hold-duration and stuck commands —
  a press flowing into its min-hold is one continuous command, verified by test.
- **Pad ownership evidence is stdout banners** (`[pad] policy=` printed once per
  `VX360Gamepad()` construction at runner start). Two sibling spellings and
  in-dir `*.log` are all searched; `meta.json` `pad` is the fallback; none found
  = reported `owners=0` without failing (evidence may simply not be captured).
- **Scoreboard OCR deliberately excluded** — `eval_run.py`'s OCR path writes temp
  PNGs into the run dir (read-only violation) and needs winsdk; the metric takes
  explicit score fields/sidecars instead.
- **Thresholds are module constants** (`MIN_MATCH_AVAIL`, `MAX_STUCK_RATIO`,
  `MIN_SWITCH_PROXY`, `MIN_IN_MATCH_S`, `RADAR_MIN_COVER`, `STUCK_MIN_S`, …) and
  echoed in the JSON report under `constants` so the supervisor sees the gates used.
- **Non-blocking metrics**: frame gaps and clock offsets are reported, not gated —
  only the hard integrity checks (schema, monotonicity, same-clock, pad owners,
  tracker completeness) can fail G1.
