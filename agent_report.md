# Agent Report — T-116 GATE-B P0: pilot harness + stage profiler + skill tagger

## Status: DONE — implemented + unit-verified (327 tests: 293 baseline + 34 new, all green; 7 pre-existing env skips, 0 errors in this venv)

Authority: UNIFIED POLICY directive (2026-11-02) §4 (P0 capture/QA before train)
+ §7 GATE-B. Base: `main @ 06add81`. **No champion/policy/radar/matchmaker
changes. No game interaction — everything below was built and verified
offline/synthetically while the bot runs live in another shell.**

Scope honoured strictly — files touched:

| file | kind |
|---|---|
| `agent/stage_timings.py` | new |
| `agent/stage_timings_test.py` | new (8 tests) |
| `agent/pilot_recorder.py` | new |
| `agent/pilot_recorder_test.py` | new (12 tests) |
| `agent/skill_tagger.py` | new |
| `agent/skill_tagger_test.py` | new (14 tests) |
| `agent/play_bc_pad.py` | patched, **exactly 10 added lines, 0 removed** |
| `docs/PILOT_RUNBOOK.md` | new |
| `agent_report.md` | this file |

**T-104 collision avoidance — untouched files** (verified via `git status`):
`agent/learning_loop.py`, `agent/auto_train.py`, `agent/eval_idle_metrics.py`,
`agent/calibrate_thresholds.py`, `agent/build_replay_kb3.py`,
`agent/eval_checkpoint.py` — plus `out/fc/bc/holdout.json`, `data/manifests/*`,
`data/feature_cache/*` (the lock tables / data lanes T-104 and the training
pipeline own). `agent/dataset_qa.py`, `agent/round_evaluator.py`,
`agent/record_pad.py`, `agent/radar.py` were **read/imported only**.

## 1. `agent/stage_timings.py` — per-stage p50/p95 profiler

`StageTimer(enabled, out, clock)` — a boundary profiler. `begin()` commits the
pending row and opens a new one; `tick(name)` attributes wall-since-last-mark
to `name`; `stage(name)` is the context-manager form; `summary()` gives
n/p50/p95/mean over complete rows. Rows stream to
`<record>/stage_timings.jsonl` (write+flush per row — same crash-safe
convention as `episode.jsonl`). Pure stdlib; `enabled=False` makes every call
a no-op — **zero behaviour change when the flag is absent**.

Stage vocabulary (loop order): `capture` (DxgiCapture.grab), `preprocess`
(occlusion guard + resize + pitch gate v3 + phase-skip prompt check),
`inference` (stack+tensor+model+sigmoid+cpu readback), `radar`
(`radar.extract`, ~0 when `--radar-log` off), `pad` (PlayCore decision + dc log
+ ViGEm apply), `log` (radar/hud/video/jpeg/episode/probs writes). The
rate-limiter sleep + tail land in derived `other = total − sum(stages)`.
Skip-path iterations (unfocused/occluded/off-pitch/grab-None) commit as
incomplete rows — counted, excluded from stage p50/p95, so pause churn never
pollutes the numbers.

### play_bc_pad.py patch — the one existing-file edit

Exactly **10 added lines** (`git diff --numstat` = `10 0`):

```
+from agent.stage_timings import StageTimer            (imports)
+    ap.add_argument("--stage-timing", action="store_true", help=...)   (argparse)
+    st = StageTimer(enabled=args.stage_timing, out=out) (after `out = ...`)
+        st.begin()                                     (top of while body)
+        st.tick("capture")      after cap.grab()
+        st.tick("preprocess")   after phase-skipper prompt check
+        st.tick("inference")    after probs/axes cpu readback
+        st.tick("radar")        after radar_extract block
+        st.tick("pad")          after pad.update() block
+        st.tick("log")          after probs_fp write block
```

### Expected per-stage shape (GATE-A VERIFIED anchors + synthetic dry-run)

GATE-A (AUDIT_BASELINE §5, v5_r2): fps_loop **9.62 vs target 12**, dt median
84 ms, inference p50 **1.61 ms** / p95 2.18 ms → loop bottleneck is
capture+preprocess+log, NOT inference (the exact pitfall directive §4 names).
`radar.py` docstring measures extract ≈ 2.4 ms/frame live. So the expected
profile of a gated iteration at 12 fps (83 ms budget): work ≈ 20–35 ms, the
rest is `other` (rate-limiter sleep) — **unless** log writes (JPEG churn) or
the phase-skipper OCR spikes inflate p95.

Synthetic dry-run (120 iterations, FakeClock, GATE-A-shaped jitter + a 5%
log-stall injection — `agent/stage_timings_test.py` machinery):

| stage | p50_ms | p95_ms | mean_ms |
|---|---|---|---|
| capture | 5.24 | 8.56 | 5.55 |
| preprocess | 9.88 | 14.10 | 9.98 |
| inference | 2.06 | 2.98 | 2.07 |
| radar | 2.49 | 4.16 | 2.66 |
| pad | 0.88 | 1.40 | 0.93 |
| log | 10.82 | **47.64** | 13.38 |
| other | 57.16 | 60.80 | 57.14 |
| **total** | 89.34 | 129.67 | 91.71 |

This is the shape to expect: inference flat ~2 ms; `log` p50 ~10 ms with a
heavy p95 tail (JPEG/disk stalls are the prime suspect for dt p95 = 145 ms);
`other` ≈ 57 ms of idle budget. Real numbers land after the next recorded
segment runs with `--stage-timing` — the flag is OFF everywhere else, so the
live bot is unaffected.

## 2. `agent/pilot_recorder.py` — HUMAN capture CLI + QA gate

```
python -m agent.pilot_recorder --out out/fc/dataset/<name> --seconds N
    [--context attack|defense|mixed] [--gameplay-version <free-text>]
    [--input-source pad|keyboard] [--calibration-seconds 20] [--qa-* ...]
```

Records the real controller/keyboard + `dataset.jsonl` + `radar.jsonl` +
`frames/` + `video.mp4`, reusing `record_pad` primitives by import
(`read_pad`/`read_keyboard`/`parse_key_map`/`load_xinput`/`pick_pad` +
`BUTTON_MASK_TO_TOKEN`/`TRIGGER_THRESHOLD`), `DxgiCapture`, `CaptureGuard`,
`radar.extract`. Never runs a model, never presses pads, never touches menus
or the holdout. meta.json: `episode_type=human_pilot`, `label_source=HUMAN`,
`rights_status=own`, `context`, `gameplay_version` **verbatim free-text**,
input scheme + controller-map version + argv.

**QA gate** (the "Không thu hàng giờ khi pilot fail" rule): at
`--calibration-seconds` (default 20) the harness scores the label stream —
`timestamp_skew_ms_p50/p95` (|dt−period|), `drop_frame_rate`,
`double_label_count` (duplicate `i` + sub-2.5-sample bounce),
`stuck_button_count` (digital token held ≥3 s; analogue triggers exempt —
holding sprint is normal), `keyboard_vs_pad_mismatch` (raw input word vs
emitted tokens), `radar_coverage`. Any threshold exceeded → `pilot_qa.json`
(fail reasons) + **exit 4**; pass → banner + continue to `--seconds`.
`pilot_qa.json` is written atomically (tmp+replace) in both outcomes.
Exit codes: `0` done+pass · `4` QA fail · `2` setup abort (no window/pad/stack).

## 3. `agent/skill_tagger.py` — offline per-skill segmenter

Pure functions over logs; deterministic; no video decode (frames never
opened). Reads `dataset.jsonl` (record_pad `buttons` tokens **and**
record_fc-era `keys` names via the canonical FO4 map shared with
`episode_finalize.py`: `KeyS`→SOUTH, `KeyD`→EAST, `KeyA`→WEST, `KeyW`→NORTH,
`KeyQ`→LB, `KeyZ`→RB, `KeyC`→LT, `KeyE`→RT) and `episode.jsonl` (bot rows),
aligns `radar.jsonl` on `i` (file-name digits fallback).

- **switch**: every LEFT_SHOULDER depress → segment; when radar exists the
  evidence records marker ('+' cursor) position before/after + jump distance
  (T-106-tracker-shaped success evidence).
- **pass**: SOUTH depress + handoff inside 1.2 s — ball relocates ≥0.08 or
  marker teleports ≥0.20 (control moved to receiver); else `null`/`no_handoff`.
- **shot**: EAST depress + shooter (ball, marker fallback) in the opponent
  third (`--attack-direction right|left|auto`; auto = median own-blob x).
- **defense**: contiguous windows, radar ok + ball in own third + input
  active, merge ≤0.5 s holes, emit ≥0.8 s.
- **null tag**: radar-less or evidence-less candidates are logged with
  `skill_tag: null` + `reason` (`no_radar`/`no_handoff`/`not_opp_third`/
  `no_position`) — the required "no tag for missing radar" behaviour.

Output: `skill_tags.jsonl` (byte-stable, sha256-verified in tests) +
`skill_tags.summary.json` coverage ledger (per-session radar coverage,
per-skill counts, totals).

### Dry-run on the real ledger (offline, read-only — sanity check)

`--ledger E:/NitroGen-main/out/fc/ledger.jsonl --attack-direction auto` →
13 VALID sessions, **4746 events: 134 switch / 235 pass / 66 shot / 81
defense / 4230 null** (sha d56ccab6…). Cross-checks that came out consistent:
`run_20261101_live` and all no-radar sessions → `lb=0`-compatible nulls;
`pad_run_s3_dc1` (the defense-controller run) → 134 switch + 167 pass
segments; `session1`/`session2`/`kb2` → 0 geometry tags (no radar.jsonl —
exactly the gap the GATE-B pilot sessions will fill, since pilot_recorder
writes radar.jsonl natively).

## 4. `docs/PILOT_RUNBOOK.md` — operator manual

Setup + the three context commands (attack/defense/mixed verbatim), the QA
gate table (metric → meaning → default limit → exit 4 semantics), the
do/don't list for Sếp (**no Alt-Tab, keep window focus, no macros/injected
input, don't hold buttons "to be safe"**, occlusion guard drops covered
frames), artifact table, and the post-session tagger/profiler commands.

## 5. Verification

| check | result |
|---|---|
| `python -m unittest discover -s agent -p "*_test.py"` | **327 run, OK** (293 baseline + 34 new; 7 pre-existing skips; `radar_test` cv2-error absent in this venv) |
| `git diff --numstat agent/play_bc_pad.py` | `10 0` — 10 added, 0 removed |
| `python agent/play_bc_pad.py --help` (real venv) | parses; `--stage-timing` present |
| imports in cv2-less env | `stage_timings`, `pilot_recorder`, `skill_tagger` all import (stdlib tops) |
| `py_compile` all touched files | clean |
| real-ledger tagger dry-run | deterministic sha, sane coverage table |

Required-test coverage map: ON/OFF equivalence + default-off no-op
(`test_disabled_is_noop`, `test_on_off_equivalence_same_path`), stage
durations + other (`test_stage_durations_and_other`), skipped/incomplete rows
(`test_skipped_iterations_counted_not_written`,
`test_incomplete_row_not_complete`), CM form (`test_context_manager_stage`),
p50/p95 (`test_summary_percentiles`), runner wiring
(`test_play_bc_pad_flag_patch`); QA pass/fail paths incl. skew, drop,
double-label (bounce **and** duplicate-i), stuck-button, mismatch, radar,
insufficient-rows, **exit 4** (`qa_exit_code` asserts in every FAIL test),
pilot_qa atomic write, manifest fields (gameplay_version verbatim,
human_pilot/HUMAN); skill tagger switch-from-LB-history, key-name mapping,
pass handoff (ball-move **and** marker-jump), shot-in-opponent-third +
direction flip, defense window + idle rejection, null-on-missing-radar,
ledger discovery, **stable sha**; runbook exists + parseable headings.

## 6. Caveats / notes for next lane

- `attack_direction` is a CLI/config parameter, never inferred per-event —
  auto = median own-x heuristic; halves flip it mid-match, so per-segment
  callers should prefer explicit `left|right` when known (documented in
  runbook + tagger docstring).
- `double_label` bounce bar = 2.5×frame-period edge gap (release+repress
  inside ~1.5 samples at 15 fps — impossible as a deliberate double-tap).
- `null` tag rows are candidates awaiting radar — a radar-enabled pilot
  session (or a future radar re-extract over frames/) turns them evaluable;
  they are deliberately NOT dropped so the coverage ledger shows the gap.
- stage `other` deliberately contains the rate-limiter sleep — it is the
  answer to "where did 84 ms go", not measurement noise.
- `pilot_recorder` aborts with exit 2 at setup when `radar`/cv2 can't import
  (a pilot without radar is useless for skill tags); a session that ends
  before the calibration window is still QA-scored on what exists — below
  `min_rows` it FAILs (exit 4), which is the intended "couldn't verify"
  disposition.
