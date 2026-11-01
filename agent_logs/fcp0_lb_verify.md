# fcp0_lb_verify — FC-P0 T1 actuator harness + T2 phase stats (verification-only)

- Cycle: `fcp0_switching` · Date: 2026-11-01 · Lane: verification-only, KHÔNG train/promote
- Python: `E:/NitroGen-main/.venv/Scripts/python.exe` (3.12.14), env-sạch runs

## Files added (no existing file touched)

```
new: agent/actuator_test.py            (T1 harness, stdlib core + guarded live path)
new: agent/actuator_test_test.py       (20 unit tests, stdlib only)
new: agent/phase_button_stats.py       (T2 analytics, pure stdlib)
new: agent/phase_button_stats_test.py  (16 unit tests, stdlib only)
new: out/fc/analysis/phase_button_stats_20261101_143027.md
new: out/fc/actuator_test_20261101_143048/, _143114/  (blocked-run reports)
```

Diff scope: `play_bc_pad.py` / `defense_controller.py` / `out/fc/bc/` / `agent/DECISIONS.md`
/ `.devin/` — **untouched** (git status shows only the new files above).

## T1 — `agent/actuator_test.py` — verdict: PAUSED (không chạy được live)

Harness implemented per spec (3 layers, 30 LB + 15 control, radar wait-match,
PNG crops, report.json+md, process gate). Real run attempted twice →
**BLOCKED_BOT_ACTIVE, rc=3** both times: 5 pad-driving processes detected —
auto_train watcher `agent.auto_train --poll 600 --allow-bot-concurrent`
(python 24152, python 35076, bash 12416, env 23760, tee 14796). Spec: exit with
report, kill nothing → nothing was killed.

Second blocker discovered after gate 0: `fczf` (FC ONLINE) **no longer has a
window** — game closed during the session (was open at start). So even with the
watcher stopped, T1 would report NO_WINDOW this session.

To run T1 for real (Sếp/Hermes):
1. Stop the auto_train watcher (PID 12416 tree) OR schedule the test between
   watcher-managed segments — the gate is designed to refuse whenever it is up.
2. FC ONLINE running INSIDE a real match (radar marker+ball visible).
3. `.venv/Scripts/python.exe agent/actuator_test.py --wait-match 600`
   → `out/fc/actuator_test_<ts>/report.json|md` (30 press + 15 control records,
   per-trial radar PNGs, per-hold rates, verdict + broken layer).

Marker-jump metric (calibrated on pad_run_s3_dc1): marker track flickers hard
(consecutive-sample displacement p99 = 0.70 radar-frac), so the harness uses
median-of-window positions (before ≈ t_cmd−0.8 s, after +1 s / +2 s) and
JUMP_THRESH=0.25 (a sprint tops ~0.11 frac/s → ~0.17 over the gap). Control
group measures the false-positive rate of exactly this metric on the same frames.

Verdict logic: L2 submit failure → FAIL_L2 · press rate ≥95% (evaluable) → PASS ·
press rate ≤ control+0.10 → FAIL_L3 (game ignores LB beyond background) ·
between → PARTIAL.

## T2 — `agent/phase_button_stats.py` — DONE

`out/fc/analysis/phase_button_stats_20261101_143027.md`

- `pad_run_s3_dc1` (6,404 frames, has radar): own-goal heuristic voted
  left=4,874 / right=809 / none=721 (side switch at half + dropouts visible).
  ATTACK 1,233f · DEFENSE 4,013f · UNKNOWN 1,158f.
- `pad_run_kb2v1_8`: SKIPPED — no radar.jsonl (spec-compliant, noted in md).
- Findings: SOUTH duty ~0.63 in BOTH phases (attack 21.2 ppm, defense 23.8 ppm —
  bot mashes pass/contain ~63% of frames regardless of context). EAST ~0.43-0.50.
  RT nearly unused (~1%). UNKNOWN phase still shows 0.37 SOUTH duty — inputs
  during radar-loss frames.
- Proposed per-phase spam thresholds emitted as data (1.5× observed 5s-window
  p95, rounded up) — several hit the 1.0 duty ceiling because the bot itself is
  the spammer; flagged in md that these are bot-relative, human-demo baseline
  needed before real gates.

## Tests — 36/36 PASS

```
$ .venv/Scripts/python.exe -m unittest agent.actuator_test_test agent.phase_button_stats_test -v
Ran 36 tests in 0.018s — OK (all names printed in verbose log)
py_compile rc=0 on all 4 new .py files
```

Coverage T1: marker pick (nearest-ball/no-marker/no-ball), window median,
L3 evaluate (clear switch / drift / flicker-immune / unevaluable), schedule
(30+15 interleave, deterministic), bot-process filter (hits, self, probe-exempt),
summarize (PASS/FAIL_L2/FAIL_L3/PARTIAL/unevaluable/per-hold), report IO.
Coverage T2: own-goal side (left/right/none), phase_of (attack/defense/unknown,
mirrored), rising edges (held≠press, gap, RT analog), analyze_rows (phase split,
rates, duration, radar!ok), propose shape, render_md.

## Gate status vs spec

| Gate | Status | Evidence |
|---|---|---|
| G-T1 | **PAUSED** | `out/fc/actuator_test_20261101_143114/report.{json,md}` — BLOCKED_BOT_ACTIVE (watcher) + NO_WINDOW (game closed). Harness ready; live trials need the two preconditions above. |
| G-T2 | **PASS** | `out/fc/analysis/phase_button_stats_20261101_143027.md` — table from 1 run with radar, heuristic assumptions documented, kb2v1_8 skip noted |
| G-Test | **PASS** | 36/36 unit tests OK, py_compile rc=0 |
| G-Int | **PASS** | zero diff to play_bc_pad.py / defense_controller.py; only new files |

## T3 — STOPPED per spec

T1 did not PASS → per spec "DỪNG — không sửa gì thêm". No DefenseController
config change, no new flags on play_bc_pad. When T1 eventually runs:
PASS → best_hold_ms = smallest hold with rate ≥0.95 is already emitted in
report.json (`summary.best_hold_ms`) for the flag-gated config proposal;
FAIL → report carries the broken layer + PNG evidence.
