# T1-r5 Independent Audit — moving-ball defense gate (T-101)

Auditor: independent verifier (fresh context; Devin unavailable).
Scope: re-derive the T1-r5 verdict from raw artifacts; do NOT trust the orchestrator.
Read-only on `out/fc/**`, `agent/actuator_test.py`, `agent/actuator_test_test.py`,
`agent/DECISIONS.md`; writes limited to this directory.

## 1. Test suite (Requirement 1)

Command (exact):
```
cd E:/NitroGen-main-worktrees/T-101
E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py"
```
Output (verbatim):
```
.................................................................s..ssssss............................................
----------------------------------------------------------------------
Ran 118 tests in 0.194s

OK (skipped=7)
```
**111 passed / 7 skipped / 0 failed** (the 7 skips are platform-gated Windows-only
tests). Suite matches the "118-test suite" claim. VERDICT: PASS.

## 2. Data audit (Requirement 2)

Independent recomputation from `records.jsonl` alone (script
`verify/t1r5_audit.py`, logic re-implemented from scratch; also cross-checked
`report.json.records == records.jsonl` → identical, True).

| Metric | Recomputed | report.json | Match |
|---|---|---|---|
| press attempts | 30 | (implied) | ✓ |
| gate-skipped presses | 1 (`condition_timeout:ball_static`) | skipped_trials 1 | ✓ |
| fired presses | 29 | press_trials 29 | ✓ |
| press evaluable | 24 | evaluable_press 24 | ✓ |
| press responded | 4 | responded 4 | ✓ |
| press rate | 0.16667 (4/24) | response_rate 0.1667 | ✓ |
| control trials | 15 | control_trials 15 | ✓ |
| control evaluable | 15 | evaluable_control 15 | ✓ |
| control responded | 0 | control_responded 0 | ✓ |
| control rate | 0.0 | control_rate 0.0 | ✓ |
| delta | +0.16667 (+16.7pp) | (not in schema) | computed |
| per-hold | only "200": n=29 ev=24 resp=4 rate=0.1667 | identical | ✓ |
| contaminated | 0 | contaminated_trials 0 | ✓ |
| L2 | 0 failures, 0 missing | same | ✓ |
| kb_log.jsonl | 0 bytes (no keys logged) | same | ✓ |

Numeric discrepancies vs report.json: **NONE** (automated diff of 10 schema
fields → `[]`; verdict in report = `PARTIAL`, recomputed verdict logic
(PRESS 0.1667 > CTRL 0.0 + 0.10 → above FAIL_L3 line, below pass_min 0.95) →
`PARTIAL` — consistent).

### D-37 invariant (no blind press)
All 29 fired presses: `defense_context.n >= 5` (range 5–14) AND
`ball_x_range >= 0.05` (range 0.0537–0.8207). Violations: **0**. VERDICT: PASS.

### D-38 invariant (fail-closed window medians)
Every evaluable trial has every present l3 window with `n >= 3`.
Violations: **0**. The 5 non-evaluable fired presses (i=28, 32, 37, 40, 41) all
failed via `marker_before=None` or both after-windows empty → correctly excluded
from rates; the stored `l3.evaluable=false` flags agree with the re-derivation.
Note: 5/29 (17%) fired presses were non-evaluable — a measurement gap, not a
gate bug (they are honestly excluded, fail-closed).

### Orchestrator claim "jump2 max window in 3/4 responded"
Responded presses: i=11 (j1 0.0345 / j2 0.2873), i=19 (0.4124/0.5824),
i=20 (0.5991/0.6552) → after2 window max in 3 cases; i=35 has j1=0.2586 with
after2=None (window n<3). Claim **VERIFIED**.

## 3. PNG spot-check (Requirement 3) — 5 highest-jump press trials

Files verified present: `t007/011/019/020/035_press_200_{before,after}.png`
(531×289 RGB each). Evidence method: native image inspection plus
pixel-difference clustering (`verify/t1r5_audit.py --png`); marker positions from
the stored radar medians cross-checked against visible symbols.

| Trial | jump | Before crop | After crop | Verdict |
|---|---|---|---|---|
| t020 | 0.6552 | cursor visible top-right area (stored 91%,20%) | top-right marker gone; new change clusters at ~62%,53% and ~41%,58% (center-left) — 6.7% pixels changed | DISPLACED — consistent with real rebind |
| t019 | 0.5824 | cursor near center (48%,53%) | change clusters concentrated top-right (92–95%, 3–25%) + mid-right band — 12.1% changed | DISPLACED — consistent |
| t011 | 0.2873 | cursor top-right column (80%,21%) | vertical change band x≈80–89%, y≈25–53% — 5.9% changed (y-move 21%→50%) | DISPLACED (vertical) — consistent |
| t035 | 0.2586 | cursor + ball cluster visible left-half (~26%,46%) | **no bright cursor symbol found in after crop** (brightest-pixel scan empty); heavy scene change (18.2%) | MARKER LOST in after crop — consistent with stored after2=None (n<3); the response rests on the after1 median only, visually NOT confirmable in the after PNG |
| t007 | 0.1965 | cursor near center (55%,51%) | moderate scene change, right-side clusters, no clean cursor teleport | displacement 0.1965 < 0.25 thresh → correctly NOT counted as response (threshold working; no false positive) |

Caveat (code-documented): the "after" PNG is captured at `t_cmd + AFTER2_WIN[0]`
(+1.7 s), so trials whose jump is carried by the after1 window can legitimately
not show the displaced cursor in the after crop (t035 case).

VERDICT: 4/5 confirmable against stored radar medians; t035 honestly flagged
marker-lost; t007 confirms the 0.25 threshold rejects sub-threshold motion.

## 4. report.json schema check (Requirement 4)

Summary contains every key the campaign spec requires: verdict, layer_broken,
press/control trial counts, evaluable/responded counts, response_rate /
control_rate, per-hold table, skipped_trials + skip_reasons, contaminated
counts, alt-button fields, best_hold_ms, pass_min. Numbers match the
recomputation to within rounding (see table §2). `report.json.records` is
identical to `records.jsonl`. VERDICT: PASS.

## 5. Cross-run consistency (Requirement 5)

T1-r3 recomputed from its own `records.jsonl` (official report.json is CORRUPTED
provenance: overwritten by a retry run → verdict NO_MATCH, 0-rate summary, but
23 records still on disk; matches DECISIONS.md D-34):

| Run | press | control | delta | verdict |
|---|---|---|---|---|
| r3 (rebuilt) | 2/10 = 20.0% | 2/11 = 18.2% | +1.8pp | FAIL_L3 |
| r4 | 4/34 = 11.8% | 1/10 = 10.0% | +1.76pp | FAIL_L3 (hold-200 only: 2/9 = 22.2%) |
| r5 (moving-ball) | 4/24 = 16.7% | 0/15 = 0.0% | +16.7pp | PARTIAL |

Recomputed r3 numbers exactly match the pre-existing
`t1r3_live_defense_hold200/report_rebuilt.json` (press 12 fired/10 ev/2 resp
rate 0.2; control 11/11/2 rate 0.1818; delta 0.01818) — independent
confirmation.

**Is the r5 moving-ball gate a real improvement over the r4 zone-only gate?**
The delta certainly is bigger (+16.7pp vs +1.8pp), BUT:
- The improvement is driven by the CONTROL rate dropping (18.2%→10%→0%), not by
  the press rate rising (r5 press 16.7% is *lower* than r3's 20.0% and lower
  than r4's hold-200-only 22.2%).
- Control false-positive counts are tiny and noisy (2/11, 1/10, 0/15).
- Fisher exact on r5 (4/24 vs 0/15): **p ≈ 0.146 — NOT significant**.
- r4 press-vs-control (4/34 vs 1/10): p ≈ 1.0 — noise.
CONCLUSION: r5 is directionally the best run yet and artifact-free (0
contaminated, 0 gate violations), but the data does NOT yet support a claim of
genuine signal above background; verdict PARTIAL (not PASS) is the correct
conservative reading. More reps would be needed for significance.

## 6. Gate-logic review (Requirement: bugs reported, not fixed)

Scrutinized `agent/actuator_test.py` (defense_context L169-257, window_median
L107-132, l3_evaluate L139-160, summarize L318-411) and
`agent/phase_button_stats.py` (own_goal_side L70-76, phase_of L79-85).

No functional bug reproduces in the r5 run. Findings (report, not patch):

1. **p90-p10 is a truncated rank-index approximation** — actuator_test.py:218-219.
   `p10_idx=int(0.1*(n-1))`, `p90_idx=int(0.9*(n-1))` are not true quantiles
   (e.g. n=10 → p10 index 0 = the exact minimum). Direction is conservative
   (tends to under-state range → fail-closed toward `ball_static`), so it cannot
   produce blind presses, but the docstring's "p90-p10" overstates the precision.
   Repro: `bx=[0,0,0,0,0,0,0,0,0,1]` → idx 0 and 8 → range = 1.0 (= max-min,
   not p90-p10 = ~0.9). Cosmetic/precision issue.
2. **Ball motion measured on the x-axis only** — line 216. A ball moving purely
   vertically (e.g. a byline cross at x≈0.1 while ball.x stays flat) is
   classified `ball_static` though visibly moving. Design limitation of the
   "moving-ball" proxy, fail-closed direction.
3. **`press_trials` excludes gate-skipped presses** (summarize L330-331) — the
   report's "press_trials=29" is fired presses, not the 30 scheduled attempts.
   Matches the task-card wording, but the schema key name is misleading;
   document or rename in a later version.
4. **per-hold `n` counts contaminated trials while `evaluable` excludes them**
   (summarize L355-361). Moot for r5 (0 contaminated) but the per-hold rate
   denominator can differ from `n` even with zero skips — documented behavior,
   not a defect.
5. **Zone-check cannot be bypassed by an ambiguous own-goal side**: verified
   `own_goal_side` never returns None when own blobs exist, and `phase_of`
   returns UNKNOWN (rejected) if side were None. No hole found.
6. **17% of fired presses non-evaluable** (5/29): fail-closed exclusion is
   correct behavior, but it shrinks the effective sample; worth widening the
   post-press pump or marker-detection robustness in future runs.

Historical note (not bugs in current code): r3/r4 records were produced by the
pre-D-37 gate and contain fired presses with `defense_context.n` 1-4 and
`ball_x_range=None`; retro-active D-37/D-38 checks flag 14 r4 presses and 12 r3
presses — expected for the old binary, all cured in r5.

## 7. Provenance

- r5 report.json + records.jsonl + report.md mutually consistent;
  `report.records == records.jsonl` byte-equal after parse.
- r3 report.json confirmed corrupted (retry overwrite, NO_MATCH, empty rate
  fields) — campaign caveat validated; r3 verdict survives via
  `report_rebuilt.json` + DECISIONS.md D-34, both independently reproduced here.
- kb_log.jsonl empty (0 bytes) → no contamination possible; consistent with
  contaminated_trials=0.

## Commands executed (exact)

```
cd E:/NitroGen-main-worktrees/T-101
E:/NitroGen-main/.venv/Scripts/python.exe verify/t1r5_audit.py
E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*test*.py"
E:/NitroGen-main/.venv/Scripts/python.exe verify/t1r5_audit.py --png
(+ ad-hoc python one-liners inside out/fc/t1r5_live_defense_moving_ball_v2 for
  Fisher exact, report-vs-records equality, per-trial l3 dumps)
```

## Overall verdict of this audit

`verify/t1r5_result.json` status **PASS** — orchestrator's T1-r5 report is
accurate, gates behaved as designed (D-37/D-38 hold), verdict PARTIAL is
correctly derived; statistical-significance caveat noted in §5.
