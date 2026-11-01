# GAP_MATRIX.md — Unified Policy GATE-A (2026-11-02)
Rows = capability lane (directive §2/§6). Columns per GATE-A evidence. Deltas drive GATE-B/C.

| lane | data | code | metrics | verdict | next-owner |
|---|---|---|---|---|---|
| S01 situational awareness | radar blobs 15Hz VERIFIED; possession/attack-dir/score MISSING | radar.py live (G1 gate ok) | radar_coverage 1.00 VERIFIED | PARTIAL | GATE-B possession/attack-dir signal |
| S02 off-ball movement | frames exist, no segment tags | — | none | MISSING | GATE-B pilot tagging |
| S03 first touch | none | — | none | MISSING | GATE-B pilot |
| S04 short passing | implicit (south presses) | phase gates live | button-frame only, no pass outcome | MISSING | GATE-B outcome labeling |
| S05 through-pass creativity | none | T-113 geometry ready, needs receiver-space input | none | MISSING | after C signal |
| S06 aerial / wing attack | none | T-113 cross logic deterministic | none | MISSING | GATE-B cross events |
| S07 dribbling | joystick labels untagged; skill moves unobserved in VALID sessions | — | hold histograms only | MISSING | GATE-B (Apr-2026 gameplay combos UNKNOWN) |
| S08 shooting | EAST presses incl. attack zone, hold power uncalibrated | T-113 ShootingController (uncalibrated fallback) | shot quality proxy MISSING | PARTIAL (code) / MISSING (calib) | GATE-B hold_ms calibration RUNS |
| S09 individual defense | none | — | — | MISSING | GATE-B |
| S10 player switch | lb_presses=0 all 10 rounds VERIFIED | T-106 tracker existed | switch_success_proxy NOT_MEASURED | **KNOWN BUG LANE** | T-104 (in-progress; coordinate, no collision) + HUMAN pilot |
| S11 collective defense | none | — | — | MISSING | GATE-B |
| S12 set pieces & GK | THIÊU overlay evidence MISSING | T-113 FSM merged, NOT wired to play path; hold_ms uncalibrated | none live | PARTIAL (code) / MISSING (evaluate) | wire T-113 + 30-50 HUMAN events/type |
| S13 match management | scoreboard OCR MISSING | — | score fields MISSING | MISSING | GATE-B/C |
| perception / model | policy_s3 champion; bc trainers + eval_idle_metrics + calibrate_thresholds exist | 293 tests | offline val_button_acc 0.89–0.95 on vary candidates; NOT compared on locked holdout EXCLUSIVELY | PARTIAL | GATE-C T-110 GRU-BC benchmark vs per-frame BC (3 seeds if suff.) |
| runtime perf | fps_loop 9.62 vs target 12 / inference 1.61ms | — | per-stage p50/p95 MISSING | PARTIAL | GATE-B stage profiler |
| data governance | manifest QA/QC/leakage PASS VERIFIED; skill_tag/outcome unpopulated | T-109 done | — | PARTIAL | GATE-B QA harness extension |

## Top gaps blocking training quality (priority from directive §2)
1. **S10 switch data + bug close-out (T-104)** — bot never presses LB; HUMAN pilot sessions will
   supply real switch labels; colliding agents must not touch T-104 concurrently (policy §7.2).
2. **Per-stage latency profiler** — confirm 9.62Hz loop bottleneck (capture vs preprocess vs pad)
   before any "speed" claims (policy §4: don't confuse inference ms with loop fps).
3. **Hold_ms→shot power calibration runs** (S08) — uncalibrated state forces pass-only fallback.
4. **Set-piece HUMAN demos** (S12) — 30–50 events/type; FSM code ready, calibration MISSING.
5. **skill_tag segmentation** on VALID sessions to unlock per-skill sampling/curriculum.
6. **Scoreboard/possession ground truth** (S01/S13) — OCR or manual-tag lane, decide in GATE-B.

## Compute / resource status
- venv torch CUDA available (bot live device=cuda VERIFIED); VRAM ~20GB — enough for GRU-256;
  T-110 start plan: 16–32 temporal steps, cache embeddings, per directive §5.

## Rels
- AUDIT_BASELINE.md (fresh VERIFIED evidence), SKILL_CATALOG.yaml (13 domains),
  DATA_SOURCE_LEDGER.md (A–E + C.1 broadcasts NOT_USABLE).
- Governance: holdout immutable (session2, 2,573 frames); champion untouched until §6 gate.
