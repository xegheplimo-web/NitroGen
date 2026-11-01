# NitroGen Architecture Audit — 2026-11-01 (baseline BEFORE any refactor)

Scope: E:/NitroGen-main @ HEAD 5eafb9c (main). Sources: CRG graph (893 nodes / 10,938 edges / 80 files, fresh at HEAD), unittest, live probes, targeted greps.

## VERIFIED (tool-backed)

- **Tests:** `unittest discover agent` → **138 OK (skipped=7)** at HEAD — rerun twice today (after T-104 merge).
- **Perf:** `radar.extract` = **3.4 ms/frame** @ 2560×1440 (live probe). Inference p50 ≈ 1.5 ms (earlier verified session). Radar is NOT a bottleneck.
- **Security posture (grep-verified):** no `shell=True`, no `eval(`/`exec(` in agent/ + nitrogen/; `np.load(..., allow_pickle=False)`; checkpoints loaded via `torch.jit.load` (no pickle deserialization).
- **ONE exception:** `nitrogen/inference_session.py:45` — `torch.load(..., weights_only=False)` → arbitrary-code-execution surface IF a malicious .pt is supplied. Local-trust use only (team checkpoints).
- **bot_ui HTTP:** binds **127.0.0.1:8799** only, no auth (documented "local operator tool"). Any LOCAL process can drive the bot via /api — acceptable single-operator box; flag for multi-user future.
- **Elevated .ps1:** record_fc_admin.ps1, record_takeover_admin.ps1, auto_train_install.ps1 (previously reviewed scopes).
- **Coupling warning (CRG):** community `agent-pad` ↔ `nitrogen-key` — 17 cross edges (widest coupling seam in repo).
- **Knowledge gaps (54 total):** 15 isolated nodes (dunder/context managers — mostly fine), 20 untested hotspots, 4 thin communities.

## INFERRED (structural reading; needs code eyes before action)

- **Monolith #1:** `agent/actuator_test.py` = **1,217 lines** (T-104 pushed it from ~750). Testables concentrated; DR-test duplication inside `actuator_test_test.py` (769 lines).
- **Monolith #2:** `agent/play_bc_pad.py::main` = **389-line** do-everything function; **untested hotspot #1** (degree 231).
- **Untested hotspots (top):** play_bc_pad.main (231), train_bc.main (150), play_nitrogen_pad.main (143), record_takeover.main (131), audit_phases.audit_run (121), build_rich_dataset.build (112) — exercised only via live campaigns + smoke, no dedicated unit tests.
- **play_nitrogen_pad.py / record_takeover.py / build_rich_dataset.py** — legacy experiment paths alongside the T-104 pipeline; overlap increases maintenance cost without evidence they're needed for T-104→L3.

## UNKNOWN (do not decide without evidence)

- Whether `play_nitrogen_pad`/`fc_env`/`PixelOracle`/`aoe_env` capture backends are still load-bearing for the current lane (graph shows them, use-frequency not shown).
- XInput slot semantics under ViGEm pad lifecycle (pending GPT-P0 probe; blocked by fresh-match supply).
- `forward` methods flagged "dead" (33 items) — heuristic static-call false positives probable (TorchScript), but full prune-safety NOT established.

## Completed (feature ledger, verified by artifacts + tests)

- Radar HUD pipeline (3.4 ms/frame, robust), L1/L2/L3 actuator instrumentation (D-37/D-38 preserved), T-101 in-house audit PASS, 2×2 factorial runner + 138-test suite, provenance kit (3-state rights, DECODE_BLOCKED), golden_replay.py written (NOT yet launched as G1 recorder service), bot_ui operational (8799), champion policy_s3.pt live.

## Missing / next-value features (proposal order)

1. **slow-switch tracker** in actuator (Sếp-observed: switch DOES happen but slow; current jump_max misses gradual cursor transitions) — small instrumented metric, no threshold change. (T-105a candidate)
2. **fast-45 match-maker**: match supply control (bot can't press START by design) — needs explicit Sếp-approved design (find safe START-only-in-menu mode + phase detection).
3. Split actuator_test.py monolith (change-map first; needs Enter risk fixed: impact radius low, tests exist).
4. Train/train_bc untested hotspots — unit-test wrappers for deterministic parts (dataset math, gate/pause logic).

## Bottleneck/scale summary

- Runtime: radar fast, inference fast → NOT bottlenecks. The operating bottleneck is MATCH SUPPLY AVAILABILITY (two campaigns died at 11–13/45 records from radar-lost/match-end).
- Scalability risk: monolith growth rate (actuator_test.py +813 lines in one card) — keep T-series feature work in separate modules going forward.
- Security posture solid for a local lab box; single pickle-deserialization slot remains (recommend converting inference_session to jit too, or document trust boundary).
