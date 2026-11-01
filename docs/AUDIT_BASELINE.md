# AUDIT_BASELINE.md — NitroGen Unified Policy GATE-A (2026-11-02)
Role: Hermes = Lead Orchestrator; **Devin CLI = single coding agent**. Everything below is
freshly verified in-repo today (not copied from prior reports); legacy numbers re-checked where
they exist. Convention: **VERIFIED** = checked by tool output today; **PARTIAL/UNKNOWN** where
noted; nothing invented.

## 1. Repo & State (VERIFIED)
- repo: `E:/NitroGen-main`, HEAD **`f41288b`**, clean tree (only `data/` untracked, ignored)
- tests: **293 OK** (278 post-T-113 + 15 T-108; 7 skipped are baseline-inherited cv2 env skips)
- TASKS: done = T-105/T-106/T-107/T-108/T-109/T-113 · in_progress = T-104 · blocked =
  T-102 (OWNER_HOLD per Sếp) · T-103 (RIGHTS_UNVERIFIED) · queued = T-110, T-115
- runtime running right now: overnight supervisor `proc_7f6996bae708` (`--matches 6
  --no-match-auto-park`), bot champion policy_s3.pt focused pid 3564 — NOT disturbed (per §8)

## 2. Checkpoints (VERIFIED paths + SHA-256)
| artifact | sha256 (prefix) | bytes | status |
|---|---|---|---|
| `out/fc/bc/policy_s3.pt` **CHAMPION** | `9557da8697ff15db91aa2ab68dfb24547465d6c037c8b1914c3aa6a174a72410` | 44,959,791 | VERIFIED — live in bot |
| `cand_kb2v1.pt` | `5632a85530ee9d6457d950ba8a2baf4f2312c1c95b3760f57c8535ae2f3e2a41` | 44,960,054 | offline PASS only, **NOT promoted** (VERIFIED) |
| `cand_kb3_idle01.pt` | `17aeebdc2a9483fb563aec8919d7653213ebc0774c925211e107fedb7a8d9f9c` | 44,961,945 | candidate, not promoted |
| `cand_kb4_posfix.pt` | `9597819e70803c7002dca9e5698e2d194ac7f39f48520c6bcae2c7d70d1e46af` | 44,961,689 | candidate, not promoted |
| `cand_s2run.pt` / `cand_smoke.pt` / `policy.pt` / `policy_l4.pt` | see fs manifest | — | historical/experimental |

## 3. Human data — ground truth (VERIFIED via `data/manifests/train_manifest_20261102.json`)
Split (session-level, leak-free — leakage **PASS 0 findings**):
| session | split | frames | duration_s | label_source | state |
|---|---|---|---|---|---|
| session1 | train | 10,597 | 897.69 | HUMAN | VALID |
| run_20261101_humandemo1_kb2 | val | 17,371 | 1,199.92 | HUMAN | VALID |
| session2 | **holdout (immutable)** | 2,573 | 221.92 | HUMAN | VALID |
| session3 | excluded | 50,622 | 3,550.8 | human_correction | **INVALID** — `verdict.json`: buttons/frame 0.0 (label channel absent), gap_share 0.441 |

Manifest protections: merkle sha256 over every frame, session-level split only (D-46e),
holdout never consumed for train/early-stop, `feature_schema_hash=aa4893b9d53d64bc`,
`encoder_hash=9557da86` (= champion), caches: `data/feature_cache/human/` (train+val only),
bot caches isolated `…/bot/` labelled `bot_observation` (never BC labels, D-44).

## 4. Bot-eval telemetry (VERIFIED, diagnostic only — not training data)
- v5 rounds r1–r6: **6/6 G1=PASS, 6/6 G2=PASS**; availability 0.727/0.784/0.757/0.677/0.507/0.387
  (r5–r6 low from post-match no-match stretches — now mitigated by T-108 auto-park)
- **lb_presses = 0 in all rounds → switch_success_proxy NOT_MEASURED** (known LB/switch bug lane)
- v4 rounds r1–r4: 4/4 G1+G2 PASS, radar_coverage 1.00 in r1

## 5. Runtime performance (VERIFIED on v5_r2, 8,656 rows)
- fps_loop = **9.62 Hz** (target 12 — gap explained below), dt median **84 ms**, dt p95 145 ms
- inference latency p50 = **1.61 ms**, p95 = 2.18 ms → **loop bottleneck is capture+preprocess,
  NOT inference** (exactly the pitfall §4 of the directive warns about)
- per-stage profiling beyond loop/inference: **PARTIAL** (capture/pad/steps not separately timed)

## 6. Mapping (keyboard/Xbox, attack/defense contexts)
- VERIFIED in code (`agent/record_pad.py`, bot_ui): EAST=B shoot, SOUTH=A pass, WEST=X,
  NORTH=Y; LT/RT analogs present
- **experimentally re-verified in CURRENT gameplay build (April-2026 gameplay update): UNKNOWN**
  → GATE-B pilot required (LB/RS switch target, cooldowns, attack/defense differences)

## 7. Gameplay version (UNKNOWN/PARTIAL)
- Directive cites FC Online Gameplay 12th (30/03/2026). Installed client version at runtime was
  never logged by our pipeline — must be captured in GATE-B pilot (`--hud-every` + version note).

## 8. Capabilities per directive §1 re-check
| claim from prior reports | fresh verdict |
|---|---|
| ~220 tests | VERIFIED, now **293** |
| 3 human sessions | partially WRONG — 3 VALID sessions in manifest + 1 NEW VALID (kb2) not yet in earlier reports; session3 INVALID (50k frames unusable) |
| cand_kb2v1 offline PASS | VERIFIED (only offline; never promoted) |
| LB nearly never activates | VERIFIED (lb_presses=0 across 10 analyzed rounds) |
| FPS lower than target | VERIFIED (9.6 < 12; inference NOT the瓶颈) |
| champion untouched | VERIFIED (s3 still live; gate held) |

## 9. Running/inference processes at audit time
- overnight supervisor + play_bc_pad + auto_train watcher (poll 600s, idle) + dashboard daemon
  (no credentials exposed in any UI artifact).

## 10. VERIFIED/PARTIAL/MISSING/BLOCKED summary
- VERIFIED: repo state, checkpoints+sha, manifest splits, leakage PASS, G1/G2 v4+v5, FPS split,
  T-108/109/113 code merged, runtime processes, security hygiene (no secrets in tracked files)
- PARTIAL: mapping (code yes, gameplay-build experiment no), per-stage latency detail
- MISSING: dedicated HUMAN capture pilot for switch/interception/possession/passing/shooting
  skills (per GATE-B), per-skill tag coverage on episodes, scoreboard OCR / possession ground
  truth, goal-mouth geometry signal
- BLOCKED: T-102 (Sếp hold), T-103 (rights gate), champion promotion (needs ≥10 matches @
  pitch_pass≥0.60 + Sếp approval per directive §6)
