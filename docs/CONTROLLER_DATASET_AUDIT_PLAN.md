# CONTROLLER-DATASET AUDIT + INTEGRATION PLAN (GIAI ĐOẠN 1, Sếp directive 2026-11-02)
Staging: `E:/NitroGen-main-worktrees/_staging/fcods/` (NOT in repo, no overwrite). Repo audited first:
`AUDIT_BASELINE.md`, `docs/SKILL_CATALOG.yaml`, `docs/DATA_SOURCE_LEDGER.md`, GATE'd model contract:
episode.jsonl `{i,t,buttons,held,lt,rt,lx,ly,gate,lat_ms}` (12–15Hz observed),
radar.jsonl `{t,ok,n,blobs[cls own/opp/marker]}`, labels HUMAN = physical input only
(record_pad/play_bc_pad --human), overlay UNIX: video-with-overlay => `overlay_observed`
neiver action-ground-truth nor merged into HUMAN labels; UNKNOWN never becomes RELEASED/0.

## Component classification (Sếp table verbatim applied)
| ZIP component | verdict | rationale |
|---|---|---|
| `tools/fcdata/core.py` (305L) | **ADAPT→REUSE** | calibrated overlay extractor (HSV/button/stick/trigger, UNKNOWN defaults, validity_mask, sha256 digests, config_digest). Maps to GATE-B need; integrate as `agent/overlay_extract/core.py`; keep its honest semantic: confidence ≠ probability |
| `tools/pipeline.py` (389L) | **ADAPT→REUSE** | PyAV decode (20.4→ our av 19.0.1 OK), PTS timestamps, checkpoint/resume, dedupe, calibration. **fcntl @ line 5,130 = Linux-only → replace with msvcrt/portable lock (GIAI ĐOẠN 5)** |
| `tools/fcdata/storage.py` (112L) | **ADAPT→REUSE** | atomic_json, jsonl, Parquet round-trip; complements our existing jsonl-only storage |
| `tools/fcdata/quality.py` (224L) | **ADAPT→REUSE** | diagnostics/evaluate/split_manifest/validate_segments; hook reconciliation with our T-109 dataset_qa contract (both use session-level split + holdout protection) |
| `tools/fcdata/export.py` (141L) | **ADAPT** | `resample(hz)` + `nitrogen_row()` target "NVIDIA NitroGen" schema — **schema NOT proven equal to our FC Online bot contract** → adapter layer rewrites to OUR episode.jsonl/radar token mapping (EAST/SOUTH/etc.); per Sếp: verify mapping first (GIAI ĐOẠN 3), BUTTONS list of ZIP (A,B,X,Y,LB,RB,LT,RT,DPAD…) vs ours (EAST,SOUTH,WEST,NORTH,LS/RS랫 triggered semantics) |
| `tools/tests/` | **ADAPT** | port to `unittest` (`agent/*_test.py`, kit convention), fixtures regenerated synthetically like original conftest; no pytest dependency |
| `tools/worker.py` (96L) | **SKUĐIP for now (P1-later)** | our supervisor/gate D-018 owns orchestration; revisit for batch queue after first real-video verification |
| `src/app/**`, `src/components/`, `src/db/`, drizzle, Next.js UI | **SKIP** | dashboard already exists; no new/deployed UI allowed (Sếp rule) |
| `.venv/`, `.pytest_cache/` | **REJECT** | Linux env; never copy |
| `reports/**` incl. synthetic-validation | **REJECT as evidence** | Sếp: synthetic test results không là bằng chứng tích hợp thực; keep only for local reference |
| `data/video_metadata/*.json` | REFERENCE | 4 YouTube video metadata (rights_status per files: standard YT license → treat as NOT_USABLE-for-processing unless explicit authorization proven; aligns with C.1 verdict) |

## Integration plan (GIAI ĐOẠN 2–3 → delegated Devin, card T-117)
- target module set in repo: `agent/overlay_extract/{core,pipeline,storage,quality,export}.py`
  (+ `*_test.py`), **single Windows-lock implementation replacing fcntl** (msvcrt-based with
  timeout + atomic replace), imports only stdlib+cv2+pyarrow+av — **pyarrow/av already in
  `.venv` / PyAV 19.0.1 VERIFIED present (no new runtime install; matches GIAI ĐOẠN 5 rule)**
- export adapter: `agent/overlay_extract/export_adapter.py`:
  mapping table `BUTTONS -> our pad tokens` (A→SOUTH?, X→WEST?... **must be SOLVED by explicit
  `overlay_profile.yaml` map, NOT silently guessed**; default reject unmapped rows to staging),
  `resample` keep sub-frame press events (no press shorter than delta dropped: resample must
  union press/release events into 12hz frames — verify test), outputs `episode.jsonl`-shaped
  rows + `validity_mask` retained + `label_source=overlay_observed`.
- train-gru/loss supports validity mask? AUDIT needed (T-110 code does not yet support mask) →
  adapter keeps staging until mask support added (do NOT auto-extend training code in this card).
## GIAI ĐOẠN 4 — data collection automation
- Stage 1 (code): candidate video catalog + QC + overlay detection + calibrate + extract
  + save metadata + dedupe + resume (from pipeline.py) — but actual video processing requires
  an AUTHORIZED overlay video. We currently have NO authorized overlay video (FC Pro broadcasts
  = NOT_USABLE, our own gameplay recordings lack overlay). Thus real-video extraction = **DATA
  BLOCKED**; code-verified via synthetic fixtures ONLY, clearly labelled as staged fixture tests
  not as real-video verification (per Sếp GIAI ĐOẠN 6 rule).
- Phase 6 checks that DO NOT require real video: unit tests, fixture extraction, checkpoint/
  resume round-trip, schema-adapted JSONL, Parquet round-trip, partial-label/validity semantics,
  training dataloader readability (in do-not-fire zone until mask support), regression suite
  (full unittest).
- Future authorization gate: when a rights-cleared overlay video appears, run the pipeline on
  it, compare extracted labels vs. reference (GIAI ĐOẠN 6 step 8), only then unblock dataset.

## Handoff to Sếp (target)
`CONTROLLER_DATASET_INTEGRATION_REPORT.md` (files taken, skipped, matched, adjustments,
test counts, extraction capability state, pipeline-to-training status, real-video DATA BLOCKED
verdict + next-actions).
