# Agent Report — T-117: controller-overlay dataset toolkit integration

## Status: DONE — code-verified (445 tests: 383 baseline + 62 new, all green; 7 pre-existing env skips)

Authority: Sếp directive 2026-11-02 + GATE-A audit `docs/CONTROLLER_DATASET_AUDIT_PLAN.md`
(GIAI ĐOẠN 2/3/5/6). Base: `main @ 176092a` (worktree T-117).
Full integration report: `docs/CONTROLLER_DATASET_INTEGRATION_REPORT.md`.

**Real-video extraction = DATA BLOCKED** (no rights-cleared overlay video on this
machine — DATA_SOURCE_LEDGER C.1). Everything below is verified by synthetic
fixtures only; nothing here claims real-video quality.

## Files taken vs created

| file | source | notes |
|---|---|---|
| `agent/overlay_extract/__init__.py` | adapted `fcdata/__init__.py` | package docstring; honest scope |
| `agent/overlay_extract/core.py` | `tools/fcdata/core.py` (305L) | near-verbatim; `observed_overlay` → `overlay_observed` (ledger vocab) |
| `agent/overlay_extract/storage.py` | `tools/fcdata/storage.py` (112L) | `probe()` rewritten on PyAV — no ffprobe binary needed |
| `agent/overlay_extract/quality.py` | `tools/fcdata/quality.py` (224L) | verbatim logic; package imports |
| `agent/overlay_extract/pipeline.py` | `tools/pipeline.py` (389L) | `fcntl`→`PortableFileLock` (msvcrt/fcntl, LOCK_NB semantics); `discover`/`ingest` dropped (yt_dlp absent + rights); `export` → our adapter |
| `agent/overlay_extract/export_adapter.py` | `tools/fcdata/export.py` (141L) | rewritten to OUR episode contract; `align_gameplay` kept; `resample` = union-of-pressing-intervals; `nitrogen_row`/`export_nitrogen` replaced |
| `agent/overlay_extract/overlay_profile.yaml` | new | `button_map` skeleton, all `UNKNOWN` → everything diverts to staging until Sếp maps it |
| 5 × `*_test.py` | `tools/tests/` | pytest → unittest; conftest fixture → `core_test.build_fixture` (with_video flag) |

SKIP/REJECT (per audit table): `worker.py` (P1, our supervisor owns orchestration),
`ui_smoke.py`, `validate_fixture.py`, `examples/xbox360-draft.json` (reference only),
`.venv/`, `reports/synthetic-validation/` (not evidence), Next.js `src/**`, drizzle.
`nitrogen_row`/`export_nitrogen` upstream functions target the *NVIDIA* NitroGen
boolean-parquet schema — rejected as contract, superseded by our adapter.

## Key adaptations vs staging

1. **Windows lock (GIAI ĐOẠN 5):** `fcntl.flock(LOCK_EX|LOCK_NB)` →
   `PortableFileLock` — `msvcrt.locking(LK_NBLCK)` 1-byte range on Windows,
   `fcntl` only in the POSIX branch (lazy import; `fcntl` never in sys.modules
   on win32). `acquire()` = single non-blocking attempt; `acquire(timeout=s)`
   polls. Verified: second handle/thread excluded, timeout honored, lock freed
   after extract, `extract()` refuses while held.
2. **Episode contract (GIAI ĐOẠN 3):** rows emit `i,t,file,buttons,held,lx,ly,
   lt,rt` + `button_states/sticks/triggers/validity_mask/token_valid` +
   `label_source=overlay_observed` + resume/checkpoint provenance
   (`video_id/session_id/sha256s/window_*`). **No `gate`/`lat_ms`** (bot-loop
   fields — placeholder forbidden). `ly` negated (extractor +y=down → our
   +ly=up). Triggers → 0–255; unobserved stays `None` (no silent analog-zero).
   `synthetic_test` rows are never relabeled.
3. **Unmapped divert:** pressed button with `UNKNOWN`/absent map → whole row →
   `episode_unmapped.jsonl` + `unmapped_buttons[]`. `IGNORE` = declared
   exclusion (recorded in `ignored_pressed`, exported). Mapped-but-UNKNOWN
   state → row kept, token absent, `token_valid=false` (partial labels).
4. **resample union-of-presses:** `buttons`/`held` = union of observed PRESSED
   in bin; endpoint carries raw state; events + `action_trace` preserved.
   A 40 ms tap survives 6 Hz export (explicit test).

## Verification

```
.venv/Scripts/python.exe -m unittest discover -s agent -p "*_test.py"
Ran 445 tests in ~7 s — OK (skipped=7, pre-existing env skips)
```
New: 62 tests across 5 files (core 15, storage 4, quality 12, pipeline 11,
export_adapter 20 — covers every card-required case incl. HSV wraparound,
delay measured-vs-not, 40 ms press, lock threads/timeout, checkpoint resume).
CLI smoke: `pipeline.py --help` clean; extract→align→export end-to-end runs;
default map honestly diverts all observed presses to staging.

## Gaps (explicit)

- `train_gru`/`compare_bench` do NOT consume `validity_mask`/`token_valid` —
  exported rows stage until mask support lands (separate card, not touched here).
- `worker.py` P1: reconsider for batch queue after first real-video verification.
- Next: Sếp obtains authorized overlay capture → run pipeline → manual
  `annotate` reference → `evaluate` gate → fill `button_map` → dataset unblocks.
