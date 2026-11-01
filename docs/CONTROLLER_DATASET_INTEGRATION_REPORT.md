# CONTROLLER_DATASET_INTEGRATION_REPORT — T-117 (GIAI ĐOẠN 2/3/5/6)

Date: 2026-11-02 · Base: `main @ 176092a` · Worktree: `E:/NitroGen-main-worktrees/T-117`
Authority: Sếp directive + GATE-A `docs/CONTROLLER_DATASET_AUDIT_PLAN.md`.

> **Verdict up front:** toolkit integrated and code-verified (445 tests green).
> **Real-video processing = DATA BLOCKED** — zero authorized overlay video on
> this machine. Nothing in this report claims real-video label quality.

## 1. Files actually taken from staging

Source (read-only): `E:/NitroGen-main-worktrees/_staging/fcods/tools/`

| staging file | → repo file | verdict |
|---|---|---|
| `fcdata/core.py` (305L) | `agent/overlay_extract/core.py` | ADAPT→REUSE (2 real diffs) |
| `fcdata/storage.py` (112L) | `agent/overlay_extract/storage.py` | ADAPT→REUSE (`probe`→PyAV) |
| `fcdata/quality.py` (224L) | `agent/overlay_extract/quality.py` | ADAPT→REUSE (imports only) |
| `tools/pipeline.py` (389L) | `agent/overlay_extract/pipeline.py` | ADAPT→REUSE (lock + CLI trims) |
| `fcdata/export.py` (141L) | `agent/overlay_extract/export_adapter.py` | ADAPT (rewritten to our contract) |
| `tools/tests/{conftest,test_dataset}.py` | 5 × `agent/overlay_extract/*_test.py` | ADAPT (pytest→unittest) |
| `fcdata/__init__.py` | `agent/overlay_extract/__init__.py` | adapted docstring |
| — | `agent/overlay_extract/overlay_profile.yaml` | NEW (button_map skeleton) |

## 2. What stayed in NitroGen (not duplicated)

- `nitrogen/shared.py` `BUTTON_ACTION_TOKENS` — adapter inlines a verified-equal
  copy (test asserts parity) rather than importing the serve stack.
- `agent/record_pad.py` token semantics — `overlay_profile.yaml` comments cite
  the canonical `BUTTON_MASK_TO_TOKEN` candidates (A→SOUTH, B→EAST, …).
- T-109 data layer (`dataset_qa`, `feature_cache`, manifests, holdout),
  `train_gru`, `compare_bench`, `pilot_recorder`, `play_bc_pad` — **untouched**
  (per whitelist). Champion `policy_s3.pt`, caches, holdout — untouched.
- No new UI, no new bot, no pip installs, no `.venv` copying. Deps: stdlib +
  cv2 5.0.0 + pyarrow 26.0.0 + av 19.0.1 + numpy + PyYAML — all already in the
  repo venv (VERIFIED).

## 3. Adjusted files + diff summary

| file | real diffs vs staging |
|---|---|
| `core.py` | docstring; `label_source` `observed_overlay`→`overlay_observed` (ledger vocab, DATA_SOURCE_LEDGER §C.1) |
| `storage.py` | docstring; relative-import fallback; **`probe()`: ffprobe subprocess → PyAV** (same return contract; no ffmpeg binary needed) |
| `quality.py` | docstring; relative-import fallback only |
| `pipeline.py` | `import fcntl` **removed** → `PortableFileLock` class (msvcrt `LK_NBLCK` byte-range on Windows / `fcntl.flock` POSIX, lazy-imported); `LOCK_EX\|LOCK_NB` → `acquire()`/`acquire(timeout)`; `extract()` uses it with identical "active extraction" refusal; **`discover`/`ingest` + `QuietLogger` dropped** (yt_dlp absent; YouTube rights-restricted); `source_id` kept as dormant URL-allowlist guard; `export` subcommand → `export_episode` (our contract) with `--button-map`/`--hz` |
| `export_adapter.py` | `align_gameplay` verbatim; **`resample` rewritten** for our contract — union of observed presses per bin + events + `action_trace`; `nitrogen_row`/`export_nitrogen` → `convert`/`export_episode`/`load_button_map` (episode-shaped rows, `*_unmapped.jsonl` divert, yaml `button_map`) |

Line-ending note: ported files are LF; `diff --strip-trailing-cr` confirms the
above are the only content deltas.

## 4. SKIP / REJECT list + reasons

| component | verdict | reason |
|---|---|---|
| `tools/worker.py` | SKIP (P1-later) | our supervisor/gate D-018 owns orchestration; revisit for batch queue after first real-video verification |
| `tools/ui_smoke.py` | SKIP | upstream UI smoke; no new/deployed UI allowed |
| `tools/validate_fixture.py` | SKIP | upstream dev helper; semantics covered by our unittests |
| `tools/examples/xbox360-draft.json` | SKIP→REFERENCE | draft-only profile; its "fill measured states, never fake calibrated" guidance is absorbed into `overlay_profile.yaml` comments |
| `fcdata/export.py::nitrogen_row/export_nitrogen` | REJECT | targets NVIDIA-NitroGen boolean parquet (19-col `actions_raw.parquet`), NOT our episode contract |
| `tools/pipeline.py::discover/ingest` | REJECT | needs yt_dlp (absent); YouTube sources rights-restricted (ledger C.1) |
| `.venv/`, `.pytest_cache/` | REJECT | Linux env; never copy |
| `reports/synthetic-validation/` | REJECT as evidence | synthetic results are not integration evidence (Sếp rule) |
| `src/app/**`, `src/components/`, `src/db/`, drizzle, Next.js | SKIP | dashboard exists; no new UI |
| `data/video_metadata/*.json` | REFERENCE | 4 YouTube entries — standard YT license ⇒ NOT_USABLE |

## 5. Integration locations

- New package `agent/overlay_extract/` — self-contained; imported as
  `agent.overlay_extract.*` (repo convention) or `overlay_extract.*`
  (discovery). No changes to any existing file outside `agent_report.md` /
  this report.
- CLI: `.venv/Scripts/python.exe agent/overlay_extract/pipeline.py
  {probe,extract,calibrate,annotate,detect,evaluate,export,split,dedupe,batch}`
- Export path: `extract → controller_raw/*.jsonl → align_gameplay →
  export_episode(button_map, hz) → episode.jsonl + episode_unmapped.jsonl +
  export_report.json`.

## 6. Real test results & counts

```
.venv/Scripts/python.exe -m unittest discover -s agent -p "*_test.py"
Ran 445 tests in ~7 s — OK (skipped=7 pre-existing env skips)
Baseline 383 → +62 new (target was ≥20 / ≥403)
```
New tests by file — `core_test` 15, `storage_test` 4, `quality_test` 12,
`pipeline_test` 11, `export_adapter_test` 20. Every card-required case covered:
absent controls→UNKNOWN+mask false · button recognition on pixels · occlusion
never becomes released · stick angle/magnitude (37° continuous, independent
right stick, direction-only≠magnitude) · triggers presence + known-zero · HSV
wraparound red · overlay delay measured-vs-not · anchor displacement tracking ·
short-press/simultaneous events · unknown gap can't invent release ·
non-monotonic reject · invalid profile reject · PTS not index-derived · atomic
JSON/JSONL + corrupt-tail error · PyAV probe · Parquet round-trip (nulls,
events, analog) · diagnostics fully-observed intervals exclude gaps · evaluate
score math + synthetic-never-passes + manual-label/hash gates · split manifest
session-unique + locked holdout + conflicts + unreviewed quarantine +
overlap reject · **lock: fcntl absent on win32, second-handle exclusion,
thread contention, timeout polling, release** · extract refuses while locked ·
checkpoint/resume truncates uncommitted tail (no data loss on bad shutdown) ·
changed profile can't mix checkpoint · already-complete short-circuit ·
adapter: mapped token export, episode shape with **no `gate`/`lat_ms`**,
unmapped→staging, mapped-UNKNOWN keeps partial validity, IGNORE semantics,
ly inversion, trigger scaling + null-stays-null, synthetic label never
upgraded, **40 ms press survives resample**, hz window config, non-monotonic
reject, sync measured-vs-not, export report counts, yaml validation, token
table parity with `nitrogen/shared.py`.

## 7. Extraction capability

Code-verified, ready the moment an **authorized** overlay video exists:
calibrate (anchor + ROI/HSV states + amplitude evidence) → detect → extract
(PTS timing, frame dumps, checkpoint/resume, dedupe, lock) → diagnostics +
Parquet → align (measured overlay delay) → export (explicit button_map) →
evaluate vs manual `annotate` reference (f1 ≥ .95 / MAE ≤ .10 / event ≤ 1
frame gates). **Not yet exercised on real video** — fixture-only evidence.

## 8. Training-pipeline status

**STAGED.** Exported rows carry `label_source=overlay_observed`,
`validity_mask` + `token_valid` partial-label masks. `train_gru`/
`compare_bench` do not consume masks — by design not modified in this card.
Rows land in `episode.jsonl`-shaped staging (+ `*_unmapped.jsonl`), never in
the HUMAN label channel, never in champion/manifest/cache/holdout paths.
`export_report.json` marks `consumed_by_training: false`.

## 9. Videos processed

**0 videos, 0 seconds — DATA BLOCKED.** No rights-cleared video with readable
controller overlay exists on this machine (FC Pro broadcasts: rights-restricted
AND overlayless — DATA_SOURCE_LEDGER C.1; own recordings lack overlay).
Honest per GIAI ĐOẠN 6 step 7.

## 10. Gaps + next steps

| # | gap | owner / trigger |
|---|---|---|
| 1 | `train_gru` mask-aware loss (consume `token_valid`/`validity_mask`; UNKNOWN≠released) | separate card after first authorized data |
| 2 | `compare_bench` mask-aware scoring parity | same card as #1 |
| 3 | authorized overlay video (Sếp capture w/ overlay tool, or rights-cleared 3rd-party) → run pipeline → `annotate` manual reference → `evaluate` | Sếp (DATA BLOCKED gate) |
| 4 | fill `overlay_profile.yaml` `button_map` from the calibrated capture | after #3 (candidate tokens pre-noted in yaml) |
| 5 | `worker.py` P1 reconsideration for batch queue | after #3 verified |
| 6 | `pilot_overlay` capture runbook once Sếp has an overlay-capture workflow | Sếp + new card |
| 7 | overlay-delay measurement method on real source (broadcast-vs-capture lag) | part of #3 calibration |
