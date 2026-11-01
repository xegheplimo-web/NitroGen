# Agent Report — T-109: Demonstration dataset QA + frozen manifest + feature cache (data layer; NO training)

## Status: DONE — implemented + unit-verified (255 tests green: 220 baseline + 35 new) + run on real evidence

This card builds the frozen data layer T-110 (Temporal GRU-BC) will consume —
the GPT training consult (`docs/gpt_consult_training_20261101.md`, P0 top-1):
trustworthy HUMAN demonstration data, session-level split, deterministic
manifest, and a reusable radar+encoder feature cache. **No training happened.**
No existing file was touched: both modules are additive, read-only on every
source dir, and write only their own outputs (`data/manifests/`,
`data/feature_cache/` when `--out` is given).

## Files

- `agent/dataset_qa.py` (new) — discovery + G1-style QA + session split +
  leakage report + frozen manifest writer + CLI.
- `agent/feature_cache.py` (new) — per-session `.npz` cache builder
  (radar features + optional TorchScript encoder embeddings + labels) + CLI.
- `agent/dataset_qa_test.py` (new, 19 tests), `agent/feature_cache_test.py`
  (new, 16 tests) — all synthetic, no game/cv2/torch.
- `agent_report.md` (this file).

`git status` shows only the four `??` agent files plus this report. Generated
artifacts live in the data checkout: `E:\NitroGen-main\data\manifests\` and
`E:\NitroGen-main\data\feature_cache\` (untracked `data/`; nothing committed —
Hermes owns git).

## Commands

    python -m agent.dataset_qa [--root R] [--json out.json] [--no-manifest]
    python -m agent.feature_cache [--root R] [--manifest M] [--out DIR]
                                  [--bot-rounds dir...] [--sessions dir...]
                                  [--encoder auto|none|path.pt] [--force]

    .venv/Scripts/python.exe -m unittest agent.dataset_qa_test agent.feature_cache_test -v
    .venv/Scripts/python.exe -m unittest discover -s agent -p "*_test.py"   # 255 total

## Sessions found (ledger → `E:\NitroGen-main\out\fc\ledger.jsonl`)

Discovery is **reuse-by-IMPORT of `auto_train.read_ledger` +
`auto_train.human_train_sessions`** (decision taken in-card: importing the same
resolution can never drift from the trainer's own definition). The D-018 VALID
human set resolved to **3 sessions**:

| session_id | episode_type | label_source | frames | duration | QA verdict |
|---|---|---|---|---|---|
| `session1` | human_demo | HUMAN | 10,597 | 897.69 s | **PASS** |
| `session2` | human_demo | HUMAN | 2,573 | 221.92 s | **PASS** (holdout) |
| `run_20261101_humandemo1_kb2` | human_demo | HUMAN | 17,371 | 1199.92 s | **PASS** (val) |

`session3` (`human_correction`, 50,622f) is correctly **excluded**: its ledger
state is INVALID, so `human_train_sessions` never returns it. Bot rounds are
not human sessions — they are discovered separately for caching only.

QA details per session: schema OK (dataset contract `{t,file}` + `keys`/`buttons`
list), timestamps monotonic, no aux-clock mismatch, frame indices complete (no
missing/duplicate `i`), pad owners ≤1, T-106 tracker contract satisfied (no
tracker-bearing rows), all label rows have JPEGs. `radar_coverage` =
NOT_MEASURED for all three — no `radar.jsonl` was logged (features extract from
`frames/` instead), reported not failed.

## Split (session-level only; frame-random is rejected by `check_split_spec`)

    train   = ['session1']                      1 ep, 10,597 f,  897.69 s
    val     = ['run_20261101_humandemo1_kb2']   1 ep, 17,371 f, 1199.92 s
    holdout = ['session2']                      1 ep,  2,573 f,  221.92 s

Convention (documented here and in the manifest `split.rule`): **holdout** =
`out/fc/bc/holdout.json` (the replay_buffer/auto_train lock — resolved, *not*
null: `["session2"]`, locked 2026-10-22 as "newest VALID human session" at the
time). **val** = the newest VALID non-holdout session by ledger `checked`
(`kb2`, 2026-11-01). **train** = the rest. Holdout is never touched for train
**or** early stopping — `feature_cache` doesn't even build a cache for it
(manifest-driven runs select train+val only).

**Leakage: PASS, 0 findings** — no session in two splits, no two ledger ids
sharing one dir, no identical frame bytes (per-frame sha256) across split
boundaries. Frame-random split specs are rejected outright.

## Frozen manifest

`E:\NitroGen-main\data\manifests\train_manifest_20261102.json` (4,733 B)

- **file sha256:** `c434da7b3ca95237598b24574dda0a913f4c59dc8b923f03d649150768d8ba0d`
- `feature_schema_hash` `aa4893b9d53d64bc`, `encoder_hash`
  `9557da8697ff15db91aa2ab68dfb24547465d6c037c8b1914c3aa6a174a72410`
  (= sha256 of `out/fc/bc/policy_s3.pt`, resolved via `champion.json`),
  `normalizer_version` `raw_v1`, `schema_version` 1.
- Per session: `id`, `dir`, `split`, `label_source`, `frames`/`episodes`/
  `duration_s`, `usable_for`, `checked`, `qa.verdict`+reasons, sha256 of every
  record source file, and `frames_files.merkle_sha256` (root over every frame's
  sha256 — the per-frame hashes feed leakage detection; the merkle root keeps
  the manifest a readable fingerprint).
- Deterministic: same inputs → identical bytes; `created_at` is the only
  clock-derived field and is injectable (test-verified).

## Feature cache (built on real evidence)

`feature_schema_hash=aa4893b9d53d64bc` = schema_v1 {26 radar features, picker
`ballpicker`, stack 3, `squash-256x256-rgb/255`, torchscript-backbone dim 512}.
Encoder = TorchScript `policy_s3.pt` (ResNet-18, stack-3) → `emb` (N,512),
frozen — same stacked input the policy consumed. Radar features re-derive
`agent/radar.py extract()` on the saved frames (the exact pixels the policy
saw), velocities from consecutive processed rows.

Each `.npz` carries `_meta` (JSON: `session_id`, `created_at`,
`feature_schema_hash`, `encoder_hash`, `normalizer_version`, `source_sha256`,
`label_source`, `frames`, `emb_dim`, `stack`) + arrays `radar_feat` (N,26),
`emb` (N,512), `labels_buttons` (N,21), `labels_axes` (N,4 = lx,ly,lt,rt),
`t`, `i`, `files`. Reuse requires **all** hashes to match — verified on real
data both ways: rerun REUSED every cache; `--encoder none` changed the schema
hash and the caches rebuilt instead of trusting stale bytes.

| cache | frames | emb | size | sha256 (prefix) |
|---|---|---|---|---|
| `data/feature_cache/human/session1.npz` | 10,597 | 512 | 19.5 MB | `7ce366f05d1ef6e2…` |
| `data/feature_cache/human/run_20261101_humandemo1_kb2.npz` | 17,371 | 512 | 30.9 MB | `3cc68472f3330299…` |

Bot rounds — **16 caches under `data/feature_cache/bot/`** (`label_source =
bot_observation`, separate path by construction; never BC labels, D-44):
`bot_round_auto_run_{1..5}` (4,754/4,375/5,031/5,686/6,106 f),
`bot_round_T106_{standby,wait1}` (13,464/2,889 f), `bot_round_v4_r{1..4}`
(8,566/5,829/8,839/5,352 f), `bot_round_v5_r{1..5}` (8,059/8,656/8,746/3,871/
6,121 f) — all with `emb` 512. sha256 prefixes in `agent_logs/feature_cache_report.json`.

## T-110 consumption (exact flags)

    # 1) freeze/verify the data layer (idempotent; REUSED on matching hashes)
    python -m agent.dataset_qa --root E:/NitroGen-main
    python -m agent.feature_cache --root E:/NitroGen-main \
        --manifest E:/NitroGen-main/data/manifests/train_manifest_20261102.json \
        --out E:/NitroGen-main/data/feature_cache

    # 2) GRU-BC train loop — train/val ONLY; never read holdout, never read bot/
    import json, numpy as np
    m = json.load(open("data/manifests/train_manifest_20261102.json"))
    for e in m["sessions"]:
        if e["split"] not in ("train", "val"):
            continue                                    # holdout sealed
        z = np.load(f"data/feature_cache/human/{e['id']}.npz")
        X    = np.concatenate([z["emb"], z["radar_feat"]], axis=1)  # (N, 538)
        Y_bt = z["labels_buttons"]   # (N, 21)   Y_ax = z["labels_axes"]  # (N, 4)
    # normalizer stats: compute on the TRAIN concat only (cache is raw_v1);
    # encoder frozen -> GRU head only (hidden 128, 2 layers, windows 16-32,
    # masked loss, truncated BPTT per GPT spec).

Guardrails: `split.holdout_sessions` is never an input; `data/feature_cache/bot/`
is never an input; a session id is a window boundary (windows never cross
sessions — same clamp as `train_bc`); any encoder/preprocessing change mints a
new `feature_schema_hash`/`encoder_hash` → rebuild caches before training.

## Test counts (exact commands run)

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.dataset_qa_test agent.feature_cache_test
      → Ran 35 tests — OK
    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest discover -s agent -p "*_test.py"
      → Ran 255 tests — OK (skipped=7). 220 baseline + 35 new, 0 regressions.

Spec → test mapping: discovery happy path + correction-without-train exclusion
(`TestDiscovery`), val/holdout exclusion from train + newest-is-holdout fallback
(`TestSplitsAndLeakage`), frame-random prohibition + dup-frame/shared-dir
leakage (`TestSplitsAndLeakage`) + T-107 G1 reuse on episode dirs
(`test_episode_jsonl_runs_t107_g1`),
label tagging (`test_label_source_tagging`, `test_label_source_and_labels_alignment`),
cache metadata completeness (`test_metadata_completeness`), encoder/schema/source
invalidation (`TestInvalidation` ×4), bot-cache path isolation
(`test_bot_round_cache_separate_path`), monotonic violation → FAIL
(`test_monotonic_violation_fails`), pad owner >1 → FAIL
(`test_pad_owner_multi_fails`), deterministic manifest sha
(`test_manifest_deterministic` + `test_manifest_source_sha256_changes_with_content`),
plus schema/tracker/frame-gap/missing-frame failures, embedding alignment with
train_bc session-start clamp, and end-to-end audit (`test_audit_full_pipeline`).

## Assumptions / design choices (documented, open to review)

- **Reuse-by-import, both directions.** Discovery imports `auto_train`'s own
  resolution; QA calls `round_evaluator`'s `evaluate_round()` verbatim for
  `episode.jsonl` dirs and its helpers/thresholds (`_load_jsonl`,
  `_monotonic_regressions`, `_clock_offset`, `_find_stdout_logs`,
  `TRACKER_RECORD_KEYS`, `MONO_EPS_S`/`SAME_CLOCK_WARN_S`/`GAP_WARN_S`) for
  `dataset.jsonl` dirs — the T-107 checks are called, never re-implemented.
- **Human schema ≠ episode schema.** Recorder rows carry `keys[]`/`file`, not
  `gate`/`lat_ms`; the dataset contract (`{t:num, file:str}` + a label list)
  uses T-107's `missing:`/`type:` reporting convention.
- **`episode.jsonl` present ⇒ T-107 G1 verbatim** — bot rounds QA'd by the
  evaluator itself; human `dataset.jsonl` dirs get the same checks through the
  same helpers. Missing/duplicate frame `i` = FAIL (holes in evidence);
  dt gaps > `GAP_WARN_S` reported, not failed (runner pauses on focus loss).
- **Holdout resolved, not null** — `bc/holdout.json` is replay_buffer's lock;
  the manifest carries the resolution rule in `split.rule`.
- **`label_source` never merged** — travels ledger row → QA → manifest entry →
  cache `_meta`; `bot_observation` is forced onto every `--bot-rounds` target.
- **One recording = one episode** — no in-session episode boundaries are
  recorded, so `episodes=1` per session.
- **Cache validity = conjunctive hashes** (`session_id` ∧ `feature_schema_hash`
  ∧ `encoder_hash` ∧ `source_sha256` ∧ `normalizer_version`); the picker choice
  (`ballpicker`) is pinned inside the schema hash so a radar-policy change
  invalidates everything.
- **Embedding input = train_bc parity** — stack=3 RGB/255, session-start clamp
  repeats the row's own frame (`j = i`), never crosses session boundaries;
  streaming ring buffer bounds memory to `batch + stack` frames.
- **`--encoder none` / unresolvable champion** → caches build radar-only and
  carry `encoder_hash=null`; embeddings absent, `emb_dim=null`.
- **Read-only sources** — QA and caching never write into session/round dirs;
  outputs land only in `data/manifests/`, `--out` dirs, or the named defaults.
