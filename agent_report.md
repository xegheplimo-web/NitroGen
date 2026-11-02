# Agent Report — T-118: masked-loss training (per-dim observed_mask) + schema contract

## Status: DONE — code-verified (486 tests: 445 baseline + 41 new, all green; 7 pre-existing env skips)

Authority: `docs/gpt_consult_padlab_fifa_20261102.md` items 4/6/7/8/12. Base:
`main @ 55dbba2` (worktree T-118). Continues Unified-Policy §5.

**No real GPU/game/video run** — everything verified on synthetic CPU fixtures.
The first GRU baseline is a Hermes-ops job; the exact command is below. The
champion (`out/fc/bc/policy_s3.pt`) and the locked holdout (`session2`) were
never touched: `guard_holdout` still rejects holdout ids in train/eval rows.

## Contract schema (`agent/dataset_contract.py`)

Every label row resolves to 25 output dims = 21 `BUTTON_ACTION_TOKENS` buttons
+ 4 axis slots `[lx, ly, lt, rt]`:

| field | shape | semantics |
|---|---|---|
| `observed_mask[t,j]` | (N,25) | was dim j actually observed? `False` ⇒ contributes **nothing** (never a zero label) |
| `confidence[t,j]` | (N,25) | optional; defaults `1.0` where observed, `0.0` where not |
| `source_id` | (N,) | canonical source id → `w_src` |
| `label_source` | row/session | `HUMAN`/`overlay_observed`/…; **missing ⇒ row excluded** |
| `w_src` | (N,) | resolved source weight from `source_weights.yaml` |

Precedence per cache row (`session_label_arrays`): (1) `observed_mask`/
`confidence`/`source_id` arrays already inside the `.npz` cache; (2) the
session's label rows aligned through the cache `i` key; (3) human-source
default = fully observed, conf 1.0 (a recorder observes every dim). Strict
rules: `UNKNOWN` button with mask true → `ContractError`; `source_weight=0`
rows carry an all-false mask **and** are dropped before window sampling.

`source_weights.yaml` — `w_src` table + per-dim `w_j` + head coefficients:

| source_id | w_src | | head | coef | | dim group | w_j |
|---|---|---|---|---|---|---|---|
| `human_demo` | 1.0 | | button | 1.0 | | each of 21 buttons | 1.0 |
| `human_pilot` | 1.0 | | stick | 0.5 | | lx, ly | 1.0 |
| `human_correction` | 1.0 | | trigger | 0.25 | | lt, rt | 1.0 |
| `overlay_observed` | 0.8 | | | | | | |
| `handcam_licensed` | 0.3 | | | | | | |
| anything else | **0.0** = hard-excluded | | | | | | |

`aliases` maps legacy ids (`HUMAN`→`human_demo`, `observed_overlay`→
`overlay_observed`); lookup order: row.source_id → session source_id →
row.label_source → session label_source → alias → sources → default 0.

## Loss (final, `train_gru.masked_weighted_loss`)

```
L = c_b · Σ_tj(m·c·w_j·w_row·BCEWithLogits) / (Σ_tj m·c·w_j·w_row + ε)
  + c_s · Σ_tk(m·c·w_k·w_row·SmoothL1)    / (Σ_tk m·c·w_k·w_row + ε)
  + c_t · (same, trigger dims)            -- unwired: no trigger head exists
```

`w_row = w_src · w_noop`; `w_noop = 0.35` only for frames where **every**
button dim is observed and no button is active (partial masks can never be
idle evidence — GPT item 8). Rare-action oversampling uses the masked
positive rate over **train rows only**, hard cap 3×. Val evaluation uses the
same masked loss + masked button accuracy. Hyper-params unchanged:
GRU-128×2, window 32, batch 32, AMP, clip 1.0, patience 5, max 50 epochs,
seeds 42/123/2026. Meta json records `contract.version`, weights sha256,
head coefs, per-session contract stats, `excluded_rows`.

## Eval (`compare_bench.py`)

`evaluate_blocks` consumes `mask_b`/`mask_a`/`src` per block: tp/fp/fn/acc/
MAE sum observed elements only; exact-match ignores masked dims; windows need
every row evaluable; per-source breakdown (`per_source` on champion + every
GRU) aggregates by `source_id` — a weight-0 source still appears with inert
metrics, never hidden. `noop` block reports `fully_observed_rows`,
`true_noop`, `pred_idle_fully_observed`, `partial_observed_rows`,
`true_noop_rate`. Champion and GRU are still scored on identical rows/labels/
metrics; `metric_conventions.masked=true` + contract version in `inputs`.

## DATA_GATE (`python -m agent.dataset_contract --gate <dataset_dir>`)

Pure offline checks — no game/video: contract parse, timestamp monotonicity,
stick range [-1,1] + sign conventions, button-mapping coverage vs
`overlay_profile.yaml` (overlay sessions only), provenance (source_id + sha),
session-split leakage (manifest splits pairwise disjoint + distinct dirs).
`--manifest` scopes the gate: only sessions it names are gated, stray dirs
are SKIP-flagged, and any missing train/val session is a `manifest_coverage`
FAIL.

Real run on the frozen manifest dataset (verified during this card):

```
[SKIP] scope                  -- 7 dir(s) outside manifest: _elev, _smoke, _synth, kb3_lb_switch, run_20261101_humandemo1_kb, session3
[PASS] contract               run_20261101_humandemo1_kb2      -- 17371 rows
[PASS] timestamp_monotonic    run_20261101_humandemo1_kb2      -- 17371 rows strictly increasing
[PASS] stick_range            run_20261101_humandemo1_kb2      -- in range (ly 1297+/1880-)
[SKIP] button_mapping         run_20261101_humandemo1_kb2      -- not overlay-typed
[PASS] provenance             run_20261101_humandemo1_kb2      -- source=HUMAN sha=40ea3f140aff
[PASS] contract               session1                         -- 10597 rows
[PASS] timestamp_monotonic    session1                         -- 10597 rows strictly increasing
[PASS] stick_range            session1                         -- in range (ly 0+/0-)
[SKIP] button_mapping         session1                         -- not overlay-typed
[PASS] provenance             session1                         -- source=HUMAN sha=c3f4f3c00000
[PASS] contract               session2                         -- 2573 rows
[PASS] timestamp_monotonic    session2                         -- 2573 rows strictly increasing
[PASS] stick_range            session2                         -- in range (ly 0+/0-)
[SKIP] button_mapping         session2                         -- not overlay-typed
[PASS] provenance             session2                         -- source=HUMAN sha=7a8afac7fffd
[PASS] leakage                -- train=1 val=1 holdout=1 disjoint
[gate] PASS sessions=3 checks=17
```

## Hermes-ops: first GRU baseline (exact, resumable)

Precondition — gate PASS on the frozen manifest dataset, then 3 seeds:

```powershell
cd E:\NitroGen-main
.venv\Scripts\python.exe -m agent.dataset_contract `
  --gate out\fc\dataset `
  --manifest data\manifests\train_manifest_20261102.json `
  --profile agent\overlay_extract\overlay_profile.yaml `
  --json out\fc\bc\data_gate.json          # must print [gate] PASS

foreach ($s in 42,123,2026) {
  .venv\Scripts\python.exe -m agent.train_gru `
    --root E:\NitroGen-main `
    --manifest data\manifests\train_manifest_20261102.json `
    --split manifest --seed $s --device cuda `
    --source-weights agent\source_weights.yaml `
    --out out\fc\bc\gru_w32_s$s.pt          # resumable: add --resume out\fc\bc\gru_w32_s$s.state.pt
}
```

Train = `session1`, val = `run_20261101_humandemo1_kb2` (manifest split;
`session2` holdout is never an input — `guard_holdout` enforces). Outputs per
seed: `gru_w32_s<seed>.pt` (TorchScript), `.state.pt` (resume), `.json`
(meta incl. `split.eval_rows`, contract stats, weights sha).

Benchmark A/B — champion vs all seeds on the identical eval rows/metrics:

```powershell
.venv\Scripts\python.exe -m agent.compare_bench `
  --root E:\NitroGen-main `
  --manifest data\manifests\train_manifest_20261102.json `
  --champion out\fc\bc\policy_s3.pt `
  --gru out\fc\bc\gru_w32_s42.pt out\fc\bc\gru_w32_s123.pt out\fc\bc\gru_w32_s2026.pt `
  --split-spec out\fc\bc\gru_w32_s42.json `
  --device cuda --out out\fc\bc\bench_report_t118.json
```

Report contains `results.champion`, `results.gru_seed*` each with masked
metrics + `per_source` + `noop` compliance + `verdict.offline_gate`
(PASS/FAIL thresholds documented, promotion still needs the locked-holdout
run + closed-loop/switch/set-piece gates — unchanged policy).

## Files

- new: `agent/dataset_contract.py` (+test), `agent/source_weights.yaml`
- edited: `agent/train_gru.py` (+test), `agent/compare_bench.py` (+test)
- untouched: `play_bc_pad`, `pilot_recorder`, `feature_cache`, `dataset_qa`,
  `overlay_extract` (mapping stays `UNKNOWN` until calibrated), champion,
  holdout

## New tests (41)

`dataset_contract_test` 27: row contract (mask/conf/source resolution,
defaults, exclusion, UNKNOWN-mask error, missing label_source), session
arrays (npz/label-file/human-default precedence, exclusion stats), weights
loader (aliases, per-dim overrides, malformed file), gate PASS + every FAIL
path (contract, monotonic, stick range, mapping missing, leakage,
provenance, manifest scoping + coverage). `train_gru_test` +9: masked helpers (all-false dim ⇒ 0 loss,
confidence scaling, weighted normalize, masked SmoothL1), no-op under
partial mask, masked train-rate rare set, 3× oversample cap, end-to-end
masked cache (overlay 0.8 + unlicensed excluded, no windows), deterministic
same-seed masked runs, meta contract fields. `compare_bench_test` +5:
masked dims/rows/axes contribute nothing, no-op compliance, per-source
breakdown (function + run level).

## Gaps (explicit)

- Trigger head still does not exist; `lt`/`rt` masks/conf are carried by the
  contract and the coefficient is reserved (`heads.trigger`) — no scoring.
- The gate's leakage check only runs when a manifest is present (else SKIP);
  button_mapping FAILs on any observed press of an unmapped button — honest
  staging while `overlay_profile.yaml` is all-`UNKNOWN`.
- Handcam (Group B) vocab is wired (`handcam_licensed` 0.3) but no licensed
  session exists yet — unverified until data lands.
