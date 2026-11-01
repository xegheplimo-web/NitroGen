# Agent Report — T-110: GRU-BC campaign (temporal BC vs per-frame champion)

## Status: DONE — implemented + unit-verified (383 tests: 327 baseline + 56 new, all green; 7 pre-existing env skips)

Authority: `docs/gpt_consult_full_model_20261102.md` (items 2, 4, 5, 6, 8, 9, 10,
14) + UNIFIED POLICY §5. Base: `main @ 416fdb4` (T-116 merged first, per card).
**No champion/holdout/dataset changes. No GPU run, no real-data training, no
closed-loop — this card ships the runner + tests; Hermes executes the actual
campaign post-merge as an ops step on the resumable entrypoint.**

Scope honoured — files touched (verified via `git status`):

| file | kind |
|---|---|
| `agent/gap_split.py` | new |
| `agent/gap_split_test.py` | new (14 tests) |
| `agent/train_gru.py` | new |
| `agent/train_gru_test.py` | new (29 tests) |
| `agent/compare_bench.py` | new |
| `agent/compare_bench_test.py` | new (13 tests) |
| `agent_report.md` | this file |

Reused read-only (imported, not duplicated): `agent/feature_cache.py` (T-109
cache build/validation/hash pinning), `agent/train_bc.py` `Session` (champion
frame loading), `agent/eval_checkpoint.py` `_stack_of` + metric conventions,
`nitrogen/shared.py` `BUTTON_ACTION_TOKENS` (21-button action mapping —
identical for both benchmarks).

## 1. Architecture

```
session frames ──► T-109 feature_cache (read-only; emb+radar or radar)
                         │   128-d encoder embedding + 46-d radar + labels/t
                         ▼
              contiguous_segments()  split on recorder gaps (dt > 1.0s)
                         │
              window_ends() ─► (N, 32, F) windows, temporal order preserved
                         │   rare-action windows oversampled ≤2x (same order)
                         ▼
              ┌──── GRU-BC (agent/train_gru.py) ─────────────────┐
              │ learnable normalizer: (x − mu)/sigma (buffers,    │
              │   fitted on TRAIN windows only, saved in ckpt)    │
              │ GRU(input=F, hidden=128, layers=2) per-step       │
              │   ├─ btn head: Linear(128→21) logits → BCE w/logits│
              │   └─ axis head: Linear(128→2) + tanh → SmoothL1   │
              └──────────────────────────────────────────────────┘
   loss/frame = w_noop · BCE + 0.5 · SmoothL1   (w_noop = 0.35 no-op, else 1.0)
   train: AdamW, batch 32, AMP fp16 (CUDA), grad-clip 1.0,
         early-stop patience 5 on val loss, ≤50 epochs, seeds 42/123/2026
   export: best-val TorchScript → <out>.pt  (+ <out>.json meta, <out>.state.pt resume)
```

No Transformer. No trigger-loss head (audit: existing per-frame BC head is
BCE-only for the 21 buttons; triggers are buttons, so BCE covers them).
`skill_tag` is **not** a model input — it is a post-hoc segment label not
determinable frame-by-frame at inference (GPT no-future-leakage rule); it is
used only for per-skill *evaluation* in `compare_bench`.

## 2. Data & splits (leakage-proof)

- **manifest split (default)**: train = `session1` (10,597 frames), val =
  `run_20261101_humandemo1_kb2` (17,371), holdout = `session2` (2,573) —
  frozen by `data/manifests/train_manifest_20261102.json` (leakage QA: PASS).
- **`--split gap`** (`agent/gap_split.py`): for combined-session training —
  one contiguous `val_frac` span (default middle 10%) of a chosen host
  session becomes val; every row within `--gap-s` (default **90 s**) of a
  span edge is dropped from *both* splits; all rows of other sessions train.
  On infeasible input the runner falls back to the manifest split rather
  than cutting a leaky split. Emits `proof{left_gap_s,right_gap_s,min_gap_s}`.
- **Holdout guard**: `guard_holdout()` aborts if any train/val/eval row
  references a holdout session — enforced in both `train_gru` and
  `compare_bench`. `session2` is never opened here.
- Windows never cross recorder-gap boundaries (`dt > 1.0 s` splits segments);
  no frame-random splitting anywhere.

## 3. Cache & invalidation policy

`ensure_caches()` wraps T-109 `feature_cache.ensure`: one `.npz` per session
under `data/feature_cache/` holding `radar_feat`, optional encoder `emb`,
`labels_buttons/axes`, `t`, `files`, plus a `_meta` record pinning
`feature_schema_hash`, `encoder_hash`, `normalizer_version`,
`source_sha256`, `session_id`, `label_source`. `--reuse-cache` (default ON)
reuses a cache only when **all** pinned values match the request — encoder
or schema/source/normalizer mismatch forces a rebuild, never a silent reuse.
Training meta records each session's cache path + `source_sha256` as evidence.
Caches are written once per run, before any epoch; source sessions stay
read-only. (`--no-reuse-cache`, `--encoder auto/off/<ckpt>` available.)

## 4. Resumability

Every epoch saves `<out>.state.pt`: model + optimizer + AMP scaler + history
+ early-stop {best,bad} (updated *before* save) + torch CPU/CUDA + numpy +
python RNG states + a split fingerprint (abort if the resumed split differs).
`--resume <state.pt>` continues to `--epochs` total. Verified by test:
train 1 epoch → resume to 3 → `epochs_completed == 3`, history len 3.

## 5. Comparison protocol (`agent/compare_bench.py`)

One `run_bench()` evaluates **A: champion** (`out/fc/bc/policy_s3.pt`,
TorchScript, stack-N detected via `eval_checkpoint._stack_of`, frames through
`train_bc.Session` — its deployment input) and **B: each `--gru` ckpt**
(scripted, self-normalizing, feature-matrix input) on the **identical eval
rows**: the first `--gru` sibling `.json`'s `split.eval_rows`, an explicit
`--split-spec`, or manifest val sessions (`--no-split-spec`). Truth comes
from the same cache rows for both models. All metrics from one code path:

per-element button accuracy · macro-F1 (support ≥ 20) · per-button frame
P/R/F1 · per-button **event** P/R (press = run of held frames; predicted
event correct iff its time interval overlaps a true event) ·
exact-action-match (button set + deadzone-binned stick, eps 0.15) · stick MAE
(all + controlled rows) · teacher-forced sequence metric (`window_exact_match`
— no autoregressive feedback in either model) · spam/idle parity rates ·
per-skill subsets via `--skill-tags skill_tags.jsonl` (T-116 tags, ≥20 rows).

Writes `out/fc/bc/bench_report.json`: per seed per model metrics, seeds,
`sha256` of manifest/caches/checkpoints/spec/tags, thresholds, eval-row
provenance, and a **documented-only** offline verdict.

## 6. Runbook (Hermes ops, post-merge — NOT run by this card)

```bash
# 3 seeds, window 32 (GPT defaults) — resumable, cache precomputed once
for s in 42 123 2026; do
  python -m agent.train_gru --seed $s --window 32 \
      --features emb+radar --out out/fc/bc/gru_w32_s$s.pt
done
# single ablation: window 16
python -m agent.train_gru --seed 42 --window 16 --out out/fc/bc/gru_w16_s42.pt
# identical-protocol benchmark → out/fc/bc/bench_report.json
python -m agent.compare_bench --champion out/fc/bc/policy_s3.pt \
    --gru out/fc/bc/gru_w32_s42.pt out/fc/bc/gru_w32_s123.pt out/fc/bc/gru_w32_s2026.pt \
    --manifest data/manifests/train_manifest_20261102.json \
    --skill-tags <skill_tags.jsonl> --out out/fc/bc/bench_report.json
# resume an interrupted run
python -m agent.train_gru --resume out/fc/bc/gru_w32_s42.state.pt \
    --out out/fc/bc/gru_w32_s42.pt
```

## 7. Benchmark results — PENDING REAL RUNS

Numbers intentionally blank — synthetic tests cannot stand in for the real
campaign. Fill from `bench_report.json` after Hermes executes §6.

| model | seed | window | button_acc | macro-F1 | exact_match | stick MAE ctrl | seq window | offline gate |
|---|---|---|---|---|---|---|---|---|
| champion (policy_s3) | — | — | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | — |
| GRU-BC | 42 | 32 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| GRU-BC | 123 | 32 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| GRU-BC | 2026 | 32 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| GRU-BC (ablation) | 42 | 16 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

Known champion baseline context (from `champion.json`, val set): button_acc
0.9728 but **SOUTH precision 0.037 / recall 0.326**, **RIGHT_TRIGGER
0.162 / 0.339** — the rare-button failures GRU-BC + no-op weighting + rare
oversampling target.

## 8. Gates

**Offline thresholds (GPT item 10)** — computed + reported, gate for *later*
closed-loop only: button_acc ≥ 0.94, macro-F1 ≥ 0.75 (adequately-sampled),
stick MAE ≤ 0.15 (controlled), no per-skill regression > 2 pts vs champion.
Candidate must be selected before the holdout is opened.

**Promotion gate (documented, NOT executed by this card)**: after offline
thresholds met — one final locked-`session2` evaluation of the chosen
candidate + champion, once; then ≥ 10 closed-loop matches (≥ 9/10 pass, no
sustained stuck/wrong-control, stable loop ≥ 12 FPS); switch gate ≥ 50 HUMAN
events, recall ≥ 85%, precision ≥ 90%, p95 latency ≤ 350 ms (zero events =
NOT_EVALUABLE); set-piece ≥ 90% over ≥ 20 independent situations per type via
FSM once wired. s4 promotion requires Sếp approval.

## 9. Caveats for next lane

- Unit tests are synthetic-only (fake caches/tensors, ≤2-epoch CPU runs) —
  they prove plumbing, not skill. GPU determinism across seeds is asserted by
  construction (fixed RNG states + seeds), not yet by hardware runs.
- Champion + GRU see identical *rows and labels* but each model's own
  deployment input encoding (JPEG stack vs cached features) — the honest
  apples-to-apples comparison since that is exactly how each runs live.
- `--split gap` falls back to the manifest split when infeasible — check
  `meta.split.method` in the training `.json` before trusting a gap run.
- Per-skill metrics need `--skill-tags`; without tags the gate reports
  `skill_drops: null` (NOT_EVALUABLE semantics for that sub-check).
