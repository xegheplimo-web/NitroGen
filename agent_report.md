# T-124 — Stick head: temporal delta features + stick-specific training

Base: main `17a5485`, worktree `E:/NitroGen-main-worktrees/T-124`, branch `task/T-124`.
One cohesive change: optional per-lag delta blocks in the feature cache, plus
stick-head feature routing, controlled stick loss, and stick diagnostics in
`train_gru`. Button path, champion, keyboard->pad mapping (D-55), 25-dim
contract, gates, and holdout untouched.

## Verdict (measured, not assumed)

**Acceptance stick criteria FAILED on kb2.** The mechanism was implemented per
spec, trained per the acceptance command, and measured. Delta features learn
stick signal in-sample but the learned delta→stick mapping does not transfer to
kb2 — its isolated direction scores corr −0.009 on the val session. Button
accuracy holds (no regression). Details and the decomposition are below; the
report does not round any failure into a pass.

## 1. Before/after on kb2 val (`run_20261101_humandemo1_kb2`, 17 371 rows, n_ctrl = 4 753)

| model | corr(lx) | corr(ly) | sign_acc(lx) | sign_acc(ly) | MAE ctrl | button_acc |
|---|---|---|---|---|---|---|
| champion `policy_s3` (before) | — | — | — | — | 0.7312 (L1, bench) | 0.9507 |
| `gru_kbd4_s42` (before, static) | +0.10* | +0.05* | 0.46* | 0.31* | 0.7626 (L1, bench) | 0.9628 |
| `gru_delta_s42` (after, `--stick-features delta`) | **+0.059** | **−0.015** | 0.597 | 0.515 | 0.5135 SmoothL1 / **0.8546 L1** | 0.9603 |
| `gru_delta_s42_both` (extra, `--stick-features both`) | +0.035 | +0.006 | 0.537 | 0.537 | 0.5401 SmoothL1 / 0.8871 L1 | 0.9583 |

\* prior-run evidence (T-124 ticket). Champion corr/sign not computed by
`compare_bench` → left blank, not assumed.

Metric conventions differ and are stated explicitly:
- `corr`, `sign_acc`, `stick_mae_ctl` (SmoothL1) come from `train_gru`'s
  `_val_eval` (teacher-forced per-segment pass, masked rows excluded).
- `MAE ctrl` L1 column comes from `compare_bench` (`stick_mae_controlled`,
  eps = 0.15, plain L1). The same model scores 0.5135 under SmoothL1 and
  0.8546 under L1 — both are reported so no convention hides the gap.
- sign_acc ≈ 0.60 on lx is a majority-direction artifact (kb2 controlled lx is
  60% −1; the model predicts 62% negative) — it is NOT direction tracking.

Acceptance criteria:

| criterion | target | measured | verdict |
|---|---|---|---|
| corr(lx) | ≥ 0.50 | 0.0593 | **FAIL** |
| corr(ly) | ≥ 0.50 | −0.0148 | **FAIL** |
| controlled stick MAE | ≤ 0.25 | 0.5135 (SmoothL1) / 0.8546 (L1) | **FAIL** |
| button_acc | ≥ 0.9500 | 0.9601 (train eval) / 0.9603 (bench) | **PASS** |
| unittest discover | green | 543 tests, OK (skipped=7) | **PASS** |
| compare_bench old+new | runs | ran, `bench_report_t124.json` | **PASS** |

## 2. What was implemented

`agent/feature_cache.py`
- `--delta-lags 1,2,4,8` (default off) appends per-lag blocks
  `emb_delta<k>` = `emb[t]−emb[t−k]` and `radar_delta<k>` = `radar[t]−radar[t−k]`
  (ascending lag order). `_delta_block` zeroes rows at segment starts and
  wherever the lag window spans a timestamp gap > `--delta-max-gap-s`
  (default 1.0 s) — a delta never crosses a pause.
- `delta_lags`/`delta_max_gap_s` participate in `feature_schema_dict` →
  `feature_schema_hash` only when lags are built, so a static cache's schema
  (and hash) is unchanged (`aa4893b9d53d64bc` static vs
  `0b63543cc800282e` delta). With the flag off the npz key set is exactly the
  pre-T-124 set (test-enforced).
- New: `parse_delta_lags`, `DEFAULT_DELTA_LAGS`, `DELTA_MAX_GAP_S`, meta keys
  `delta_lags`/`delta_max_gap_s`.

`agent/train_gru.py`
- `--stick-features {auto,static,delta,both}` (default `auto` → `both` when
  delta blocks exist, else `static`; explicit `delta`/`both` degrade to
  `static` with a printed notice on static caches).
- Feature layouts gain a `+delta` suffix: `emb+radar+delta` =
  `[emb | radar_feat | per-lag emb_delta<k>, radar_delta<k>]`.
- The model consumes the FULL normalized matrix but splits internally:
  GRU/button head see only `x[:, :, :static_dim]`; the tanh axis head sees
  `[GRU hidden | x[:, :, sel_lo:sel_hi]]` where the slice is static / delta /
  both per `--stick-features` (constants `stick_lo`/`stick_hi` are baked into
  the scripted checkpoint).
- `--stick-loss {all,controlled}` (default `controlled`): stick SmoothL1 is
  normalized over rows with `|lx|>eps or |ly|>eps` only (eps=0.15,
  mask-aware — unobserved axes never count).
- `_val_eval` reports beside `stick_mae`: `stick_mae_ctl`, `n_ctrl`,
  per-axis `stick_corr_*`, `stick_sign_*`, `stick_mpred_ctl_*`; meta records
  `stick:{features,mode,sel,static_dim,delta_lags,loss}` and a best-epoch
  `eval` block.
- `ensure_caches` takes `delta_lags`/`delta_max_gap_s`/`accept_delta_lags`
  (auto accepts delta OR static schema); train aborts on cross-session
  feature-width/lag mismatch.
- `--delta-lags`, `--delta-max-gap-s` also exposed on the train CLI; default
  lags = `fc.DEFAULT_DELTA_LAGS` whenever a delta plan needs a build.

## 3. Caches built (worktree `data/feature_cache/human/`, schema `0b63543cc800282e`, lags [1,2,4,8], max_gap 1.0 s)

| session | rows | sha256 |
|---|---|---|
| run_20261101_humandemo1_kb2 | 17 371 | `99bfc97f5580cd339259e4234973182a19e95186a687ce1587f7b47bdc0baf1d` |
| session1 | 10 597 | `8ab98b53e87dbbf4750594426d78398ad429ce60c920208121ed3b9a731b74a6` |
| 20261103_032459 | 14 798 | `7a22c2251e74e68689c319b64ca5e9bbe85ec7027afc57eca1a0e57ee1722708` |
| 20261103_035417 | 14 610 | `19d53ecf6ddda0526f7b67c0cd7606a20081b57b4198a07bc0937d520c3a7ffc` |
| 20261103_042612 | 20 385 | `05acb0029a0d55fc373d9c71ea9a78958a7ee66ddec1d084dcdf45de412553fe` |

Feature dims: **static `emb+radar` = 538** (512+26); **`emb+radar+delta` =
2690** (538 + 4 lags × 538 = +2152). 16 npz keys per delta cache (8 static +
8 delta). Build report: `out/fc/cache_delta_build.json`.

## 4. Why the stick acceptance failed (decomposition)

1. The model DOES learn from delta features in-sample: on `session1`
   (human demo, same family as kb2) corr lx/ly = 0.545/0.397, sign 0.90/0.88,
   ctl_mae 0.222. Wiring verified end-to-end (axis sel = [538,2690], scripted
   checkpoint reproduces in-sample numbers).
2. The learned delta-only direction (axis-layer weights restricted to delta
   columns) scores corr **−0.009/−0.006** on kb2 — and only 0.03–0.06 even on
   the kbd_trial train sessions it was fit on. The usable in-sample signal
   mostly came through the GRU hidden on static features.
3. On kb2, an ordinary least-squares fit **on kb2 itself** shows delta is
   *worse* than static: corr 0.40 vs 0.56, ctl_mae 0.83 vs 0.68. No linear
   fit on kb2 — in-sample, unlimited capacity — approaches ctl_mae ≤ 0.25.
4. The ticket's "linear head on delta features, in-sample MAE 0.235/0.181" is
   consistent with an **all-rows** MAE (≈73% of kb2 rows are no-op): my kb2
   delta lstsq gives mae_all lx/ly = 0.283/0.208 — the same ballpark. On
   controlled rows the same fit scores 0.83. The probe never measured
   controlled-row or cross-session generalization.
5. Contributing factors (plausible, not proven): sessions run at different
   frame rates (kbd_trial 10 fps, session1 ~12 fps, kb2 ~15 fps) so a frame-lag
   delta spans ~1.5× different time; kbd sessions produce step-function stick
   inputs vs human analog ramps; emb delta directions are session-specific.

Conclusion: on this split, stick direction does NOT live in transferable
frame-lag deltas of the frozen embedding — the in-sample probe result did not
survive cross-session evaluation. The delta cache + routing + controlled loss
are correct and reusable; the feature hypothesis itself fails on kb2.

## 5. Exact commands run

```bash
# caches (worktree CWD; --out relative so all writes stay inside the worktree)
python -m agent.feature_cache \
  --manifest E:/NitroGen-main/data/manifests/train_manifest_20261103_batch4_kbd.json \
  --delta-lags 1,2,4,8 --out data/feature_cache

# required training run (deviation: absolute manifest path + explicit
# --cache-dir, because manifest root=E:\NitroGen-main would otherwise resolve
# caches OUTSIDE the worktree)
python -m agent.train_gru \
  --manifest E:/NitroGen-main/data/manifests/train_manifest_20261103_batch4_kbd.json \
  --cache-dir E:/NitroGen-main-worktrees/T-124/data/feature_cache \
  --stick-features delta --epochs 20 --seed 42 --amp \
  --out out/fc/bc/gru_delta_s42
# -> early-stopped epoch 6 (best val_loss epoch 1); exported
#    out/fc/bc/gru_delta_s42 (+ .state.pt, .json meta)

# extra diagnostic run (covers the default 'auto' resolution = 'both')
python -m agent.train_gru --manifest ... --cache-dir ... \
  --stick-features both --epochs 20 --seed 42 --amp \
  --out out/fc/bc/gru_delta_s42_both

# tests
python -m unittest discover -s agent -p "*test*.py"   # Ran 543, OK (skipped=7)

# old + new checkpoints through one bench
python -m agent.compare_bench \
  --champion E:/NitroGen-main/out/fc/bc/policy_s3.pt \
  --gru E:/NitroGen-main/out/fc/bc/gru_kbd4_s42 \
        E:/NitroGen-main/out/fc/bc/gru_kbd4_s123 \
        E:/NitroGen-main/out/fc/bc/gru_kbd4_s2026 \
        E:/NitroGen-main-worktrees/T-124/out/fc/bc/gru_delta_s42 \
        E:/NitroGen-main-worktrees/T-124/out/fc/bc/gru_delta_s42_both \
  --split-spec out/fc/bc/gru_delta_s42.json \
  --manifest E:/NitroGen-main/data/manifests/train_manifest_20261103_batch4_kbd.json \
  --out out/fc/bc/bench_report_t124.json
```

Interpreter: `E:\NitroGen-main\.venv\Scripts\python.exe` (torch 2.6.0+cu124,
CUDA). The worktree venv lacks torch; no dependencies were added.

## 6. Unit tests added (22, all green)

`feature_cache_test.py`: `test_parse_delta_lags`, `test_delta_block_math`,
`test_delta_block_gap_break`, `test_schema_hash_delta_participates`,
`test_build_writes_delta_arrays`, `test_build_delta_gap_break`,
`test_no_delta_keys_when_off`.

`train_gru_test.py`: `test_feature_matrix_delta_block_order`,
`test_resolve_layout_strips_delta_when_absent`,
`test_resolve_layout_delta_without_emb`,
`test_stick_feature_mode_resolution`,
`test_controlled_rows_only_in_denominator`,
`test_controlled_respects_observed_mask`, `test_all_mode_is_default`,
`test_button_path_is_static_only`, `test_static_sel_ignores_delta_cols`,
`test_scriptable_delta_model`, `test_stick_sel_of`,
`test_auto_accept_reuses_static_or_delta`, `test_builder_receives_delta_lags`,
`test_delta_stick_end_to_end`, `test_auto_picks_static_without_delta_cache`.

Full suite: `Ran 543 tests in 7.4s — OK (skipped=7)` (last run on the final
diff state).

## 7. Locked assets / refused / UNKNOWN

- Untouched: `data/manifests/*holdout*`, `agent/DECISIONS.md`,
  `out/fc/bc/policy_s3.pt` (read-only use as encoder + bench champion),
  gates, reward config, D-55 mapping, 25-dim contract. `git status` shows only
  the four intended `agent/*` files modified.
- Holdout (`session2`) never touched or evaluated.
- Deviation from the literal acceptance commands: absolute `--manifest` +
  explicit `--cache-dir` were required to keep all writes inside the worktree
  (manifest `root` points at the main checkout). The training command's flags
  (`--stick-features delta --epochs 20 --seed 42 --amp`) match the spec.
- **UNKNOWN**: whether any feature set can reach corr ≥ 0.50 / ctl MAE ≤ 0.25
  on kb2 — the delta mechanism is falsified here, alternatives are unproven.
- **UNKNOWN**: the precise root cause of non-transfer (session-specific emb
  dynamics vs fps mismatch vs input-device step dynamics) — hypotheses listed
  in §4, none isolated experimentally.
- **UNKNOWN**: holdout performance of the new checkpoint (never run, per lock).
