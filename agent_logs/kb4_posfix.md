# kb4_posfix — retrain pos_weight cap 8.0 (single-variable A/B vs kb3)

- Cycle ID: `kb4_posfix`
- Start: 2026-11-01T06:14:54Z
- End: 2026-11-01T06:19:49Z
- Data: `out/fc/bc/replay_kb3_idle01.npz` (27,968 frames, reused as-is; idle weights baked)
- Recipe: warm-start `--init-from out/fc/bc/policy_s3.pt`, epochs 8, patience 3, val_mode middle — identical to kb3; only `--pos-weight-cap 8.0` differs.
- Change to `agent/train_bc.py`: added `--pos-weight-cap` (float, default None). None ⇒ `np.clip(neg/pos, 1.0, 50.0)` (old behaviour); set ⇒ clip at the given cap. No other change.

## Train stdout (agent_logs/kb4_posfix.log)

```
[data] train=25171 val=2797 buttons=21 stack=3 val_mode=middle
[model] warm-start out/fc/bc/policy_s3.pt missing=0 unexpected=0
[model] lr backbone=3e-05 head=0.0003 params backbone=11195328 head=11799
[data] pos_weight: {'EAST': 2.3, 'LEFT_TRIGGER': 8.0, 'NORTH': 8.0, 'RIGHT_SHOULDER': 7.9, 'RIGHT_TRIGGER': 3.6, 'SOUTH': 8.0, 'WEST': 8.0}
{"epoch": 1, "train_loss": 0.1595, "val_loss": 0.353, "val_button_acc": 0.9353, "seconds": 56.2}
{"epoch": 2, "train_loss": 0.11, "val_loss": 0.3628, "val_button_acc": 0.9427, "seconds": 55.9}
{"epoch": 3, "train_loss": 0.0876, "val_loss": 0.3582, "val_button_acc": 0.9469, "seconds": 55.4}
{"epoch": 4, "train_loss": 0.0741, "val_loss": 0.3774, "val_button_acc": 0.9503, "seconds": 53.2}
[stop] no val improvement for 3 epochs (best 0.3530)
[eval] per-button: {"EAST": {"precision": 0.503, "recall": 0.702, "true": 614, "predicted": 857}, "NORTH": {"precision": 0.0, "recall": 0.0, "true": 14, "predicted": 1}, "RIGHT_SHOULDER": {"precision": 0.398, "recall": 0.622, "true": 460, "predicted": 719}, "RIGHT_TRIGGER": {"precision": 0.595, "recall": 0.655, "true": 681, "predicted": 749}, "SOUTH": {"precision": 0.113, "recall": 0.562, "true": 235, "predicted": 1171}, "WEST": {"precision": 0.0, "recall": 0.0, "true": 6, "predicted": 0}}
[done] out\fc\bc\cand_kb4_posfix.pt (best val loss 0.3530)
```

## pos_weight thực tế (cap 8.0 vs kb3 cap 50)

| action | kb3 (cap 50) | kb4 (cap 8.0) |
|---|---|---|
| EAST | 2.3 | 2.3 |
| LEFT_TRIGGER | 50.0 | 8.0 |
| NORTH | 50.0 | 8.0 |
| RIGHT_SHOULDER | 7.9 | 7.9 |
| RIGHT_TRIGGER | 3.6 | 3.6 |
| SOUTH | 16.2 | **8.0** |
| WEST | 50.0 | 8.0 |

## Epoch table

| epoch | train_loss | val_loss | val_button_acc | seconds |
|---|---|---|---|---|
| 1 | 0.1595 | 0.3530 | 0.9353 | 56.2 |
| 2 | 0.1100 | 0.3628 | 0.9427 | 55.9 |
| 3 | 0.0876 | 0.3582 | 0.9469 | 55.4 |
| 4 | 0.0741 | 0.3774 | 0.9503 | 53.2 |

Early stop after epoch 4 (patience 3, best val_loss 0.3530 @ epoch 1). Checkpoint saved = epoch-1 weights.

## Holdout eval — `out/fc/bc/replay_s2run_holdout.npz` (2,573 frames, LOCKED)

Gate defaults: spam factor 2.0, stick_eps 0.15, min_gain 0.01, max_drop 0.02.

### Headline + spam metrics

| metric | champion `policy_s3.pt` | candidate `cand_kb4_posfix.pt` | true rate |
|---|---|---|---|
| macro_f1 | 0.2283 | 0.2440 (Δ **+0.0157**) | — |
| button_acc | 0.9504 | 0.9318 | — |
| axis_mae | 0.4647 | 0.4773 | — |
| predicted_south_spam_rate | 0.5678 | **0.5849** | 0.1275 |
| predicted_rt_spam_rate | 0.0155 | **0.3168** | 0.0206 |
| predicted_idle_ratio | 0.0000 | 0.0004 | — |

### Per-action P/R/F1

| action | champion P | champion R | champion F1 | cand P | cand R | cand F1 | support |
|---|---|---|---|---|---|---|---|
| EAST | 0.549 | 0.827 | 0.660 | 0.667 | 0.575 | **0.618** | 1144 |
| NORTH | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 6 |
| RIGHT_SHOULDER | 0.000 | 0.000 | 0.000 | 0.047 | 0.123 | 0.068 | 187 |
| RIGHT_TRIGGER | 0.050 | 0.038 | 0.043 | 0.031 | 0.472 | 0.058 | 53 |
| SOUTH | 0.129 | 0.573 | 0.210 | 0.142 | 0.649 | 0.232 | 328 |
| WEST | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4 |

### Gate output (verbatim)

```
[verdict] CANDIDATE_FAIL  Δmacro_f1=+0.0157  drops>0.02: 1
    ! spam guard: south_spam 0.585 > 2x true 0.127
    ! spam guard: rt_spam 0.317 > 2x true 0.021
    - EAST: 0.66 -> 0.618
```

## VERDICT: CANDIDATE_FAIL

Reasons (do gate tính, không override):

1. `south_spam 0.5849 > 2× true 0.1275` — cap 8.0 giảm SOUTH spam so với kb3 (0.5849 vs 0.962) nhưng vẫn gấp ~4.6× true rate; head vẫn over-predict SOUTH.
2. `rt_spam 0.3168 > 2× true 0.0206` — RT spam ~15× true rate, tệ hơn cả champion (0.0155).
3. Drop > 0.02: EAST F1 0.660 → 0.618.

Nhận xét: pos_weight cap 8.0 là cải thiện theo đúng hướng (SOUTH spam 96.2% → 58.5% vs kb3) nhưng **không đủ** — SOUTH head vẫn bão hòa trên holdout. Biến duy nhất đã đổi đúng như spec; không phải lỗi pipeline.

Artifacts: `out/fc/bc/cand_kb4_posfix.pt`, `out/fc/bc/cand_kb4_posfix.json`, `out/fc/bc/eval_kb4_posfix.json` (đã merge predicted_idle_ratio / south / rt qua `eval_idle_metrics.py`), logs `agent_logs/kb4_posfix.log` + `agent_logs/kb4_posfix_eval.log`.

**KHÔNG promote — chờ Hermes verify + gameplay test.** champion.json và `policy_s3.pt` không đụng tới.
