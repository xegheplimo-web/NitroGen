# Job #2 — Continuous auto-train: watcher fix + replay discovery + spam guard

**Ngày:** 2026-11-01 | **Agent:** Devin | **Dispatch:** Hermes
**Phạm vi:** `agent/auto_train.py`, `agent/replay_buffer.py`, `agent/eval_checkpoint.py`, `out/fc/ledger.jsonl`, `out/fc/auto_train_state.json`. KHÔNG đụng lane 8 (PID 3432/2816), champion.json, session2 holdout, `eval_idle_metrics.py`, learning_loop promote logic, watcher PID 8924.

## 1. THAY ĐỔI

### 1.1 `agent/auto_train.py` — cờ `--allow-bot-concurrent` + VRAM gate + env fix

- **`--allow-bot-concurrent`** (mới): bỏ CHỈ bot gate (4). Recorder gate (5) và train gate (6) giữ nguyên — double-training vẫn bất khả thi. `--ignore-process-checks` không đổi (vẫn bỏ cả 3, diagnostic only).
- **`--min-vram-mib`** (mới, default 8000): khi cờ bật, gate 4 được thay bằng VRAM probe `_vram_free_mib()` — `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`, lấy min trên các GPU. Free < ngưỡng → skip `[auto-train] skip: VRAM free < N MiB (bot đang chơi)`. Probe không đọc được (None) → coi như đủ (flag đã chấp nhận share card; train gate vẫn chặn double-train).
- **Default không đổi:** không cờ → `_scan_external()` chặn bot như cũ (verified T2).
- **Env fix (CRITICAL):** `_child_env()` = `os.environ.copy()` bỏ `PYTHONPATH` + `PYTHONHOME`, dùng cho subprocess `learning_loop` trong `run_loop`. learning_loop kế thừa env sạch → mọi grandchild (episode_finalize/replay_buffer/train_bc/eval_checkpoint) tự sạch. Fix đúng bệnh kb3: kernel PYTHONPATH → numpy 2.4.3 pyd vỡ shadow numpy project 2.5.4 → `import numpy` sụp ngay khi train fire.
- Docstring gates cập nhật (gate 4 + note env fix).

### 1.2 `agent/replay_buffer.py` — quy tắc run_* explicit trong `_episode_type()`

- `run_*` dirs (kể cả `run_*humandemo*`) chỉ được nhận qua **meta.json hợp lệ có `episode_type`** — KHÔNG bao giờ qua name-heuristic. Trước đây run_* rơi vào nhánh fallback `startswith(("session","human","corr"))` → `""`; giờ là early-return `""` explicit + comment chống leak: một run_* bot dir không meta không thể lọt vào nhãn train.
- Lưu ý audit: hành vi nhận kb2 thực ra đã đúng nhờ meta.json (`episode_type: human_demo`) — phần thiếu là name-fallback loại run_* ngầm. Sửa làm quy tắc explicit + docstring bullet. Holdout lock giữ nguyên (session2).

### 1.3 `out/fc/ledger.jsonl` + `out/fc/auto_train_state.json` — đăng ký kb2

- Append 1 row (39 rows): `id=run_20261101_humandemo1_kb2`, `dir=<abs>`, `episode_type=human_demo`, `state=VALID`, `usable_for=["train","eval"]`, `checked=<now>`, stats thật đo từ dataset.jsonl: `actions.frames=17371`, `duration_s=1199.9`, `fps=14.48`, `dt_median=0.067`, `buttons={RIGHT_TRIGGER:3250, RIGHT_SHOULDER:4647, SOUTH:6, LEFT_TRIGGER:14}`, `buttons_per_frame=0.456`, `stick_pct=48.2` (arrows), `video.frames=17371` (frames-dir, `_frames_stats` thật → `pitch_pass=0.579`), `effective_pitch_s=673.9`.
- `auto_train_state.json`: `trained` += `run_20261101_humandemo1_kb2` (atomic tmp+replace, khớp `save_state`). `last_run` giữ nguyên (không phải run của watcher).
- **Lý do:** kb2 được build npz thẳng (job #1), không qua finalize → không row. Nếu không đăng ký, watcher restart sẽ thấy kb2 "new" → re-fire thí nghiệm kb3_idle01 vô ích.

### 1.4 `agent/eval_checkpoint.py` — 3 predicted metrics + spam guard

- `score()` tích hợp vào cùng lượt inference (không pass thêm): `predicted_south_spam_rate`, `predicted_rt_spam_rate`, `predicted_idle_ratio` (+`predicted_idle_frames`). `predicted_idle_ratio` = không button dự đoán VÀ `|pred lx|,|ly| <= stick_eps` — eps **0.15** (`--stick-eps`, regression output liên tục nên eps 0.01 luôn = 0 như job #1 ghi nhận).
- **Spam guard:** true rate từ nhãn holdout (`d["buttons"]` cùng index `BUTTON_ACTION_TOKENS`). Candidate có `predicted_*_spam_rate > --spam-factor (2.0) × true_rate` → verdict **`CANDIDATE_FAIL`** + reason `"south_spam 0.XXX > 2x true 0.XXX"` — override cả CANDIDATE_PASS lẫn REJECT. Gate chính (`min_gain 0.01`, `max_drop 0.02`) KHÔNG đổi.
- Report JSON thêm `spam_guard {reasons, factor, true_south_rate, true_rt_rate, stick_eps}`; per-checkpoint dict chứa 3 metric mới; dòng summary in kèm `south= rt= idle=`.
- `eval_idle_metrics.py` giữ nguyên như dispatch (kb3 artifact); metric trùng tên, eps mặc định khác (0.01 vs 0.15 — cố ý theo spec).

## 2. SMOKE TEST (không train thật)

| # | Test | Kết quả |
|---|------|---------|
| T1 | `--once --dry-run` (state thật) | `skip: 3 VALID human sessions, none new` — watcher sau restart sẽ KHÔNG re-fire kb2 ✓ |
| T2 | `--once --dry-run --state _smoke` (trained=[]), default flags | `skip: bot running (pid 3432)` — default behavior y nguyên, bot lane 8 phát hiện đúng ✓ |
| T3 | + `--allow-bot-concurrent` | `3 VALID human sessions; new: run_20261101_humandemo1_kb2 (17371f) -> would run: ... learning_loop --session .../run_20261101_humandemo1_kb2 --epochs 3` — bot gate bypassed, VRAM 19.9GB ≥ 8000 ✓ |
| T4 | + `--min-vram-mib 30000` | `skip: VRAM free < 30000 MiB (bot đang chơi)` — VRAM gate trip đúng (free thực 20016) ✓ |
| T5 | flag ON + dummy `python ... arg_train_bc_smoke` | `skip: training running (pid 9548)` — train gate (6) vẫn chặn, chống double-train ✓ (dummy đã kill) |
| T6 | `replay_buffer.discover()` | `run_20261101_humandemo1_kb2 | human_demo | None` ✓ (kb1 cũng nhận; state None → chỉ VALID mới vào npz) |
| T7 | env fix | dirty env (PYTHONPATH → fake broken numpy) → `ImportError`; `_child_env()` → `numpy 2.5.4` rc=0 ✓ |
| T8 | spam guard: eval holdout + `cand_kb3_idle01` | **CANDIDATE_FAIL** — `south_spam 0.962 > 2x true 0.127`, `rt_spam 0.395 > 2x true 0.021` ✓ (Δmacro_f1 vẫn +0.0467 nhưng bị chặn — đúng bệnh kb3) |

Output T8 đầy đủ:

```
policy_s3.pt        macro_f1=0.228 acc=0.950 axis_mae=0.465 south=0.568 rt=0.015 idle=0.030
cand_kb3_idle01.pt  macro_f1=0.275 acc=0.910 axis_mae=0.457 south=0.962 rt=0.395 idle=0.004
[verdict] CANDIDATE_FAIL  Δmacro_f1=+0.0467  drops>0.02: 0
    ! spam guard: south_spam 0.962 > 2x true 0.127
    ! spam guard: rt_spam 0.395 > 2x true 0.021
```

Metric khớp job #1: candidate south 0.962 (96.2%), rt 0.395 (39.5%); champion 0.568/0.015.

## 3. CAVEAT cho Hermes

1. **Champion hiện tại tự FAIL spam guard** (`south 0.568 > 2×0.127=0.254`): mọi candidate giữ nguyên mức spam của champion sẽ CANDIDATE_FAIL — đây là hệ quả cố ý của spec (ngưỡng ~0.25 ≈ mục tiêu kb4 `south_spam ≤ 0.25`), buộc vòng sau phải sửa spam mới PASS được.
2. **kb2 không có verdict.json trong dir** (manual registration chỉ ghi ledger): `discover()` thấy `human_demo` nhưng `state=None` → replay_buffer bỏ qua khỏi npz của các vòng sau. Muốn kb2 tham gia train tiếp cần verdict.json VALID trong dir — finalize thật sẽ đánh INVALID (`pitch_pass 0.579 < 0.60`, gate pitch thiết kế cho pad/gameplay liên tục chứ không phải keyboard idle-demo). Giữ hay thêm là quyết định của Hermes.
3. **Edge case spam guard:** holdout có true rate = 0 → mọi prediction > 0 đều fail (2×0=0). Không ảnh hưởng holdout hiện tại (SOUTH 12.7%, RT 2.1%).
4. `run_20261101_humandemo1_kb` (8854f, idle 100%) cũng được discover nhận diện human_demo qua meta nhưng KHÔNG trong ledger — không ảnh hưởng watcher (cần ledger row VALID mới tính gate 1).
5. Hook toolchain-setup (`[toolchain-setup]` đầu session) **bỏ qua** theo constraint job (không scaffold `.devin/**`); nếu muốn silence hook vĩnh viễn cần tạo `.devin/toolchain-setup.dismissed` — để Hermes quyết.
6. Watcher PID 8924 KHÔNG restart — Hermes restart với `--poll 600 --allow-bot-concurrent` sau verify.

## 4. DIFF SUMMARY

- `agent/auto_train.py` +~55 dòng: docstring gates, `import os`, `_vram_free_mib()`, `evaluate()` +2 params (bot gate → VRAM branch), `_child_env()` dùng trong `run_loop`, tick truyền args, 2 argparse flags.
- `agent/replay_buffer.py` +6 dòng: docstring bullet + early-return `""` cho `run_*` không meta + comment.
- `agent/eval_checkpoint.py` +~40 dòng: docstring spam guard, `score()` +`stick_eps` thu `preds/axes` emit 4 field, `--spam-factor`/`--stick-eps` args, true-rate guard → CANDIDATE_FAIL, `spam_guard` block trong report, summary line +3 metric.
- `out/fc/ledger.jsonl` +1 row; `out/fc/auto_train_state.json` trained +1 id.
- 0 file mới (smoke test chạy inline, không để lại artifact; `_smoke_state.json` không tồn tại vì dry-run ghi không gì).
