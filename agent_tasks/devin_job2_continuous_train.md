# Devin Job #2: Vòng lặp train tự động liên tục — auto_train watcher + replay discovery fix

**Context:** Hermes is the Lead Orchestrator. You (Devin) are the ONLY coding agent.
**Đây là job #2 — job kb3_idle01 ĐÃ HOÀN TẤT (report: agent_logs/kb3_idle01.md). Hermes dispatch.**

## Current state (2026-11-01)

- Bot lane 8 RUNNING: PID 3432 + 2816, policy `cand_kb2v1.pt` — KHÔNG ĐỘNG VÀO.
- Job #1 (kb3_idle01): DONE — `cand_kb3_idle01.pt` + eval CANDIDATE_PASS (Δmacro_f1 +0.0467) NHƯNG **PROMOTION REJECTED**: predicted SOUTH spam 96.2% (true 12.7%), RT spam 39.5% (true 2.1%). Bài học: offline gate không thấy spam → eval gate cần spam guard. Chi tiết: `agent_logs/kb3_idle01.md`.
- auto_train watcher (vòng lặp có sẵn): `python -m agent.auto_train --poll 600` — ĐANG CHẠY (PID 8924) với default gates. Nó gọi `learning_loop --session <dir> --tag <id> --epochs 3` (KHÔNG --promote) khi mọi gate PASS.
- GPU RTX 3090: bot dùng 3.9/24.6 GB → CÒN THỪA ~20 GB.

## Vấn đề cần sửa (audit đã xác minh)

1. **Gate 4 của auto_train.py chặn train khi bot đang chơi** (`--ignore-process-checks` bỏ TẤT CẢ process gates kể cả train gate → nguy cơ double-training). Cần cờ RIÊNG chỉ bỏ bot gate.
2. **`replay_buffer.py` discover()** dùng `d.name.startswith(("session", "human", "corr"))` → KHÔNG nhận `run_20261101_humandemo1_kb2` (17,371 frames) → các demo tương lai đặt tên `run_*` sẽ bị bỏ khỏi replay.
3. **`run_20261101_humandemo1_kb2` KHÔNG có trong ledger.jsonl** — build thẳng npz không qua finalize → watcher không thể track nó trong `trained`.
4. **CRITICAL — PYTHONPATH shadow làm chết train subprocess**: spawn `.venv/Scripts/python.exe` từ env kế thừa PYTHONPATH (kernel Hermes) → numpy kernel 2.4.3 (pyd vỡ) shadow numpy project 2.5.4 → `import numpy` sụp. Shell của bạn sạch nên không thấy, nhưng watcher (chạy từ terminal Hermes) khi fire learning_loop kế thừa env bẩn → mọi vòng train từ watcher chết ngay khi import. Fix trong code bắt buộc.
5. **Offline eval gate có điểm mù**: kb3_idle01 PASS macro_f1 +0.0467 nhưng là model spam (SOUTH 96%). Cần spam guard trong verdict.

## Task

### 1. Sửa `agent/auto_train.py` — thêm cờ `--allow-bot-concurrent`

- Cờ mới: bỏ CHỈ bot gate (4). GIỮ NGUYÊN recorder gate (5) và train gate (6) — chống double-training.
- Khi cờ bật: kiểm tra VRAM rỗi trước khi chạy — dùng `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`; nếu < 8000 MiB → skip với reason rõ ràng `[auto-train] skip: VRAM free < 8000 MiB (bot đang chơi)`.
- KHÔNG đổi default behavior: không có cờ → hành vi cũ y nguyên (env fix chỉ sửa lỗi import, không đổi hành vi).
- **CRITICAL env fix**: khi spawn `learning_loop`/`train_bc`, xóa `PYTHONPATH` khỏi env con: `env = os.environ.copy(); env.pop("PYTHONPATH", None)` (và `PYTHONHOME` nếu có). Dùng env này cho MỌI subprocess python.
- Cập nhật docstring gates.

### 2. Sửa `agent/replay_buffer.py` — discover() nhận run_* demo

- Mở rộng pattern: nhận cả `run_*humandemo*` (dataset dir có meta.json `episode_type: human_demo`).
- Chỉ thêm khi meta.json hợp lệ; bỏ qua khi không có meta.
- KHÔNG đổi logic holdout lock (session2 giữ nguyên làm holdout).

### 3. Đăng ký humandemo1_kb2 vào ledger + seed state

- Append 1 row vào `out/fc/ledger.jsonl`: id `run_20261101_humandemo1_kb2`, state `VALID`, episode_type `human_demo`, frames 17371, usable_for `["train","eval"]` — khớp format rows hiện có (đọc 1 row mẫu trước khi viết).
- Append `"run_20261101_humandemo1_kb2"` vào `out/fc/auto_train_state.json` `trained` list (đọc file, thêm id, ghi lại atomic tmp+replace) — **trước khi watcher restart**, để nó không re-fire experiment kb3_idle01 đã làm.
- Lý do trong report: tránh "lặp lại thí nghiệm vô ích".

### 4. Sửa `agent/eval_checkpoint.py` — spam guard + 3 metric dự đoán

- Trong CÙNG lượt inference đã có: tính thêm per-checkpoint `predicted_south_spam_rate`, `predicted_rt_spam_rate`, `predicted_idle_ratio` (eps stick 0.15) — tham khảo `agent/eval_idle_metrics.py` (script tách riêng của job #1 — GIỮ NGUYÊN file đó, không xóa).
- Verdict guard: candidate có `predicted_south_spam_rate` > 2× true SOUTH rate (hoặc rt tương tự) trên holdout → verdict `CANDIDATE_FAIL` kèm reason `"south_spam 0.XXX > 2x true 0.XXX"`.
- Mục tiêu: vòng lặp tự động KHÔNG BAO GIỜ đánh PASS model spam (bệnh kb3_idle01: macro_f1 +0.0467 PASS nhưng SOUTH 96% spam).
- KHÔNG đổi logic gate chính (min_gain 0.01 / max_drop 0.02) — chỉ THÊM guard.

### 5. Test smoke (không chạy training thật)

- `python -m agent.auto_train --once --dry-run` → in ra hành vi đúng với cờ bật/tắt.
- Verify `--allow-bot-concurrent` + VRAM ≥ 8000 → gate bot bị bỏ nhưng train gate vẫn chặn khi có train_bc chạy.
- Verify replay discover giờ thấy humandemo1_kb2 (in list sessions discovered, KHÔNG build npz thật trong test này).
- Verify env fix: spawn `python -c "import numpy; print(numpy.__version__)"` QUA chính helper spawn mới của auto_train → phải ra 2.5.4.
- Verify spam guard: chạy eval_checkpoint.py trên holdout với cand_kb3_idle01 → verdict phải CANDIDATE_FAIL reason south_spam (test TỐT — model đó đúng là spam).

## Constraints

- KHÔNG đụng lane 8 (PID 3432/2816), champion.json, session2 holdout, agent/eval_idle_metrics.py.
- KHÔNG chạy training thật trong job này (job #1 đã lo).
- KHÔNG tự promote. KHÔNG sửa learning_loop.py promote logic.
- Giữ mọi thay đổi minimal — sửa 3 file (auto_train.py, replay_buffer.py, eval_checkpoint.py) + ledger + state, không file mới (ngoại trừ 1 script test nếu cần).
- KHÔNG restart watcher (PID 8924) — Hermes làm sau verify.
- KHÔNG tự scaffold `.devin/**` hay file toolchain setup — job trước đã chết vì ForceAsk ở bước đó. Nếu cảm thấy cần setup file, BỎ QUA và ghi chú trong report.
- ASCII-only trong .ps1; không dùng biến $pid.

## Expected outputs

1. `agent/auto_train.py` có cờ `--allow-bot-concurrent` + VRAM gate, default behavior không đổi.
2. `agent/replay_buffer.py` discover() nhận run_*humandemo*.
3. Ledger có row `run_20261101_humandemo1_kb2` (VALID, human_demo, 17371f).
4. `auto_train_state.json` trained list có thêm `run_20261101_humandemo1_kb2`.
5. `agent/eval_checkpoint.py` emit 3 metric dự đoán + spam guard CANDIDATE_FAIL.
6. Smoke test output trong report (gồm test env fix + test spam guard).
6. Report: `E:/NitroGen-main/agent_logs/job2_continuous_train.md` — liệt kê từng thay đổi + diff tóm tắt + kết quả smoke test.

## Sau job này (Hermes làm, không phải Devin)

- Hermes verify độc lập → restart watcher với `--poll 600 --allow-bot-concurrent`.
- Từ đó: Sếp record demo mới → finalize vào ledger → watcher tự train vòng sau → eval trên holdout (có spam guard) → report. Không bao giờ tự promote.
- Vòng kế (kb4): giảm SOUTH pos_weight 16.2 → 4–8 — mục tiêu south_spam ≤ 0.25 (kb3_idle01.md §7).
