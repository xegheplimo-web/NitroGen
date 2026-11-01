# FC Online Training Cycle kb3_idle01 — Báo cáo vòng 1

**Cycle ID:** kb3_idle01 | **Thời gian:** 2026-11-01 11:57–12:20 (+07) | **Train:** Devin CLI job #1 | **Verify:** Hermes (độc lập)

## QUYẾT ĐỊNH TÓM TẮT

| Hạng mục | Kết quả |
|---|---|
| Offline eval (holdout LOCKED 2,573 frames) | **CANDIDATE_PASS** — Δmacro_f1 = +0.0467, không metric nào rụt >0.02 |
| **PROMOTION** | **TỪ CHỐI — spam regression nghiêm trọng** |
| Lý do | Candidate dự đoán SOUTH (chuyền/sút) trong **96.2%** frame (champion 56.8%, human thật 12.7%) và RIGHT_TRIGGER trong **39.5%** (champion 1.6%, human 2.1%) → nếu promote, bot spam nút gần như liên tục |
| Champion đang chơi | `policy_s3.pt` GIỮ NGUYÊN — lane 8 (PID 3432) không đổi |

## 1. DỮ LIỆU
- `out/fc/bc/replay_kb3_idle01.npz` + `.json`: 27,968 frames = session1 (10,597) + `run_20261101_humandemo1_kb2` (17,371)
- Idle downweight 0.25 → idle gradient mass 40.1% → **14.4%**
- Build script: `agent/build_replay_kb3.py` (Devin). Hermes audit khớp: idle 24.3% (session1) + 49.8% (demo) = 40.1% combined ✓

## 2. TRAIN
- `agent/train_bc.py`, warm-start từ champion `policy_s3.pt`, max 8 epochs
- **Early stop epoch 4** — best val_loss 0.4058 (epoch 1), val_button_acc 0.918 → 0.944
- pos_weight (val split, 21 buttons): EAST 2.02, NORTH 20.6, RIGHT_SHOULDER 3.26, RIGHT_TRIGGER 16.2, SOUTH 16.2, WEST 65.2 …
- Log: `agent_logs/train_kb3_idle01.log`; checkpoint `out/fc/bc/cand_kb3_idle01.pt` + manifest

## 3. EVAL HOLDOUT (replay_s2run_holdout.npz = session2, 2,573 frames)

| | macro_f1 | button_acc | axis_mae |
|---|---|---|---|
| Champion `policy_s3.pt` | 0.228 | 0.950 | 0.465 |
| Candidate `cand_kb3_idle01` | **0.275** | 0.910 | 0.457 |

Δmacro_f1 = +0.0467 → offline PASS. Eval: `out/fc/bc/eval_kb3_idle01.json`.

## 4. PER-ACTION P/R/F1 (holdout)

| Action | Champion P/R/F1 | Candidate P/R/F1 | Đánh giá |
|---|---|---|---|
| EAST | 0.549 / 0.827 / 0.660 | 0.639 / 0.768 / 0.698 | Cải thiện |
| SOUTH | 0.129 / 0.573 / 0.210 | 0.129 / **0.976** / 0.228 | Recall gần tối đa, nhưng spam 7.6× true rate |
| RIGHT_TRIGGER | 0.050 / 0.038 / 0.043 | 0.032 / **0.623** / 0.062 | Recall tăng mạnh, spam 19× true rate |
| RIGHT_SHOULDER | 0.000 / 0.000 / 0.000 | 0.068 / 0.316 / 0.112 | Mới học được |
| NORTH / WEST | 0 / 0 / 0 | 0 / 0 / 0 | Quá hiếm (6 / 4 frames) — không học được |

## 5. 3 METRIC DỰ ĐOÁN (agent/eval_idle_metrics.py — merge vào eval JSON)

| Metric | Champion | Candidate | True (human) | Ngưỡng từ chối đề xuất |
|---|---|---|---|---|
| predicted_south_spam_rate | 0.568 | **0.962** | 0.127 | > 2× true (0.254) |
| predicted_rt_spam_rate | 0.016 | **0.395** | 0.021 | > 2× true (0.041) |
| predicted_idle_ratio | 0.000 | 0.000 | 0.606 (no stick) | Metric cần eps 0.15 thay vì 0.01 (regression output liên tục, eps 0.01 luôn = 0) |

**Đọc hiểu:** idle downweight hoàn thành mục tiêu recall (action hiếm được bắn nhiều hơn) NHƯNG tệ hơn ở spam: SOUTH 56.8% → 96.2%. Offline gate chỉ nhìn macro_f1/drops nên KHÔNG thấy regression hành vi này — đúng bệnh Sếp cảnh báo "macro_f1 tăng không có nghĩa đá tốt hơn".

## 6. NGUYÊN NHÂN GỐC
- SOUTH pos_weight 16.2 (cân bằng 1/6.6% ≈ 15) + idle downweight 0.25 cắt 75% gradient mass của "no button" → SOUTH chiếm ưu thế tuyệt đối trong loss, logit SOUTH > 0 gần như mọi frame
- Champion cũng spam SOUTH (56.8%) — bệnh nền recipe; idle downweight làm tệ hơn
- Distribution mismatch: SOUTH 6.6% (train) vs 12.7% (holdout)

## 7. HÀNH ĐỘNG VÒNG KẾ TIẾP (kb4)
1. Giảm SOUTH pos_weight 16.2 → 4–8 (hoặc focal loss) — mục tiêu south_spam ≤ 0.25
2. **Spam guard vào eval gate** (eval_checkpoint.py): predicted_south_spam_rate > 2× true rate → verdict CANDIDATE_FAIL kèm reason — chặn promote model spam
3. Tích hợp 3 metric dự đoán vào eval_checkpoint.py (cùng 1 lượt inference, bỏ script tách riêng cho các vòng sau)
4. Gameplay test bắt buộc trước MỌI promote (≥10 trận, PASS/FAIL theo chỉ thị Sếp)
5. idle_ratio eps 0.15

## 8. SỰ CỐ VẬN HÀNH (đã xử lý, lưu cho vòng sau)
- Devin ForceAsk chết ở bước tự scaffold `.devin/**` ("rejected a tool call that requires confirmation") → phần còn lại của job #1 do Hermes verify hoàn tất: eval + metrics + report. Checkpoint + dataset + build script của Devin giữ nguyên.
- **PYTHONPATH shadow**: spawn `.venv/Scripts/python.exe` từ env kế thừa PYTHONPATH (kernel Hermes) → numpy kernel 2.4.3 (pyd vỡ) shadow numpy project 2.5.4 → `import numpy` sụp. **Fix bắt buộc: spawn subprocess với env sạch** (chỉ PYTHONIOENCODING + system vars). Verified: numpy 2.5.4 + torch 2.6.0+cu124 + CUDA OK.
- Đã đưa env-fix + spam-guard vào card job #2 (fix `run_loop` của auto_train.py + eval gate).

## 9. BẰNG CHỨNG
- `out/fc/bc/replay_kb3_idle01.npz` + `.json` (11:57) — dataset
- `out/fc/bc/cand_kb3_idle01.pt` (11:58) + `cand_kb3_idle01.json` (12:01) — checkpoint + manifest
- `out/fc/bc/eval_kb3_idle01.json` (12:15 Hermes eval + 12:20 metrics merge) — eval + 3 metric mới
- `agent_logs/train_kb3_idle01.log`, `agent_logs/kb3_idle01_devin.log` — logs
- Watcher train tự động: `--poll 600` PID 8924 đang chạy, gate 1 đúng thiết kế (đợi dữ liệu human mới qua ledger)
