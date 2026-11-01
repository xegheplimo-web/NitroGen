# FC Online Intelligence Roadmap — v1 (2026-11-01)

Nguồn: 2 directive của Sếp (paste 05:14 — upgrade trí tuệ P0-P5 + kiến trúc hierarchical; paste 05:16 — Opponent Intelligence Learning). Tài liệu này = quyết định kiến trúc của Hermes (Technical Owner), là nguồn cho các Devin card tiếp theo.

## 0. Trạng thái đã VERIFY (evidence, không suy đoán)

| Hạng mục | Trạng thái | Evidence |
|---|---|---|
| P0 — đứng im / control ổn định | **DONE** | Lane 8 (PID 3432/2816) chơi + record (~11.9 fps, stderr sạch, DXGI capture ổn), frames ghi vào `out/fc/pad_run_kb2v1_8` |
| Kiến trúc hiện tại | ResNet-18 ImageNet + 2 heads (12 button BCE + 2 stick MSE), stack-3 frames as channels | `agent/train_bc.py` class `Net` |
| Champion `policy_s3.pt` | macro_f1 holdout 0.2283; **SOUTH spam 56.8%** (true 12.7%), RT 1.6% (true 2.1%) | `eval_kb3_idle01.json` |
| kb3_idle01 | macro_f1 0.2750 (+0.0467) NHƯNG spam SOUTH 96.2% / RT 39.5% → **REJECTED** | job #1 + eval độc lập Hermes |
| Root cause spam (ĐÃ ĐO) | Lỗi model, không phải threshold: SOUTH head bão hòa — precision 0.097 cả ở threshold 0.9; calibration macro F1 0.440→0.355 | `calibrate_thresholds.py` chạy 12:57 (+07) |
| pos_weight hiện tại (auto clip 1..50) | EAST 2.3, LT 50, NORTH 50, RS 7.9, RT 3.6, **SOUTH 16.2**, WEST 50 | log train kb3 |
| kb4_posfix | ĐANG CHẠY (job #3): pos_weight cap 8.0, cùng recipe kb3 = single-variable A/B | card `devin_kb4_posfix.md` |
| Watcher auto-train | Sống, `--poll 600 --allow-bot-concurrent`, chờ session human MỚI; eval có spam guard | PID 12416, tick `12:53:45` |
| Loop dữ liệu | 3 session human VALID (session1, session2, humandemo1_kb2) — tất cả đã trained; chờ data MỚI | `auto_train_state.json` + ledger |

## 1. P0-P5 + acceptance gates (map từ directive Sếp)

| Stage | Gate hoàn thành | Trạng thái |
|---|---|---|
| P0 — hết đứng im, control ổn định | Cầu thủ phản hồi lệnh thực tế | **DONE (verified)** |
| P1 — Temporal Memory + nhận diện trạng thái | Quyết định ổn định qua nhiều frame | NEXT — design §2 |
| P2 — di chuyển, giữ bóng, chuyền cơ bản | Hành động phù hợp tình huống | kb4 xử lý spam trước; P1 mở đường |
| P3 — chọc khe, rê bóng, sút | Tạo được chuỗi tấn công | sau P2 |
| P4 — phòng ngự, đọc radar, dự đoán | Phòng thủ + chọn vị trí hợp lý | radar.py sẵn để tái sử dụng |
| P5 — Human Correction + tự cải thiện | Model mới vượt champion khi kiểm thử | loop đã có watcher + spam guard; §3 |

## 2. P1 — Temporal Memory (GRU) — design

- **Thay stack-3-as-channels bằng recurrence thật**: ResNet-18 backbone (giữ nguyên) → feature 512-d → **GRU (hidden 256, seq 8, stride 1)** → heads (giữ nguyên).
- **Tận dụng checkpoint cũ** (directive Sếp #4): backbone + heads warm-start từ checkpoint hiện có; GRU khởi tạo mới.
- **Data**: npz hiện có `files[]` (frame paths theo thứ tự) → window 8 frame liên tiếp trong cùng session. **Không cần data mới.**
- Chi phí inference: ResNet-18 mỗi frame (giữ nguyên) + GRU step (~0.1M params) — không ảnh hưởng fps bot.
- **Metrics P1**: (a) decision flip rate giữa frame liên tiếp ↓ ≥30% vs. hiện tại; (b) holdout macro_f1 ≥ champion; (c) spam gate không thoái lui.
- Rủi ro đã tính: DataLoader cần batch sequence (B×T×C); `play_bc_pad.py` cần buffer 8 frame → latency +~0.5s tại 14fps — chấp nhận được, đo thật khi smoke.

## 3. Human Correction + DAgger-style có kiểm soát (directive #7)

- Đã có: watcher tự train khi có session human MỚI (ledger gate); spam guard; không tự promote.
- Bổ sung ở P5: (a) lane "correction" — Sếp takeover giữa trận bot đang chơi (`record_takeover.py` đã có); (b) **frames bot tự chơi KHÔNG BAO GIỜ làm ground truth** — chỉ vào tập nhãn sau HUMAN_VERIFIED; (c) `label_source` enum: OBSERVED / INFERRED / HUMAN_VERIFIED / GROUND_TRUTH_INPUT (từ directive paste 2 §E).

## 4. Opponent Intelligence Recorder — G1 design (paste 2)

- **Nguyên tắc tái sử dụng** (Sếp: không dựng lại cái đã có): `radar.py` (radar obs), `ocr.py` (scoreboard/phase), `score_events.py` (events), capture DXGI hiện có, `episode_finalize.py`/meta. Recorder = **lớp tổng hợp MỚI**, KHÔNG mở capture session thứ hai (tránh xung đột focus).
- **G1 gate**: ghi + replay 1 trận, timestamp đồng bộ, không mất frame đáng kể, không giảm fps bot quá 10%.
- Schema (directive §E): match_id, episode_id, timestamp, team_side, phase, score, match_clock, ball_state, possession_state, player_tracks, radar_observations, observed_action, inferred_intent, outcome, confidence, video_reference, model_version, label_source, dataset_version.
- **Không suy luận nút bấm đối thủ thành ground truth**. Mọi dữ liệu suy luận gắn confidence + model_version + nguồn quan sát.
- Lưu: JSONL (events/tracks) + SQLite metadata + clips trước/sau event; checksum + retention.
- Tuần tự gates: Recorder (G1) → perception đo được (G2) → dataset chống leakage (G3) → learning 3 tầng (G4) → gameplay (G5).

## 5. Kế hoạch Devin job (sequential — GPU là tài nguyên chia sẻ)

1. **Job #3 (ĐANG CHẠY)**: kb4_posfix — pos_weight cap 8.0 + spam guard eval.
2. **Job #4**: P1 GRU temporal memory (design §2) — viết card sau khi kb4 có verdict (kết quả kb4 quyết định pos_weight khởi điểm của GRU round).
3. **Job #5**: Opponent Recorder G1 (design §4).

Mỗi job: card riêng + verify độc lập Hermes + KHÔNG promote khi chưa gameplay test.

## 6. Quyết định đã chốt (không chờ, có ghi nhận)

- **kb2 verdict.json (caveat job #2)**: pitch gate (≥60% pitch_time) không hợp keyboard idle-demo. Quyết định: `episode_finalize` thêm ngoại lệ CÓ GHI NHẬN — `input_source=keyboard` → bỏ pitch gate, verdict VALID với nhãn `keyboard_demo` (không giả mạo số liệu, chỉ chỉnh gate cho đúng loại dữ liệu). Thời điểm implement: gộp vào job #4 hoặc job #5 (không phá single-variable của kb4).
- **Promote policy**: kb4 PASS offline → gameplay lane test riêng (không đụng lane 8) → phase/gates analysis → promote chỉ khi hành vi thật tốt hơn champion. Không bao giờ promote chỉ theo offline gate.


## 7. REA Decision (directive 2026-11-01 05:44)

**KHÔNG tích hợp REA vào workflow chính.** Chỉ cân nhắc như công cụ nghiên cứu phụ trên phần mềm mô phỏng có quyền phân tích. Lý do (khớp phân tích của Sếp): REA mạnh về RE native nhưng không có bằng chứng trích xuất được AI mạnh nhất từ binary FC Online; capture process không hỗ trợ Windows native; không vượt anti-cheat. REA tools giữ nguyên trong Hermes nhưng không card nào dùng cho FC Online.

## 8. Google Research Football (P2 — sau khi P0/P1 ổn)

Tham khảo cho RL experiments, KHÔNG chuyển model trực tiếp sang FC Online (domain khác). Dùng để thử nghiệm chiến thuật/RL trên môi trường mở khi FC Online policy đã đạt P1-P2 gates. Đánh giá lại sau kb5.

