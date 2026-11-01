# LANE 8 VERDICT — pad_run_kb2v1_8 (bot_eval, cand_kb2v1.pt)

**Checked:** 2026-11-01 13:50–13:53 · Hermes independent verification · episode_finalize + score_events + phase_log + stdout log

## Kết quả chính thức

| Trường | Giá trị |
|---|---|
| Episode verdict | **VALID** (verdict.json in run dir) |
| pitch_pass (video, 402 sampled) | **1.0** |
| usable_for | `["eval"]` (bot_eval — KHÔNG dùng làm nhãn train) |
| Frames / game span | 39,755 / 6,084.3s (84.5% của budget 7,200s) |
| Effective pitch | **3,299.7s (~55 phút)** |
| FPS / latency | 6.53 fps · lat p50 1.7ms / p95 2.5ms |
| Policy | cand_kb2v1.pt (sha 5632a85530ee9d64) |
| Capture guard | 9,944 checks · 0 dirty · 0 fg_other |
| Phase prompts handled | 133 skips · 3 WAIT_STUCK (anti-spam hoạt động) |
| Focus blips | 41 unfocused→paused→resumed (pause đúng thiết kế) |
| Matches | **~9 trận** (hiep 1 ×9; đối thủ ghi nhận: FC Bayern München) |
| Kết thúc | Wall budget 7,200s hết 13:48:41 → exit sạch, video.mp4 đóng 13:48:43 |

## Gameplay behavior (VERIFIED từ episode.jsonl)

| Metric | Giá trị | Đánh giá |
|---|---|---|
| **SOUTH** | **37,861/39,755 = 95.2% frames** | **SPAM nặng nhất từng đo trên live** (champion holdout 56.8%, true 12.7%) |
| RIGHT_SHOULDER | 27,571 (69.3%) | spam |
| EAST | 22,244 (56.0%) | cao |
| WEST / NORTH | 20 / 15 | gần như không dùng |
| **LEFT_SHOULDER (LB)** | **0 / 39,755** | **KHÔNG đổi cầu thủ trong 9 trận** (xác nhận root cause trên live) |
| Cmd presses (EAST+SOUTH) | 1,268 = 22.2/act-min | proxy heuristic |
| Video motion p50 | 1.61 | thấp — di chuyển nghèo |

## VERDICT CANDIDATE (theo PLAN_CL_V1)

- **OFFLINE**: kb2v1 = CANDIDATE_PASS (macro_f1 +0.0405, acc 0.894) — 09:41.
- **GAMEPLAY (lane 8, bằng chứng độc lập)**: bot ĐÁ ĐƯỢC 9 trận liên tục, không stall (Sếp xác nhận điều khiển thật); NHƯNG spam SOUTH 95.2% + LB 0/39,755 + motion thấp.
- **CHỐT: kb2v1 KHÔNG promote — champion `policy_s3.pt` GIỮ NGUYÊN** (không có bằng chứng cải thiện hành vi; protocol "không thay champion khi chưa có bằng chứng cải thiện").
- Dữ liệu run: usable_for eval; 39,755 frame bot_eval KHÔNG được dùng làm ground truth train.

## Lỗi mới phát hiện (VERIFIED, không sửa — chờ baseline approval)

1. **meta.json chỉ được ghi trong nhánh `--radar-log`** (play_bc_pad.py L227-229) — lane 8 không radar-log → mất metadata config (compensate một phần bằng summary JSON in stdout).
2. **Skipper trap 'goi cau'**: sau trận cuối, màn "gọi cầu thủ" bị bấm A ×23 → rơi vào MENU CLB (player search) → v1 KHÔNG navigate menu (đúng D-029) → ~18.6 phút game-time budget bỏ lỡ; luồng menu→match (P1 trong DECISIONS.md) vẫn CHƯA có.
3. OCR score trong phase_log quá rác — không trích được tỷ số trận (cần HUD vision hoặc schema tốt hơn nếu muốn multi-match stats có score).

## Bước tiếp theo (chờ Sếp quyết)

1. **Nhánh A (gốc rễ)**: record demo gameplay THẬT có bấm Q (LB) — duy nhất dạy được switch cho model.
2. **Nhánh B ( tức thời)**: DefenseController (đã code + 19 tests + shadow 3/3) — cần cửa sổ game nghỉ để live-test SHADOW trước ACTIVE.
3. **VCS**: duyệt commit nhóm 12 modified + 18 untracked.
4. **Menu-nav P1**: upgrade skipper để thoát club menu về match (evidence đã có từ lane 8).
