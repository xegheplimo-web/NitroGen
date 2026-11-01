# Roadmap — Hybrid Football AIstack (thu nhận đề xuất Sếp, 2026-11-01)

Nguồn: đề xuất của Sếp (file paste composer 15:18). Toàn bộ ràng buộc gốc giữ nguyên:
D-44 (T-104 đủ 45 trials đúng thiết kế; không mở rộng), không dùng RL, frame bot tự chơi
không là ground truth, T-103 DECODE_BLOCKED (MP4 rights unverified), IDM chỉ học từ JSONL
hợp lệ của repo, holdout/eval không cho train, promotion/декoding chỉ theo phê duyệt Sếp.

## Stack chính đã chốt đề xuất (adopt): Temporal GRU-BC + Hierarchical Tactical Controller
+ Predictive Interception + Human Correction. ACT/GNN = nâng cấp CÓ ĐIỀU KIỆN (research),
không đầu tư ngay.

## Model layer (sau khi T-104 đủ 45 trials + L3 ổn định)
- Giữ nguyên visual encoder hiện có (đã自行 好 được verify); thêm temporal GRU NHỎ cùng 6
  trạng thái: radar, active player, ball velocity, possession, action history (+confidence).
  Chỉ nâng lên Transformer nếu benchmark chứng minh cải thiện.

## Skill theo thứ tự value/dependency (10 kỹ năng từ đề xuất, giữ nguyên priority)
1 Chuyên transform switch thông minh (P0) 2 Dự đoán cắt bóng (P0) 3 Kèm người/giữ vị trí (P0)
4 Pressing có kiểm soát (P1) 5 Chuyền theo góc (P1) 6 Rê bóng/thoát pressing (P1)
7 Sút + chọn góc (P1) 8 Phối hợp 1-2/chọc khe (P2) 9 Chuyển trạng thái tấn công/phòng (P2)
10 Đọc thói quen đối thủ (P2)

## Map task-id Sếp-đề xuất ↔ task-id NitroGen đang dùng
Đề xuất của Sếp dùng con số trùng với id ở TASKS.json hiện có (T-105/106 đã làm; T-107/T-108
đã dùng cho infra-điều phối), nên map mới như sau (giữ thứ tự và priority của đề xuất):

| Đề xuất gốc Sếp | NitroGen id | | Nội dung | Đích |
|---|---|---|---|---|
| T-105 match supply | T-105 | ✅ đã đang làm | FSM | |
| T-106 slow-switch tracker | T-106 | ✅ done | merge a37f84b | |
| T-107 clean demo dataset + label QA | **T-109** | queued | sau khi L3 ổn định | candidate |
| T-108 temporal GRU-BC baseline | **T-110** | queued | candidate OFFLINE | eval độc lập |
| T-109 smart player selection + interception | **T-113** | queued | kỹ năng trọng điểm | |
| T-110 human correction data loop | **T-114** | queued | sau baseline | |
| T-111 tactical passing + defensive positioning | **T-115** | queued | mở rộng | |
| T-112 Action Chunking (ACT) | **T-116** | HOLD | chỉ khi temporal BC chưa đủ | |
| T-113 opponent behavior modeling | **T-117** | queued | sau khi tracking ổn định | |
| T-114 match-level eval + skill regression | **T-118** | gate-CUỐI | | |

T-107 (Episode Metrics & Round Evaluator) và T-108 (No-Match Auto-Park) — các TASK INFRA
THEO GPT CONSULT số shortages (không đổi) — vẫn Devin-LANE hiên riêng.

## Điều kiện ontwikkel (theo đề xuất Sếp)
- Điểm trung gian trước khi promotion s4: (a) 40-press 100% KHÔNG đủ chứng minh p_success
  ≥95% với one-sided CI 95% → bộ eval độc lập phê duyệt riêng (đề xuất GPT); (b) 45-trial
  T-104 đủ人流 đánh giá; (c) mỗi observation có full field: episode_id, timestamp đồng bộ,
  frame/radar state, vị trí bóng, active-player confidence, action_sent, hold_duration,
  tracking_quality, outcome, label_source, fail_reason. So dataset theo trận/session,
  không chia frame ngẫu nhiên (tránh leakage temporal).
- Không dùng RL. Không diffusion policy cỡ lớn. Không multi-agent RL. Không video-rights
  unverified. Không tăng resolution/speed (radar 3.4ms, inference 1.5ms — đã verified).
- Tăng năng lực += chuẩn độ chính xác điều khiển + nhãn + bộ nhớ thời gian + phối hợp
  chiến thuật; KHÔNG chỉ tăng tham số.
