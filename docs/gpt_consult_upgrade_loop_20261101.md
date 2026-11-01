# GPT Consult — Continuous Upgrade Review / T-105+T-107+T-108 (2026-11-01)

Verdict: GO cho Continuous Evaluation Loop; chưa GO cho auto-train/promotion. Nút thắt = match availability + telemetry chất lượng.

1. Pipeline mỗi round: ROUND_END -> seal episode.jsonl -> parse metrics -> G1 (schema, timestamp monotonic, radar coverage, match duration, frame gaps, pad ownership, record completeness) -> G2 (IN_MATCH-only performance) -> so sánh >=3 valid rounds -> Evidence backlog -> Devin candidate -> review -> Sếp duyệt s4 promotion.
   Watcher 'none new' = NO_NEW_HUMAN_DATA; không dùng bot self-play làm ground truth (D-44 minh có sẵn).

2. Match-level metrics: match_availability; score_differential (scoreboard confidence); possession_share (CHỈ khi team-possession xác định được — không suy từ vị trí bóng); defensive_recovery (giành bóng trong 5s / số lần mất possession); switch_success_proxy (tracker-confirmed / evaluable presses — KHÔNG gọi là switch_success tuyệt đối vì auto-switch chưa loại được); switch_latency_p50; radar_coverage; stuck_action_ratio. Thêm histogram thời lượng giữ phím cho SOUTH×604/EAST×211 (không chỉ đếm frame).

3. T-105 stage signals: MENU = radar rỗng + UI cue menu; MATCH_SETUP = stage text đã kiểm chứng; MATCHMAKING = tín hiệu đang tìm (KHÔNG suy từ radar rỗng); LOADING; IN_MATCH = ball+marker ổn định nhiều frame; MATCH_END = overlay + ngữ cảnh.
   Candidate text: 'tim tran','dang tim','san sang','bat dau','tiep tuc','ket qua','choi lai' — chỉ vào production allowlist sau khi verify text UI thật. 'bo qua','het hiep','doi hinh' là transient overlays, không dùng làm state anchor.
   Safety: multi-signal + hysteresis + focus check + timeout; UNKNOWN → không input; B chỉ bấm khi state+effect đã verify; START vẫn OWNER_APPROVAL_REQUIRED.

4. No-match auto-park GO: PARKED_NO_MATCH; không gửi gameplay actions; log: reason, last_in_match_at, last_valid_radar_at, consecutive_no_match_rounds, phase_history, phase_confidence, last_ui_cues, focus_status, pad_owner_count, last_action, recovery_attempts, episode_paths. Snapshot UI + checksum lúc parking; notify Sếp MỘT lần khi chuyển state; resume chỉ khi FSM thấy IN_MATCH hợp lệ hoặc lệnh owner; không tự vượt màn hình cần START.

5. Roadmap ưu tiên duy nhất: P0 T-105 (stage confidence + safety regression) -> P0 T-107 Episode Metrics & Round Evaluator (không train, không champion) -> P0 T-108 No-Match Auto-Park.
Chốt: không tăng model complexity; controller đáng tin cậy + môi trường tái lập + metrics phân biệt nguyên nhân trước khi mở rộng skill-library.