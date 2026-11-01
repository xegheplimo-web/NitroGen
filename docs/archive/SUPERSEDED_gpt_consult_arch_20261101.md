# GPT Co-analysis — Architecture Review (2026-11-01, conv 6ae73510)
Context: Baseline audit (docs/architecture_audit_20261101.md) gửi GPT đồng phân tích.

NitroGen — Architecture Review T-105+ / Continuous Upgrade

Phán quyết: Ưu tiên ổn định match supply và khả năng quan sát L3 trước khi refactor lớn hoặc train thêm. Với radar 3.4ms và inference 1.5ms, chưa có bằng chứng cần tối ưu tốc độ.

1. Pre-refactor audit — Bắt buộc trước mọi thay đổi lớn

Áp dụng SPR Gate (Structural, Protocol & Risk Review): snapshot commit, CRG, test baseline, coverage, entrypoints thực tế, runtime ownership và golden traces r5/r6.

Viết tools/audit_architecture.py dùng AST + import graph + entrypoint reachability, kết hợp rg để tìm duplicate logic, circular dependencies, shared mutable state, side effects và dependency cycles.

Với seam agent-pad ↔ nitrogen-key (17 edges), truy vết vòng đời VX360Gamepad: create → claim → reset → send → release → shutdown; chứng minh một thời điểm chỉ có một actuator owner.

Không xóa 33 dead symbols chỉ dựa trên CLI analysis vì TorchScript, ctypes và dynamic callbacks có thể tạo false positive; yêu cầu runtime evidence trước khi cleanup.

Refactor actuator_test.py 1.217 dòng theo thứ tự extract data contracts → metrics/tracker → orchestration, giữ nguyên hành vi và chạy regression sau từng bước; không refactor giữa một campaign 45 trials.

2. T-106 — Slow-switch tracker

Thiết kế ring buffer lưu radar observations 3.5 giây trước và 3.5 giây sau keydown (~53 mẫu mỗi phía ở 15Hz), với monotonic timestamp, player marker identity, vị trí chuẩn hóa, tracking confidence và event keydown/keyup.

Tính net_displacement, cumulative_displacement = Σ||pᵢ − pᵢ₋₁||, max_jump, marker_id_change, first_change_latency_ms và post_stability_ms; cumulative displacement chỉ là tín hiệu phụ, không tự chứng minh switch.

Mở rộng JSONL bằng tracker_version, pre_window, post_window, samples_observed, gap_ms, switch_candidate, switch_confidence, switch_origin, censored_reason và evaluable.

Nếu radar mất giữa pha thì đánh dấu CENSORED, marker đổi cực gần nhau thì dùng identity/temporal consistency hoặc AMBIGUOUS, còn auto-switch không liên quan LB phải được nhận diện nếu có bằng chứng, nếu không thì giữ UNKNOWN.

Unit tests bắt buộc: no-switch, slow-switch, immediate-switch, marker overlap, radar dropout, out-of-order frames, camera movement, game auto-switch, duplicate events và match-end; tracker chỉ diagnostic, không đổi jump_thresh=0.25 hoặc cách tính primary fidelity của T-104.

3. T-105 — Matchmaker an toàn

Xây deterministic FSM cho Open Soccer cục bộ: MENU → MATCH_SETUP → MATCHMAKING → LOADING → IN_MATCH → MATCH_END → RECOVERY, dùng tín hiệu radar kết hợp UI stage, confidence và hysteresis để chống chuyển trạng thái giả.

Action policy dùng allowlist theo trạng thái, chỉ gửi input sau khi xác minh UI state và bảo đảm một controller owner; UNKNOWN, timeout, radar loss hoặc focus loss phải fail-closed.

Không mặc định B là phím an toàn vì có thể Back/Cancel; cần mapping thủ công trong môi trường thử nghiệm trước khi cho phép menu automation.

Nếu bắt buộc LEFT hoặc START để vào trận, trạng thái chuyển thành OWNER_APPROVAL_REQUIRED; không tự mở quyền, không điều khiển FC Online, không can thiệp XIGNCODE3.

Matchmaker cần watchdog, bounded retry, idempotent transitions và audit log; mục tiêu là cấp đủ match cho campaign mà không tạo trận hoặc gửi phím ngoài phạm vi được phê duyệt.

4. Roadmap ưu tiên theo impact / effort

Task

	

Nội dung

	

Impact

	

Effort ước tính

	

Quyết định




T-105

	

Match supply FSM + controller lifecycle preflight

	

Rất cao

	

1–2 ngày

	

P0




T-106

	

Slow-switch tracker + diagnostic traces

	

Rất cao

	

1–2 ngày

	

P0




T-107

	

Split actuator monolith, ownership contract

	

Cao

	

2–3 ngày

	

P1




T-108

	

Test hotspot entrypoints + contract/integration tests

	

Cao

	

2–4 ngày

	

P1




T-109

	

Hardening checkpoint loading + localhost UI

	

Trung bình–cao

	

0.5–1 ngày

	

P1




T-110

	

Legacy-path audit + dead-symbol cleanup

	

Thấp–trung bình

	

1–2 ngày

	

P2

T-105 có ROI vận hành cao nhất vì hai campaign đã dừng ở 11–13/45 records do match availability, nhưng cần chứng minh bằng telemetry trước khi gọi đây là bottleneck duy nhất.

T-106 là ưu tiên kế tiếp vì radar-jump hiện đo được switch rõ rệt ở r5 nhưng chưa phân biệt chắc chắn no-switch, slow-switch và input không đến game.

T-107/T-108 phải khóa behavioral compatibility, tăng coverage tại các entrypoint có degree cao và kiểm tra lỗi ownership/race condition, không chạy refactor lớn chỉ vì CRG có nhiều edges.

T-109 nên ưu tiên bỏ torch.load(weights_only=False) nếu checkpoint format cho phép, hoặc bắt buộc trusted path + integrity verification; UI loopback cần giữ bind 127.0.0.1 và hạn chế thao tác thay đổi trạng thái.

Continuous upgrade loop: Hermes giao từng task cho Devin → chạy tests + regression + CRG diff → lưu evidence → GPT review → owner approval tại các gate → tiếp tục task kế tiếp; nếu T-104 đủ 45 trials mà vẫn không phân biệt được nguyên nhân, kết luận INCONCLUSIVE, không tự mở rộng.

Chốt kỹ thuật: Không tăng model complexity lúc này; muốn NitroGen mạnh hơn phải làm cho controller đáng tin cậy, môi trường thử nghiệm tái lập được và metrics có khả năng phân biệt nguyên nhân lỗi trước khi mở rộng skill-library.
