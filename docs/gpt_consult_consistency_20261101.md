# GPT Consult — Consistency Sweep / Archive Policy (2026-11-01)

Input: policy từ Sếp: "cùng GPT phân tích dự án nhất quán dự án xóa các mục thừa đi tránh lỗi nhầm vv"

Phán quyết: APPROVE Consistency SWEEP — dọn non-destructive, giữ lịch sử và chuẩn hóa ID. Không xóa evidence, không tái sử dụng task ID đã cấp.

1. ARCHIVE: Chuyển AOE_NITROGEN.md, FC_INTELLIGENCE_ROADMAP.md vào docs/archive/, gắn SUPERSEDED và trỏ đến roadmap mới.

2. ARCHIVE: Chuyển gpt_consult_t1r6_fresh45_plan.md vào archive, ghi rõ phần nào đã bị rounds v4 thay thế; giữ nguyên nội dung lịch sử.

3. ARCHIVE: Chuyển gpt_consult_arch_20261101.md vào archive vì mapping T-105–T-110 đã cũ; chỉ chuyển các quyết định còn hiệu lực vào tài liệu chuẩn, không copy toàn bộ.

4. GIỮ ROOT: architecture_audit_20261101.md, gpt_consult_upgrade_loop_20261101.md, roadmap_hybrid_football_ai_20261101.md. Tạo docs/README.md làm index gồm canonical, superseded, historical, evidence, kèm commit SHA và ngày cập nhật.

5. T-102: Đổi queued → blocked, reason=OWNER_HOLD, priority=P1. Không dispatch cho đến khi Sếp mở HOLD.

6. T-103: Đổi in_progress → blocked, reason=RIGHTS_UNVERIFIED, resume_requires=OWNER_RIGHTS_RULING. Provenance 3/3 vẫn COMPLETE, decode tiếp tục BLOCKED.

7. TASKS.json: Giữ làm single source of truth cho task ID/status/dependency. Không thay toàn bộ bằng state-board; tạo state-board tự sinh theo active / todo / blocked / done. Task ID là bất biến, không tái sử dụng.

8. Dashboard: Hiển thị OPEN tasks + 3 DONE gần nhất (T-105/106/107), có bộ lọc lịch sử. RUNNING chỉ khi có process/worker thực và heartbeat còn hạn; in_progress không tự suy ra RUNNING. Heartbeat stale → STALLED/UNKNOWN, không báo thành công giả.

9. G1/G2: Đồng ý score_differential thiếu → G2=NOT_MEASURED, data_completeness=INCOMPLETE, không auto-fail. Tuy nhiên, không được G2 PASS khi metric bắt buộc của phép so sánh chưa đo được.

10. T-109/T-110: Ưu tiên dataset HUMAN mới → QA → GRU-BC candidate. Bot-generated self-play chỉ dùng để phân tích hành vi, phát hiện lỗi và monitoring; không dùng làm action ground truth hay thay thế frozen evaluation.

11. JIT Devin dispatch: Mỗi card phải có task_id, canonical_spec_ref, spec_revision, base_commit, dependencies, acceptance_gates, forbidden_changes, evidence_paths. Dùng roadmap hybrid đã chốt để lấy đặc tả, đối chiếu TASKS.json trước dispatch. ID collision → BLOCK, không tự remap.

12. Evidence/worktrees: Giữ nguyên out/consult/ và lịch sử T-101/104/105/106/107. Chỉ dọn worktree sau khi xác minh merge commit, clean state và evidence đã lưu; archive tài liệu không có nghĩa xóa branch hoặc artifact.

Thứ tự thực hiện

Snapshot → Reconcile IDs → Fix task statuses → Archive docs → Build README index → Generate board → Run consistency tests.

Acceptance gate: không trùng ID, không dangling reference, không mất evidence, không task HOLD/BLOCKED nào được dispatch, không RUNNING giả.

Chốt: Cho Hermes thực hiện cleanup này, sau đó tiếp tục T-108 No-Match Auto-Park; T-104 giữ trạng thái thực theo worker/availability, T-103 và T-102 tiếp tục BLOCKED.
