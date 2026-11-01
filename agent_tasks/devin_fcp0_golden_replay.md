# FC-P0 — Golden Replay + Tách play_bc_pad.main (Functional Core / Imperative Shell)

**Priority: P0 · Không cần game · Dùng dữ liệu s3dc1 có sẵn · KHÔNG train · KHÔNG đụng actuator_test.py**

## 1. Bối cảnh
- play_bc_pad.py main() 414 dòng monolith: capture (DXGI) + radar OCR + policy + DefenseController +
  phase skipper + pad send + record (mp4/jsonl) — khó test; mỗi sửa phải chạy trận thật.
- Mục tiêu: tách Functional Core (thuần: state → action) khỏi Imperative Shell (I/O) để golden-replay được.
- Dữ liệu offline có sẵn: out/fc/pad_run_s3_dc1/ — episode.jsonl (pad stream), radar.jsonl (radar rows),
  dc_log.jsonl (DC decisions), phases/phase_log.jsonl (skipper presses), mp4. 6404 frames / 951s.
  Lane kb2v1 cũng có episode.jsonl (không radar).

## 2. Việc cần làm (TDD — test RED trước, code sau)
1. Đọc kỹ play_bc_pad.py + defense_controller.py + radar.py → vẽ ranh giới Core/Shell (ghi vào audit).
2. **DC golden replay (offline)**: tái tạo dc_log.jsonl từ radar.jsonl rows → khớp decision ≥99% frames.
   Đây là golden test đầu tiên cho phần Core DC.
3. **Tách Core**: agent/play_core.py — hàm thuần nhận (radar_state, policy_action, dc_state, skipper_state)
   → pad command (buttons set + stick + min-hold logic). KHÔNG import I/O (win32, dxcam, cv2 read, file write).
4. **Shell**: play_bc_pad.py giữ I/O + gọi core. CLI giữ tương thích 100% (flags cũ không đổi nghĩa).
5. **Golden replay tổng (offline)**: từ s3dc1 data: radar rows + policy actions suy ra
   (final stream − DC presses − skipper presses) → core phải tái tạo pad stream khớp ≥99% frames.
   Nếu không tái tạo được từ data cũ → ghi rõ thiếu field nào, đề xuất golden-record cần thêm field nào
   (KHÔNG tự chạy game).
6. Unit tests: core purity (no I/O imports), golden write/parse/compare.

## 3. Ràng buộc
- KHÔNG đổi hành vi runtime. Refactor xong phải replay PASS với golden cũ.
- KHÔNG đụng: actuator_test.py, policy weights, lane data, DECISIONS.md.
- KHÔNG chạy game / pad. Offline only.
- TDD: test RED → implement → PASS. py_compile + unittest bắt buộc trong log.
- KHÔNG commit out/ artifacts; commit code + test + agent_logs/golden_replay_audit.md.

## 4. Gates nghiệm thu
| Gate | Tiêu chí |
|---|---|
| G-Test | unittest có số test chạy + py_compile rc=0 |
| G-DC | DC replay khớp ≥99% frames dc_log.jsonl |
| G-Golden | pad stream tái tạo khớp ≥99% frames episode.jsonl (hoặc audit ghi rõ thiếu field nào) |
| G-Int | CLI flags cũ giữ nguyên nghĩa; shell gọi core thuần |
