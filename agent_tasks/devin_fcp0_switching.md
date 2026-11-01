# FC-P0 — Verify Player Switching (ViGEm LB → game response)

**Priority: P0 CRITICAL · Verification-only · KHÔNG train · KHÔNG promote**

## 1. Bối cảnh (VERIFIED 01/11/2026)

### Mapping chính thức từ ảnh cài đặt game (Sếp xác nhận)
- Chế độ: Tay cầm Xbox 360 · Phòng thủ tự chỉnh (custom)
- **Tab CÔNG (attack):** A(SOUTH)=chuyền ngắn/đánh đầu · B(EAST)=sút/vô lê/đánh đầu · X(WEST)=chuyền bổng/tạt/đánh đầu · Y(NORTH)=chọc khe · **LB=sử dụng kỹ thuật** · LT=che bóng/skill · RB=sút xoáy · RT=chạy nhanh/đổi người đá phạt · LS=di chuyển
- **Tab THỦ (defense):** **LB=ĐỔI CẦU THỦ** · A=áp sát · B=tắc bóng · X=xoạc bóng nằm (rủi ro phạm lỗi) · **Y=GỌI THỦ MÔN** · RB=yêu cầu hỗ trợ phòng ngự · RT=chạy nhanh · LT=kèm người thấp · LS=di chuyển

⇒ ViGEm X360 `LEFT_SHOULDER` = LB = nút ĐỔI CẦU THỦ đúng khi phòng ngự. **KHÔNG cần đổi mapping sang phím Q, KHÔNG sửa cài đặt game.**

### Hiện trạng
- Model LB head = 0 (LB=0 toàn bộ 30k+ frames human demo) → bot không tự đổi cầu thủ.
- DefenseController V1 (rule-based, radar geometry) đã live trong run `out/fc/pad_run_s3_dc1` (VALID, pitch 1.0, 6,404 frames, **268 frames có LEFT_SHOULDER**, 65+ switch decisions, cooldown 1.2s + cap 25/min hoạt động đúng).
- **CHƯA chứng minh game thực thi LB**: 72 marker-teleports, chỉ 29/72 gần LB press (≈ random). Cần test 3 tầng tách bạch.
- SOUTH spam phải đo THEO PHASE (Công=chuyền ngắn, Thủ=áp sát — 2 ngữ nghĩa khác nhau, không dùng chung ngưỡng).

## 2. Nhiệm vụ

### T1 — `agent/actuator_test.py` (P0, gate chính)
Harness gửi LB có kiểm soát qua ViGEm **khi KHÔNG có bot nào đang chạy** (kiểm tra trước khi start: không process play_bc_pad/auto_train bot loop; nếu có → thoát với báo cáo, không kill gì cả).

- **Chờ trận hợp lệ**: poll radar (dùng `agent/radar.py` — `extract(frame, box=RADAR_BOX)`, marker+ball hợp lệ) tới khi có trận thật; `--wait-match 600` (giây); nếu hết giờ chưa có trận → báo cáo + thoát. **KHÔNG tự navigate menu game.**
- **30 lần LB press**: 10× hold 200ms, 10× 300ms, 10× 500ms; cách nhau ≥3s; mỗi lần ghi:
  - L1 command_issued (timestamp, hold_ms)
  - L2 vigem_submitted (client call OK/không)
  - L3 game_response: marker position trước (−1s) và sau (+1s, +2s) từ radar + **save 2 PNG crop radar** (trước/sau) vào report dir
- **Control group: 15 tình huống quan sát KHÔNG bấm** (cùng khoảng cách thời gian, không press) → đo auto-switch nền.
- Kết quả: `out/fc/actuator_test_<ts>/report.json` + `report.md` (tỷ lệ response theo hold_ms, control rate, kết luận tầng nào đứt nếu FAIL).
- Capture frame: tái dùng `DxgiCapture` có sẵn trong repo (không thêm dependency mới).

### T2 — `agent/phase_button_stats.py` (P1, analytics-only)
- Từ episode.jsonl + radar.jsonl + phase_log của `pad_run_s3_dc1` (và `pad_run_kb2v1_8` nếu có radar — không có thì bỏ qua run đó, ghi rõ):
  - Infer phase CÔNG/THỦ từ radar geometry (ball phía nào so với own-box / chiều công thủ — heuristic, ghi rõ giả định)
  - Bảng: SOUTH/EAST/RT rate theo phase (frames pressed / tổng frames phase)
  - Đề xuất ngưỡng spam theo phase (số liệu, KHÔNG hardcode vào controller)
- Output: `out/fc/analysis/phase_button_stats_<ts>.md`

### T3 — Đề xuất tuning DefenseController (chỉ SAU khi T1 có kết quả)
- T1 PASS (≥95% response trong tình huống có thể đổi): đề xuất hold_ms tốt nhất theo số liệu (trong 200/300/500), cập nhật config DefenseController qua **flag mới** (không đổi behavior mặc định).
- T1 FAIL: **DỪNG — không sửa gì thêm**; báo cáo phân tích tầng đứt (L1/L2/L3) + marker PNG evidence.

## 3. Ràng buộc bắt buộc
- **KHÔNG đụng** watcher auto_train (PID 12416) · **KHÔNG** start/kill bot play · **KHÔNG** restart app/game · **KHÔNG** đụng champion `out/fc/bc/policy_s3.pt` hay bất kỳ file trong `out/fc/bc/`.
- KHÔNG sửa OFF-path của `play_bc_pad.py` (mọi thay đổi phải flag-gated, mặc định OFF giữ nguyên byte-for-byte behavior).
- KHÔNG scaffold `.devin/**` · KHÔNG sửa `agent/DECISIONS.md` · KHÔNG train · KHÔNG promote · KHÔNG đổi ngưỡng spam.
- Unit test thuần stdlib (pattern `agent/defense_dc_test.py` — `_lines` hook, không cần Windows/cv2): test logic phân tích L3 marker-jump + phase stats trên dữ liệu synthetic. Mọi file `.py` phải `py_compile` sạch.
- `.ps1` (nếu có) thuần ASCII.
- venv: `E:/NitroGen-main/.venv/Scripts/python.exe` · env-sạch: `env -u PYTHONPATH -u PYTHONHOME PYTHONIOENCODING=utf-8`.
- Game có thể đang mở ở màn settings/menu — **KHÔNG navigate, chỉ chờ trận hoặc thoát có báo cáo.**

## 4. Gates nghiệm thu (Hermes verify độc lập)
| Gate | Tiêu chí |
|---|---|
| G-T1 | report.json đủ 30 LB + 15 control records; mỗi record có L1+L2+L3; PNG trước/sau tồn tại; kết luận theo số |
| G-T2 | Bảng phase-stats từ ≥1 run có radar; heuristic phase ghi rõ giả định |
| G-Test | Unit tests PASS (số lượng + tên in ra log) · py_compile rc=0 |
| G-Int | OFF-path play_bc_pad không đổi (diff chỉ thêm code mới/flag) |

**Không được tự đánh PASS khi thiếu bằng chứng — báo FAIL/PAUSED kèm evidence.**
