# FC-P0 — radar.py pick_ball fix: loại static pitch-mark artifact

**Priority: P0 cao nhất · Offline validation · KHÔNG scaffold · KHÔNG chạy live · KHÔNG đụng actuator_test.py / play_bc_pad.py / defense_controller.py / policy weights**

## 1. Bối cảnh
- **Bug xác nhận 2 datasets độc lập** (D-31 + D-32):
  1. T1-r2 crops: ball candidate `(0.4742, 0.1162)` bit-identical 20/45 crops ~4 phút, area 5-7,
     rgb ~143,160,130 (grey pitch mark, top-centre).
  2. s3dc1 radar.jsonl (6404 frames): top repeated coords `(0.085, 0.6651)` ×1067,
     `(0.1806, 0.5424)` ×823, `(0.4742, 0.107)` ×388 — cùng loại static pitch-mark.
  3. T1-r2 live records: 40/80 = 50% trials dùng fake ball — defense gate tính dist sai.
- **Root cause:** `pick_ball` (phase_button_stats.py, được port vào radar.py) chọn
  "smallest bright 'own' blob" — chấm pitch-mark xám sáng thỏa điều kiện (area 6-7,
  min(rgb) ≥ 95) và thắng vì NHỎ hơn bóng thật (area ~8-12).
- **Hệ quả:** DefenseController gate `dist(marker, ball) > 0.15`, lane-8 bot eval,
  DefenseController V1 shadow test, G1 recorder đều dùng tọa độ bóng sai.

## 2. Việc cần làm (TDD — test RED trước, code sau)
1. **RED tests trước**: viết unit tests cho pick_ball với 2 datasets làm fixture:
   - fixture A (T1-r2 artifact): blobs chứa chấm pitch-mark (area 5-7, rgb ~143,160,130,
     coords ~(0.474, 0.116)) + bóng thật (area 8-12, trắng sáng, coords khác) →
     pick_ball PHẢI trả bóng thật.
   - fixture B (s3dc1 pattern): chuỗi blobs qua 3+ frames liên tiếp, chấm artifact
     đứng im bit-identical trong khi bóng di chuyển → temporal filter PHẢI loại artifact.
2. **Thiết kế heuristic mới** (thứ tự ưu tiên đề xuất, Devin có thể điều chỉnh nếu có lý do):
   - **Temporal stability check**: blob đứng im bit-identical (x, y same 4 decimals) qua
     ≥3 radar frames liên tiếp với thời gian ≥1s → LOẠI (không phải bóng — bóng luôn di chuyển
     hoặc đổi ownership). Cần context của frame trước → pick_ball cần API nhận history.
   - **Size floor**: loại blob area < 8 (artifact đã thấy area 5-7).
   - **Brightness range**: bóng trắng sáng (min(rgb) cao hơn pitch-mark ~143,160,130).
   - **Prior position tracking**: nếu có vị trí bóng frame trước, ưu tiên blob gần đó
     (bóng không teleport, trừ goal kick / replay cut — dùng threshold di chuyển).
3. **Implement** trong radar.py (hoặc module mới nếu cần API history — giữ backward compat).
4. **Offline validation** trên cả 2 datasets:
   - s3dc1 radar.jsonl 6404 frames: replay pick_ball mới qua sequence → báo tỷ lệ static
     stretches còn lại (target: <2% frames; trước đó 15%).
   - T1-r2 records (nếu có raw radar rows) hoặc re-extract từ PNG evidence.
5. **KHÔNG đụng** caller (phase_button_stats.py, DefenseController, actuator_test.py) —
   chỉ sửa radar.py (hoặc module pick_ball) + unit tests. Ghi caller-compat notes vào
   DECISIONS.md nếu API đổi.

## 3. CẤM TUYỆT ĐỐI (máy Sếp, non-interactive — tool call bị reject = cycle chết)
- KHÔNG scaffold toolchain: `.devin/toolchain-setup.json` (2026-10-21) đã chốt skip —
  KHÔNG viết pyproject.toml, KHÔNG `uv sync` / `uv pip install`, KHÔNG `devin update`,
  KHÔNG cài bất cứ gì. Venv uv-managed đã sẵn sàng.
- KHÔNG tool call cần confirmation. Nếu 1 tool call bị reject → DỪNG ngay, ghi vào log.
- KHÔNG đụng ngoài workspace. KHÔNG chạy game / pad / live run. Offline only.
- KHÔNG đụng: actuator_test.py, defense_controller.py, play_bc_pad.py, policy weights,
  lane data, kb_elevated_probe.py, hook_selftest.py.
- TDD: test RED → implement → PASS. py_compile + unittest bắt buộc trong log.
- Môi trường: ./.venv, env -u PYTHONPATH -u PYTHONHOME.

## 4. Gates nghiệm thu (Hermes verify độc lập)
| Gate | Tiêu chí |
|---|---|
| G-Test | unittest trong log có số test chạy + py_compile rc=0 |
| G-Int | git diff actuator_test.py defense_controller.py play_bc_pad.py = rỗng |
| G-Artifact | s3dc1 replay: static stretches < 2% frames (trước: 15%) |
| G-Ball | fixture A/B: pick_ball trả đúng bóng thật trong unit tests |
| G-Coverage | unit tests cho temporal filter + size floor + brightness đều PASS |
