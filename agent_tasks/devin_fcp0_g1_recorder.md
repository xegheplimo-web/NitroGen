# FC-P1 G1 — Opponent Intelligence Recorder (schema + sync + missing-flag)

**Priority: P1 9/10 · Offline validation trên s3dc1 · KHÔNG scaffold · KHÔNG chạy live trong cycle này (Hermes orchestrate sau) · KHÔNG đụng actuator_test.py / play_bc_pad.py / policy weights**

## 1. Bối cảnh
- Roadmap v2 Bước 4 (P1 9/10): Opponent Intelligence G1-G5. G1 = Recorder — nền móng cho G2/G3/G4.
- **G1 gate (roadmap):** schema PASS · monotonic timestamps · missing-flag 100%.
- Dữ liệu prototype có sẵn: `out/fc/pad_run_s3_dc1/` — episode.jsonl (pad stream),
  radar.jsonl (radar rows), dc_log.jsonl (DC decisions), phases/phase_log.jsonl, mp4. 6404 frames.
- Radar có 2 chiều sân (house/away) — chiều sân đang được heuristic từ phase_button_stats.py
  (keeper blob pinned gần goal mouth). G2 sẽ hiệu chỉnh chiều sân; G1 chỉ ghi.

## 2. Việc cần làm (TDD — test RED trước, code sau)
1. **Inspect radar.py** hiện tại: extract được gì (ball, own marker, opponent blobs?). Ghi audit.
2. **Thiết kế schema `opponent_intel.jsonl`** (per-frame):
   `{t, frame_idx, radar_blobs:[{x,y,class}], ball:{x,y}|null, own_marker:{x,y}|null,
     missing:{radar:bool, ball:bool, marker:bool}, run_dir, mono_ts_ns}`.
   Mỗi frame PHẢI có đủ các field (missing-flag cho phần không đo được).
3. **agent/opponent_recorder.py**: đọc episode.jsonl + radar.jsonl của 1 run dir → sync
   timestamps (monotonic, match theo frame_idx hoặc t gần nhất) → ghi opponent_intel.jsonl.
4. **Offline validation trên s3dc1**: chạy trên out/fc/pad_run_s3_dc1 → report: số frame,
   số frame có radar, số missing per category, mono timestamps PASS/FAIL.
5. **Live hook**: CLI flag cho play_bc_pad (hoặc module độc lập) để bật recorder khi bot chơi —
   NHƯNG không chạy live trong cycle này.
6. Unit tests cho schema validation + sync + missing-flag logic.

## 3. Ràng buộc
- KHÔNG scaffold toolchain (`.devin/toolchain-setup.json` 2026-10-21 đã chốt skip — giữ nguyên).
- KHÔNG `uv sync` / `uv pip install` / `devin update` / viết pyproject.toml.
- KHÔNG chạy game / pad / live run. Offline only.
- KHÔNG đụng: actuator_test.py, defense_controller.py, play_bc_pad.py, policy weights, lane data.
- TDD: test RED → implement → PASS. py_compile + unittest bắt buộc trong log.
- Môi trường: ./.venv, env -u PYTHONPATH -u PYTHONHOME.

## 4. Gates nghiệm thu (Hermes verify độc lập)
| Gate | Tiêu chí |
|---|---|
| G-Test | unittest trong log có số test chạy + py_compile rc=0 |
| G-Int | git diff actuator_test.py defense_controller.py play_bc_pad.py = rỗng |
| G-Schema | opponent_intel.jsonl từ s3dc1: 100% frame có đủ field, missing-flag đúng |
| G-Mono | timestamps trong opponent_intel.jsonl monotonic non-decreasing |
| G-Coverage | unit tests cho schema + sync + missing-flag đều PASS |
