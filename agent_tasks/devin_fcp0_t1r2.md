# FC-P0 T1-r2 — Defense-conditioned LB actuator retest (+ audit FAIL_L3)

**Priority: P0 · Verification-only · KHÔNG train · KHÔNG promote · KHÔNG chạy live trong cycle này (Hermes orchestrate sau khi code PASS)**

## 1. Bối cảnh — T1 đã chạy live, kết quả FAIL_L3 (VERIFIED)
- Harness: agent/actuator_test.py (job trước của bạn) chạy live 14:35:04→14:40:57 trong trận thật
  (meta: holds 200,300,500 × 10 reps, 15 controls, spacing 3.0s, --wait-match 600).
- **Verdict: FAIL_L3.** press 30 → L1 30/30, L2 30/30, L3 responded 4/30 (13.3%); control 15 → responded 2/15 (13.3%).
  Press rate == control rate ⇒ **KHÔNG có bằng chứng nhân quả LB→switch** ở mức toàn cục.
- L1/L2 PASS 100% ⇒ lệnh phát + ViGEm submit OK. Vỡ ở L3 (game response) hoặc METRIC (đo sai).
- Press-responded: t10 (+0.3027, đã xác nhận trực quan = switch thật), t38 (+0.2683), t40 (+0.2937), t41 (+0.3089).
  Control-responded: t6 (+0.26), t33 (+0.2587) ⇒ nền auto-switch của game ~13% (3s window).
- Evidence: out/fc/actuator_test_20261101_143504/ (report.json/md, 90 PNG pair). Người dùng CÓ Ở máy
  trong lúc test ⇒ keyboard contamination chưa loại trừ được.
- Mapping đã xác nhận từ ảnh cài đặt game (tab Thủ, Phòng thủ tự chỉnh): **LB = "Đổi cầu thủ"** — mapping đúng.
- SOUTH/EAST chạm game rõ ràng (bot pass/sút OK suốt nhiều trận) ⇒ không phải device-level cho các nút đó.

## 2. Giả thuyết cần phân loại
(a) press rơi vào ATTACK/menu (LB ≠ switch theo mapping tab Thủ) — phase-blind là lỗ hổng thiết kế chính
(b) keyboard contamination (user bấm phím trong cửa sổ test)
(c) radar flicker (p99 consecutive displacement 0.70; median-of-window đã dùng)
(d) game cần LB kèm hướng stick
(e) device-level cho shoulder buttons riêng (SOUTH/EAST OK)

## 2b. CẤM TUYỆT ĐỐI (máy Sếp, non-interactive — tool call bị reject = cycle chết)
- KHÔNG scaffold toolchain: KHÔNG sửa pyproject.toml, KHÔNG tạo .devin/* mới, KHÔNG `devin update`,
  KHÔNG `uv sync` / `uv pip install`, KHÔNG cài bất cứ gì. `.devin/toolchain-setup.json` (2026-10-21)
  đã chốt: skip scaffold để bảo vệ pinned ML deps (transformers<5) — giữ nguyên quyết định đó.
- KHÔNG đụng ngoài workspace. KHÔNG tool call cần confirmation — nếu 1 tool call bị reject, DỪNG
  ngay và ghi vào log, đừng tiếp tục.
- Chỉ dùng: đọc/ghi file trong repo + chạy lệnh ./.venv/Scripts/python.exe + git trong repo.

## 3. Việc cần làm (TDD — test RED trước, code sau)
**0. TRẠNG THÁI HIỆN TẠI (session 2 — session 1 đã xong phần audit):**
- `agent_logs/t1_fail_l3_audit.md` ĐÃ TỒN TẠI + ĐÃ COMMIT (0436ccf) — ĐỌNG, KHÔNG viết lại.
- Kết luận audit: 6/6 responded là real cursor rebinds; pick_ball lock static pitch-mark artifacts
  (0.4742, 0.1162 bit-identical 20/45 crops + (0.4742, 0.107) ×388 trong s3dc1 radar.jsonl);
  hypothesis (a) REFUTED (0/45 ATTACK); ~10/45 frozen radar scenes; recommendation
  `--condition defense --alt-button RB` + kb monitor.
- Session 1 dừng TRƯỚC khi viết code. Nhiệm vụ session 2: CHỈ code phase — bắt đầu từ RED tests.

1. **T1-r2 code (từ đây):**
2. **--condition defense** (flag mới): trước mỗi press trial, đọc radar window hiện tại; chỉ press khi
   ball ở nửa sân nhà + dist(marker, ball) > 0.15 (heuristic own-goal đã có trong phase_button_stats.py).
   Chờ tối đa 10s/trial cho context; quá hạn → skip trial (ghi skip_reason). Ghi defense_context vào record.
3. **Keyboard contamination monitor**: thread GetAsyncKeyState ~30Hz → kb_log.jsonl (ts, vk).
   Trial có phím trong [t_cmd−1s, t_cmd+3s] → contaminated=true; loại khỏi rate, vẫn báo cáo.
4. **--alt-button RB** (5 trials cùng run): RB qua cùng L3 evaluate, tách riêng trong report.
   RB responded > LB press rate ⇒ mapping khác UI; cả hai == control ⇒ nghi (e).
5. **KHÔNG chạy live.** Live run do Hermes orchestrate sau khi code PASS (cần watcher stop + match thật).

## 4. Ràng buộc
- KHÔNG đụng: play_bc_pad.py, defense_controller.py, radar.py, policy weights, lane data, DECISIONS.md.
- File đụng: agent/actuator_test.py + actuator_test_test.py (+ test mới cho audit nếu cần).
- TDD: test RED trước → implement → PASS. py_compile + unittest bắt buộc trong log.
- Môi trường: ./.venv, env -u PYTHONPATH -u PYTHONHOME.
- Gate process cũ giữ nguyên: BLOCKED → rc=3, không kill gì.
- KHÔNG commit out/ artifacts (để nguyên trên disk); commit code + test + agent_logs/t1_fail_l3_audit.md.

## 5. Gates nghiệm thu (Hermes verify độc lập)
| Gate | Tiêu chí |
|---|---|
| G-Test | unittest trong log có số test chạy + py_compile rc=0 |
| G-Int | git diff play_bc_pad.py defense_controller.py radar.py = rỗng |
| G-Audit | t1_fail_l3_audit.md tồn tại, phân loại 6 records + trả lời giả thuyết (a) bằng số |
| G-T1r2 | report mới (khi live): record có defense_context + contaminated + button; press/control/RB tách bạch; contaminated loại khỏi rate |
