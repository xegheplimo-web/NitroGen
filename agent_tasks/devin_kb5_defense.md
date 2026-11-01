# JOB #4 — kb5_defense: DefenseController (LB switch + anti-stuck) — thuần rule, KHÔNG ML

## BỐI CẢNH (đã audit, KHÔNG tự khám phá lại)
- Root cause P0: data human KHÔNG có bất kỳ frame nào bấm LEFT_SHOULDER (switch player).
  Verify: replay_kb3_idle01.npz 27,968 frames → LB col = 0; replay_s2run_holdout.npz 2,573 frames → 0;
  11/11 dataset dirs LB_lines=0. Model head LEFT_SHOULDER luôn prob 0 → bot không bao giờ đổi cầu thủ
  → chạy vòng quanh sân khi đối thủ có bóng.
- LB mapping trong play path ĐÚNG: play_bc_pad.py TOKEN_TO_BUTTON có LEFT_SHOULDER → XUSB_GAMEPAD_LEFT_SHOULDER.
  record_pad.py map Q → LEFT_SHOULDER — nhưng người chơi demo không bấm Q.
- radar.py (E:/NitroGen-main/agent/radar.py) HOẠT ĐỘNG TỐT, TÁI SỬ DỤNG:
  extract(frame_rgb, box=RADAR_BOX) → {"ok": bool, "n": int, "blobs": [{"x","y","area","r","g","b","cls"}],
  "own": [...], "opp": [...], "ball": dict|None, "box": [...]}
  - RADAR_BOX = (0.395, 0.795, 0.615, 0.955); toạ độ x=0 trái, x=1 phải; y=0 top, y=1 bottom (fraction).
  - classify_blob_rgb → cls ∈ {"own","opp","marker","other"}; "marker" = cursor '+' vàng = cầu thủ
    đang điều khiển; pick_ball(blobs) → ball candidate {x,y,area,r,g,b} | None.
  - play_bc_pad.py ĐÃ chạy radar mỗi frame khi --radar-log (loop line ~319-410, radar extract ~372-376).
- Data thật để shadow validation (chỉ đọc):
  - out/fc/run_20261101_p0a/radar.jsonl (7,124 rows)
  - out/fc/run_20261101_live/radar.jsonl (2,176 rows)
  - out/fc/ng_run1/radar.jsonl (1,897 rows)
- Lane 8 (PID 3432/2816) đang chơi KHÔNG restart, KHÔNG đụng. Sửa play_bc_pad.py trong khi process
  đang chạy là AN TOÀN (Python giữ code cũ trong memory) — nhưng KHÔNG restart lane 8.
- Devin session kb4_posfix (job #3) đang train song song — KHÔNG sửa agent/train_bc.py,
  KHÔNG đụng agent/eval_checkpoint.py, KHÔNG ghi file out/fc/bc/kb4*.

## TASK

### 1. agent/defense_controller.py — MỚI, THUẦN STDLIB (KHÔNG torch/cv2/numpy)
Class DefenseController: state machine IDLE → DEFEND → STUCK.
Input: decide(blobs, press_history, now_s, gate_on_pitch)
  - blobs: list dict như radar extract trả (chỉ cần cls/x/y).
  - press_history: list [(t: float, buttons: frozenset[str])] — frames gần đây, mới nhất cuối.
  - gate_on_pitch: bool.
Output: dict {"action": "none"|"switch", "reason": str, "state": "IDLE"|"DEFEND"|"STUCK",
              "ball": {x,y}|None, "marker": {x,y}|None, "dist": float|None}

Quy tắc (config dataclass DefenseConfig với default):
  - marker: chọn blob cls=="marker"; nếu nhiều marker → chọn gần ball nhất; không marker →
    action "none", reason "no_marker", state IDLE.
  - ball: dict từ radar res["ball"] đã extract ở caller (controller KHÔNG import radar).
  - dist = Euclid(marker.xy, ball.xy) trong hệ radar fraction.
  - DEFEND trigger: gate_on_pitch AND ball AND marker AND dist > dist_switch(=0.28) AND
    (now_s - last_switch_s) >= cooldown_s(=1.2) AND switch_count_this_minute < max_switch_per_min(=25)
    → action "switch", reason "far_from_ball", state DEFEND.
  - STUCK trigger (anti-chạy-vòng-quanh): gate_on_pitch AND không có button press mới trong
    stuck_silent_s(=6.0) gần đây AND ball AND marker AND dist > stuck_dist(=0.15) → action "switch",
    reason "stuck", state STUCK. Ưu tiên trigger này nếu cả hai cùng thoả.
  - Cooldown/rate-limit: sau mỗi switch cập nhật last_switch_s = now_s, switch_count_this_minute++
    (reset mỗi 60s). Khi bị block → action "none", reason "cooldown" hoặc "rate_limit".
  - gate_on_pitch=False OR radar không ok OR ball=None → action "none", state IDLE (passive).
  - Controller KHÔNG tự bấm gì — chỉ trả decision dict, caller quyết định.

### 2. agent/defense_dc_test.py — unit tests, stdlib unittest (KHÔNG pytest để không cần install)
≥14 test cases với synthetic blobs (schema giống radar.py):
  1.  marker+ball gần nhau (dist<0.28)          → "none" (reason không phải cooldown/rate)
  2.  ball xa marker, cooldown chưa hết         → "none", reason "cooldown"
  3.  ball xa marker, cooldown hết              → "switch", reason "far_from_ball", state DEFEND
  4.  ball=None                                 → "none", state IDLE
  5.  marker=None                               → "none", reason "no_marker"
  6.  2 marker → chọn gần ball nhất
  7.  gate_on_pitch=False                       → "none"
  8.  stuck: press_history rỗng >6s, dist>0.15  → "switch", reason "stuck"
  9.  stuck nhưng dist≤0.15                     → "none"
  10. max_switch_per_min đạt → "none", reason "rate_limit"
  11. cooldown reset sau switch (lần 2 cách <1.2s → block)
  12. state chuyển đúng qua chuỗi frames idle
  13. ball=None nhưng marker có                → "none"
  14. press_history có LEFT_SHOULDER gần đây   → không switch lại ngay (cooldown áp dụng)
Chạy: E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.defense_dc_test -v  (từ E:/NitroGen-main)
Phải ALL PASS. Ghi output vào report.

### 3. Tích hợp agent/play_bc_pad.py — flag --defense-controller (default OFF)
- OFF (mặc định): hành vi Y NGUYÊN như hiện tại. KHÔNG đổi code path khác.
- ON: mỗi frame gate=1: radar extract (nếu chưa có) → controller.decide(...):
  - action=="switch" → thêm "LEFT_SHOULDER" vào pressed frame này (tôn trọng hold dict như button khác)
    + ghi decision vào dc_log.jsonl trong record dir.
  - KHÔNG override stick. KHÔNG đổi gate logic. KHÔNG đổi phase_skipper. KHÔNG suppress button nào (v1).
- press_history: deque giữ (t, frozenset(buttons)) tối đa 200 frames từ pressed mỗi frame.
- Flag config: --dc-dist-switch, --dc-cooldown, --dc-stuck-silent, --dc-stuck-dist, --dc-max-per-min
  (default = DefenseConfig default).

### 4. agent/defense_shadow.py — shadow validation trên radar.jsonl THẬT (chỉ đọc, KHÔNG ghi vào run dirs)
Replay qua DefenseController frame-by-frame cho 3 dirs (run_20261101_p0a, run_20261101_live, ng_run1):
mỗi row radar.jsonl là 1 frame: decide(blobs, press_history, t, gate_on_pitch=True).
  - press_history: để rỗng (radar.jsonl không có buttons) — chỉ đo được trigger DEFEND, không đo STUCK.
  - Output: out/fc/analysis/defense_shadow_kb5.json + defense_shadow_kb5.md với bảng per-dir:
    total frames, radar ok rate, ball present rate, marker present rate, switch count, switch rate
    (switch/phút), stuck count, avg dist at switch, min dist at switch, max switch/min, verdict hợp lý
    (không spam >25/min, không switch cách nhau <1.2s).

### 5. Report agent_logs/kb5_defense.md
Cycle ID kb5_defense, timestamp start/end, files changed (git diff --stat), unit test output
(14 cases PASS), shadow validation bảng, verdict trung thực READY_FOR_LIVE_TEST / NEEDS_WORK,
và dòng rõ ràng: "KHÔNG bật --defense-controller trên lane 8 — chờ Hermes + Sếp duyệt live test."

## ACCEPTANCE CRITERIA (Hermes verify độc lập)
- agent/defense_dc_test.py ≥14 cases ALL PASS (Python E:/NitroGen-main/.venv/Scripts/python.exe).
- agent/defense_controller.py: KHÔNG import torch/cv2/numpy (grep phải rỗng).
- agent/play_bc_pad.py --defense-controller flag: OFF = hành vi y nguyên (verify bằng diff: chỉ thêm
  if-flag-on branches, không đổi TOKEN_TO_BUTTON/gate/skipper/hold logic).
- defense_shadow.py chạy trên 3 radar.jsonl không lỗi; báo cáo có đủ số liệu; không switch cách nhau
  <1.2s; không spam >25/min.
- Report kb5_defense.md có đầy đủ evidence + verdict trung thực.

## CONSTRAINTS
- KHÔNG ghi file trong `.devin/` (ForceAsk). Bỏ qua toolchain-setup hook.
- KHÔNG đụng: lane 8 (PID 3432/2816), watcher (PID 12416), kb4 files (agent/train_bc.py,
  agent/eval_checkpoint.py, out/fc/bc/kb4*, out/fc/bc/cand_kb4*, agent_logs/kb4*),
  champion.json, policy_s3.pt, replay npz, eval_kb3_idle01.json.
- KHÔNG bật DefenseController lên lane 8 thực tế. KHÔNG kill/restart process nào.
- KHÔNG import radar.py từ defense_controller.py (pure rule — radar extract là việc của caller).
- Python duy nhất: E:/NitroGen-main/.venv/Scripts/python.exe (env sạch — bỏ PYTHONPATH/PYTHONHOME).
- Whitelist ghi: agent/defense_controller.py (MỚI), agent/defense_dc_test.py (MỚI),
  agent/defense_shadow.py (MỚI), agent/play_bc_pad.py (chỉ thêm flag + tích hợp — KHÔNG đổi hành vi
  OFF), agent_logs/kb5_defense.md, agent_logs/kb5_defense_devin.log, out/fc/analysis/defense_shadow_kb5.*.
- Mọi file khác = READ-ONLY.

## STOP CONDITIONS
- Unit test fail ≥2 lần cùng lỗi → dừng, ghi BLOCKED trong kb5_defense.md, KHÔNG cố sửa thêm.
- Shadow validation switch rate >25/min hoặc cooldown fail → verdict NEEDS_WORK, KHÔNG bật live.
- lane 8 process chết (PID 3432/2816 không còn) → DỪNG ngay, report khẩn trong kb5_defense.md.
