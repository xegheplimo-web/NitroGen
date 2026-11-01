# kb5_defense — DefenseController (LB switch + anti-stuck), thuần rule, KHÔNG ML

- Cycle: `kb5_defense`
- Start: 2026-11-01 ~12:55 · End: 2026-11-01 13:22
- Python: `E:/NitroGen-main/.venv/Scripts/python.exe` (3.12.14)
- Lane 8 (PID 3432/2816) + watcher (PID 12416): alive lúc start và lúc end — KHÔNG đụng.

## Files changed

```
agent/play_bc_pad.py | 67 +++++++++++++++++++++++++++++++++++++++++++++++++++-
1 file changed, 66 insertions(+), 1 deletion(-)
new: agent/defense_controller.py
new: agent/defense_dc_test.py
new: agent/defense_shadow.py
new: out/fc/analysis/defense_shadow_kb5.json
new: out/fc/analysis/defense_shadow_kb5.md
new: agent_logs/kb5_defense.md, agent_logs/kb5_defense_devin.log
```

## Thiết kế

`DefenseController.decide(blobs, press_history, now_s, gate_on_pitch, ball=None)`
→ `{action, reason, state, ball, marker, dist}`.

- **DEFEND**: marker→ball dist > 0.28 → `switch`/`far_from_ball`/`DEFEND`.
- **STUCK** (ưu tiên): không có button press nào trong `stuck_silent_s=6.0` gần nhất
  AND dist > 0.15 → `switch`/`stuck`/`STUCK`.
- **Cooldown** 1.2 s (tính cả LB press nhìn thấy trong `press_history`) và
  **rate cap** 25/60 s (sliding window, đóng — xem incident bên dưới) áp dụng cho
  mọi switch; bị chặn → `none`/`cooldown`/`rate_limit`.
- gate off / không marker / không ball → `none`, IDLE (passive).
- Nhiều marker → chọn marker gần ball nhất.
- Pure stdlib: `import math, collections.deque, dataclasses`. Không import radar
  (caller truyền `res["blobs"]` + `res["ball"]`). Grep `import torch|cv2|numpy` → rỗng.

Tích hợp `play_bc_pad.py` (`--defense-controller`, default OFF):
- OFF: hành vi y nguyên — `dc=None`, mọi branch đều `if dc is not None`. Thay đổi duy
  nhất trên đường OFF: `radar_extract(frame)` chạy sớm hơn ~30 dòng (cùng điều kiện
  `radar_fp is not None`), kết quả tái dùng cho radar.jsonl — output file giống hệt.
- ON: mỗi frame gate=1 → append `(t, frozenset(pressed))` vào `press_hist` (deque 200)
  → `decide(...)` → `action=="switch"` thì thêm `"LEFT_SHOULDER"` vào `pressed` +
  `hold["LEFT_SHOULDER"] = btn_min_hold-1` (tôn trọng hold như button thường) → log
  vào `<record>/dc_log.jsonl`. Không đụng stick/gate/skipper; không suppress button.

## Unit tests — 19/19 PASS

```
$ ./.venv/Scripts/python.exe -m unittest agent.defense_dc_test -v
Ran 19 tests in 0.001s
OK
```

Coverage: close→none, cooldown block, far→switch/DEFEND, ball=None→IDLE,
no_marker, 2-marker-nearest, gate off, stuck (silent-history + empty-history + band
0.15<d≤0.28), silent-close→none, rate_limit (25/60s), cooldown reset, idle sequence,
marker-no-ball, LB-in-history→cooldown, radar-not-ok, press_history=None, schema.

## Shadow validation — `out/fc/analysis/defense_shadow_kb5.{json,md}`

press_history để rỗng (radar.jsonl không có buttons) → silence luôn đúng, mọi switch
đều report reason `"stuck"` — tách DEFEND/STUCK KHÔNG có nghĩa offline; cái được
validate: geometry, cooldown spacing, rate cap.

| run | frames | radar ok | ball | marker | switches | sw/min | stuck | avg dist@sw | min dist@sw | max sw/min | min gap s | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run_20261101_p0a | 7124 | 86.0% | 78.8% | 67.3% | 279 | 20.94 | 279 | 0.4781 | 0.1515 | 25 | 1.241 | OK |
| run_20261101_live | 2176 | 85.1% | 73.4% | 57.7% | 103 | 5.18 | 103 | 0.4817 | 0.1548 | 25 | 1.206 | OK |
| ng_run1 | 1897 | 79.0% | 39.5% | 0.6% | 2 | 0.07 | 2 | 0.1982 | 0.1844 | 1 | 182.392 | OK |

- Không switch nào cách nhau < 1.2 s (min gap 1.206 s).
- Không spam > 25/min ở bất kỳ cửa sổ 60 s nào.
- ng_run1 schema cũ (blob không có `cls`) → shadow re-classify bằng port stdlib của
  `classify_blob_rgb` (20,886 blobs); marker recall ~0.6% đúng như docstring radar.py
  cảnh báo ("whole-component means classify the same except the '+' marker") → số
  switch gần như 0 là do data, không phải controller.
- avg dist@switch ~0.48 — switch chỉ fire khi marker thật sự xa ball; min 0.15 khớp
  ngưỡng stuck_dist.

### Incident đã sửa trong session
Shadow lần đầu: p0a `max sw/min = 26` → NEEDS_WORK. Nguyên nhân: rate-window prune
`t <= now-60` cho phép switch thứ 26 đúng tại +60.000 s (window 184.937→244.937).
Fix: prune strict `t < now-60` → bảo đảm ≤25 trong mọi cửa sổ 60 s đóng. Re-run OK.

## Nhận định trung thực

- Geometry trigger hợp lý: p0a ~21 sw/min (bot đuổi bóng nhiều → marker xa ball
  thường xuyên), live ~5/min. Có vẻ nhiều nhưng nằm trong cap và đúng intent —
  live test mới biết game coi LB spam ~10-20/min có ổn không (v1 có hold 2 frame
  mỗi switch, LB sẽ dính ~160 ms).
- STUCK trigger sẽ hiếm khi fire trong live vì model bấm nút liên tục — đó là dự
  kiến: nó là escape hatch khi bot im input ≥6 s.
- `--defense-controller` ON yêu cầu radar extract mỗi gated frame (~2.4 ms @native) —
  chấp nhận được trong budget 12 fps.

## Verdict: READY_FOR_LIVE_TEST

**KHÔNG bật --defense-controller trên lane 8 — chờ Hermes + Sếp duyệt live test.**
