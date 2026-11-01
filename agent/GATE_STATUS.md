# GATE STATUS — FC Online (agent/bot harness, policy_s3 baseline)

> Cập nhật sau mỗi lần chạy thật. Nguồn: `agent/PLAN_FC_V2.md` (DONE tiêu chuẩn), `agent/README.md` (cơ chế gate + schema log), `agent/gates_soccer.py` (G1–G6 — *chuẩn Open Soccer, không áp dụng FC*), `agent/eval_checkpoint.py` (offline promotion gate).
>
> Trạng thái tính tới: **P0.5 RESTORED + VERIFIED (2026-10-22)**. LIVE bot run sau cùng: `out/fc/run_20261101_live` — 1200s wall, 2176 frame VALID bot_eval, lat p50 1,5 ms, phase_skips=18, **Sếp xác nhận bot điều khiển thật**; 83,9% gap (game occluded bởi Hermes/Chrome khi em làm audit — bot pause đúng thiết kế).

## Sessions hiện có (`out/fc/dataset/`)

| Session | Loại | episode_type | Verdict | Ghi chú |
|---|---|---|---|---|
| session1 | human_demo | human_demo | VALID | 10597 frame — anchor (train) |
| session2 | human_demo | human_demo | VALID | **locked làm holdout** (`holdout.json`, 01:23:30) |
| session3 | human_correction | human_correction | pending VALID | policy=ng.pt — correction data, chưa vào replay |
| session4 | human | — | **pending** | mới 04:20, chưa finalize verdict |
| ui_20261018_005842 | record-ui | — | — | chưa xếp loại |

→ GPT-giả định "chỉ 1 session" **thất bại**; Sếp đã thu session2/3/4. replay buffer session-level holdout = `session2`.

## Artifact contract (P0.5) — VERIFIED

| File | Scope | Schema (tại code) | Trạng thái |
|---|---|---|---|
| `out/fc/bc/champion.json` | runtime pointer | `{"path","promoted_at","parent","from_session",...}` — `learning_loop._champion()` đọc `.path`/`.promoted_at`; vắng → bootstrap `policy_s3.pt` | ✅ RESTORED — `path=out/fc/bc/policy_s3.pt`, `val_loss=0.2773`, `epochs=15` |
| `out/fc/bc/holdout.json` | session-level lock | `{"sessions":[str],"reason":str,"locked":ISO}` — `replay_buffer._load_lock()` đọc `.sessions` | ✅ EXISTS (pre-existing) — `sessions=["session2"]`, `locked=2026-10-22T01:23:30`, reason `auto: newest VALID human session` |
| `agent/GATE_STATUS.md` | docs (file này) | gate checklist, cập nhật tay/Sếp sau mỗi run | ✅ RESTORED |

**Chứng minh champion:** `learning_loop` chạy 01:23–01:25 → replay_buffer khóa session2 → train `cand_s2run.pt` (3 ep, val_loss 0.2933 > 0.2773) → `eval_checkpoint` trên `replay_s2run_holdout.npz` (session2) → **verdict `REJECT`** (Δmacro_f1 = **−0.0095** < min_gain 0.01, drops=[]) → `cand_s2run.pt` **không promote**, `policy_s3.pt` giữ làm champion.

Lưu ý: `out/` là gitignored → `champion.json`/`holdout.json` **không commit** (runtime state). File này (docs) **có commit** (`9a4722c`).

## M1 — Harness baseline

| # | Gate | Ngưỡng | Trạng thái | Bằng chứng |
|---|---|---|---|---|
| M1.1 | Timestamp sync frame↔video | log sync video | ✅ PASS | agent/README:208–216 |
| M1.2 | Không cửa sổ lạ che game | capture_guard z-order ≥0.5% ⇒ CAPTURE_INVALID | ✅ PASS | live run: capture_guard phát hiện occlusion (Chrome 83%), dirty_frames=47 — đúng pausing |
| M1.3 | Không video drop / ≥8 fps | obs hz ≥ 8 (khi game visible) | ✅ PASS | capture-active ~9,7 fps (4546 frame/466,9 s); summary fps=3,79 bị pha loãng bởi 733 s occlusion |
| M1.4 | Latency p50 | p50 ≤ ~2 ms | ✅ PASS | lat p50 1,5 ms |
| M1.5 | Không stuck ≥10 s | idle dài nhất < 10 s | ✅ PASS | play15 idle max 5,5 s |

## LIVE gameplay gates (M2/DONE theo PLAN_FC_V2:43–55)

| # | Gate | Ngưỡng PASS | Trạng thái | Evidence |
|---|---|---|---|---|
| P0 | A-mapping gamepad = PASS | nút A (pad) = confirm trong menu; phase-skip đóng menu bằng A | ✅ PASS | live run: `phase_skips=23` — pad A đóng 'bo qua'/'goi cau'/'half'/'doi hinh' thành công, bot resume play. **P0a audit 01/11:** run p0a 39/39 press key='A' == `phase_log` == `summary.phase_skips`, press→screen đổi 1-6 tick (p50 0.0s), A-press đúng design KHÔNG vào episode.jsonl (0/7124). **Nhưng 11/39 press (28%) là mis-press** — 7 trên gameplay live ('half' match scoreboard hiệp 2, 'goi cau'/'an nut' match HUD hints), 2 navigate màn Cài đặt giữa trận (thoát được nhờ 'Bỏ qua'), 1 mislabeled-but-OK (màn halftime stats). Fix prompts queue P0b (D-026). |
| P0.5 | Artifact contract | champion.json + holdout.json + GATE_STATUS.md tồn tại + schema đúng | ✅ PASS | _champion()→policy_s3.pt; _load_lock()→['session2'] |
| P1 | episode_finalize + summary | mỗi run sinh `summary.json` + `verdict.json` | ✅ PASS (latent) | run_20261021 `summary.json` ✓ (805 B, schema v2). **Latent fragility:** `play_bc_pad.py:427–444` ghi summary NGOÀI `try/finally` → exception không phải KeyboardInterrupt sẽ skip summary (hardening opportunity, chưa trigger) |
| P1.5 | eval_run OCR HUD | score 6/6, clock 6/6; ≥50 sự kiện người P≥85/R≥75 | ❌ PENDING | chưa hiệu chuẩn; agent/README:211 |
| P2 | SOUTH threshold trên holdout độc lập | precision ≥ 0.5 (precision_floor thresholds_f1.json) | ❌ FAIL | SOUTH precision=0.129 (eval_s2run) / 0.057 (thresholds_f1) — dưới sàn 0.5. Live run: SOUTH 67% frames. **Threshold tuning không fix được** (policy dự đoán SOUTH 56% khi người 4%) → cần retrain (M2) |

### Tiêu chuẩn DONE 10′ — chưa đạt (M2 chưa chạy)

| Tiêu chí | Ngưỡng | Live run_20261021 |
|---|---|---|
| Tự chủ | hoàn thành trận không cần người sửa | chưa đánh giá (chưa OCR WIN/DRAW/LOSS) |
| Phối hợp | ≥6 completed passes / 10′ | n/a (chưa có oracle passes từ video) |
| Tấn công | ≥1 shot / 10′ | n/a |
| Chuỗi phối hợp | ≥1 chuỗi 2 đường chuyền liên tiếp/trận | n/a |
| Phục hồi | không kẹt/giữ hướng vô nghĩa >10 s | ✅ PASS |
| vs BC ban đầu | +≥30% passes/10′ trên test tương đương | chưa đo (M2 cần 2h data) |
| Ổn định | không crash, action↔video sync | ✅ PASS (lat p50 1,5 ms, gate 90,1%) |

## Occlusion finding (run_20261021_live)

- Game bị **occluded** từ ~frame 4500 (`Tìm AI tự đá FC Online - Google Chrome` 83%, `Garena - Game Center` 28,6%, `ShadowFrameWindow` 29,8%) → capture_guard CAPTURE_INVALID, input paused.
- `cap_invalid_frames=51`, `fg_other_frames=48`. Bot **đúng** pausing input, nhưng loop **spin 733 s** (1200−467) không ghi frame → wasted.
- **Rủi ro:** `fps` trong summary bị pha loãng (3,79 = 4546/1200) thay vì fps capture-active (~9,7).
- **Đề xuất (CODE → Devin, tuỳ chọn):** (a) early-stop khi game occluded/unfocused > N phút (vd 5′) thay vì spin hết `--seconds`; (b) tách `capture_fps` khỏi `wall_fps` trong summary.

## P0a audit — live A-mapping + event metrics (01/11 06:20, D-026)

- **Devin CLI (swe-2-max)**: `agent/audit_phases.py` + `agent/score_events.py`; 8 report JSON+MD trong `out/fc/analysis/`.
- **Run p0a** (run sạch nhất — game foreground suốt 800s, capture_guard 0 dirty/0 occluder):
  800s, 7124 frame, fps 8.9, pitch 81.6%, lat p50/p95 1.5/1.7ms, phase_skips=39 == phase_log presses=39.
- **A-mapping**: press A chỉ ghi vào phase_log + phase jpg (by design, docstring phase_skip.py:21-22);
  39/39 mtime anchor ±0.3s; 38/39 2-tick confirm (1 exception = same-tick rearm(new_screen), hợp lệ);
  press→screen đổi 1-6 tick (~1.2-7s), p50 0.0s p90 1.2s; episode.jsonl 0/7124 frame A — đúng design.
- **Mis-press 11/39 (28%)**: 7 trên gameplay live ('half' match scoreboard "HOME VISITOR HALF" hiệp 2,
  'goi cau'/'an nut' match HUD hints); 2 navigate màn Cài đặt giữa trận (n=556/559, thoát được nhờ 'Bỏ qua'
  thật — settings có bị đổi UNKNOWN); 1 mislabeled-but-OK (màn halftime stats thật). Root cause: 'half'
  prompt token đơn; 'goi cau'/'an nut' match HUD hint text. → **P0b fix prompts** queue.
- **Event metrics (proxy)**: cmd presses 411 = 0.653/act-s; radar ball-candidate pinned-or-teleporting
  (47.5% implausible steps) → chỉ 18 events plausible-band (1.72/act-min), correlation lift 0.75-1.16 ≈ 1.0.
  **Radar pick_ball hiện tại KHÔNG đủ đếm chuyền/sút** — cần Human Demo #1 (Sếp chơi tay) + P0c nhãn tay
  ≥50 sự kiện để hiệu chuẩn (M1 gate precision ≥85%, recall ≥75%).
- **Next**: Human Demo #1 (Sếp, 15-20 phút, tỷ trọng 40/25/20/10 theo PLAN_FC_V2 §69-74) → episode_finalize
  → BC incremental vong 1. P0b fix prompts queue cho Devin sau khi Sếp duyệt.

## Open Soccer gates (G1–G6 — áp dụng soccer_env, KHÔNG áp dụng FC Online)

| Gate | Áp dụng FC | Ghi chú |
|---|---|---|
| G1–G6 (gates_soccer.py) | n/a | Đọc từ `episode.jsonl`+`summary.json` của soccer_env; FC dùng schema pad. |

## Action-item

1. **M2 (Sếp):** thu ~2 h data human đa dạng (8–12 session) qua `record_pad.py` — **đây là nâng cấp bot thật** (policy_s3 đang là champion; chỉ retrain với data đa dạng mới cải thiện). Mở holdout độc lập + correction (session3).
2. **P2 (CODE → Devin, sau M2):** SOUTH spam — threshold tuning không đủ; cần retrain với class-weight/pos_weight + data đa dạng.
3. **Occlusion early-stop (CODE → Devin, tuỳ chọn):** dừng bot khi game occluded >N phút; tách capture_fps/wall_fps trong summary.
4. **P0/P0.5/P1:** ✅ đã xong (xem bảng).

## Key-map chốt + BC dataset v1 + T-KITS-INSTALL (01/11 08:30–09:00, D-027)

- **T-KITS-INSTALL ĐÓNG** (2 run Devin, cả 2 EXIT=0, 11/11 PASS / 0 failed / 0 skipped): bhkit lib
  `%LOCALAPPDATA%\hermes\lib\bhkit` khớp repo HEAD (8/8 sha256); hello snippet qua `bhkit-run.sh` kềm
  Chrome `127.0.0.1:9222` (rc=0, `bhkit ready 0.5.0`). Deliverables: `agent_logs/kits_install_verify.md`
  + `kits_install_result.json` (run 2 swe-2-max, 08:30). Repos sạch 0 tracked-file changes.
- **Key-map CHỐT** (D-027 — bảng Sếp + VK kb2): S→SOUTH, D→EAST, A→WEST, W→NORTH, Q→LB, E→RT, Z→RB,
  C→LT, SPACE→LT, SHIFT/L/RSHIFT→RB, arrows→LEFT_STICK. Phím phụ BỎ QUA (Sếp chốt; bot gửi tổ hợp gốc).
- **BC dataset v1**: `out/fc/bc/v1_kb2.npz` — 17,371 frame / 21 dims; positives EAST 4498, RT 4647,
  RB 3259, SOUTH 1150, WEST 23, NORTH 32, LT 12; axis lx=3986 ly=2624. `build_bc_dataset.py` đã patch
  VK-first (kb2 raw VK), key_map CŨ trong meta không dùng.
- **Chờ Sếp chốt Plan BC v1**: A) fine-tune từ policy_s3.pt trên v1_kb2.npz (~4 phút) hay B) train scratch
  ghép session1.npz + v1_kb2.npz. Sau: A/B vs champion → gameplay gate → P0b fix prompts → bot tự đá vs AI
  qua đêm (chỉ Practice/Kick-off offline, không online — EA anti-cheat).

## BC v1 Plan A train + A/B PASS + gate run 1 + bot bật (01/11 09:35–09:55, D-028)

- **Plan A train xong**: `cand_kb2v1.pt` warm-start từ policy_s3 (missing=0), 4 epochs, best val_loss
  **0.5275** / acc 0.894 (`out/fc/bc/cand_kb2v1.pt`). Zero overlap holdout session2.
- **A/B vs champion PASS**: macro_f1 **0.269 vs 0.228** (Δ+0.0405, 0 drops>0.02) trên holdout khóa
  (`out/fc/bc/eval_kb2v1.json`) → CANDIDATE_PASS. Champion chưa promote; bot dùng cand.
- **Gameplay gate run 1 PASS kỹ thuật**: `out/fc/pad_gate_kb2v1` — 6936 frame/660 s, pitch 90.6%,
  2.71 phím/frame, latency p50 1.7 ms, 7 phase-skip đúng (hết hiệp 1, bỏ qua replay), guard 0 dirty,
  không stall. Trận thật vs AI đá qua 2 hiệp.
- **Bot ĐANG CHẠY** (09:55, Sếp "bật bot"): segment 2 PID 10636, `cand_kb2v1.pt`, 600 s, record
  `out/fc/pad_run_kb2v1_2` — nắm tiếp trận đang đá ở phút 41:10 vs AI.
- **Supervisor qua đêm**: `agent/overnight_fc.py` khung classify OCR sẵn; navigation menu chưa calibrate
  — cần observe pass sau trận để map luồng menu → Kick-off trước khi deploy vòng qua đêm.
