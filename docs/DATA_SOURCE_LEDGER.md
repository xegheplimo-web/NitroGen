# DATA_SOURCE_LEDGER.md — Unified Policy GATE-A (2026-11-02)
Reliability tiers per directive §3. Statuses: ACTIVE / READY / BLOCKED / PROHIBITED.

## A — Ground truth (ACTIVE, primary)
- canonical HUMAN recordings with synchronized radar/HUD + physical input (controller/keyboard
  log, monotonic timestamps, hold/release etc.). VERIFIED the code path:
  `agent/record_pad.py` (pad capture), `agent/play_bc_pad.py --episode-type human_demo`,
  `paired `t,file` dataset contract`.
- Currently VALID: session1 (train), run_20261101_humandemo1_kb2 (val), session2 (holdout,
  immutable). VERIFIED vs INVALID session3 (reason: label channel absent).
- Pros obowiązek: **rights_status = own**, gameplay_build neutral (to be logged in GATE-B pilot);
  NO persona/PII in overlays (existing hygiene ok per dashboard audit).

## B — Expert corrections (READY, defined but not yet collected)
- exactly the mini-DAgger lane per directive §3.B and D-44: human marks frames bot chose wrong
  player / lost ball / wrong pass etc. + supplies CORRECT action. Status: READY-to-collect
  (schema exists in T-109 ledger fields: `label_source=human_correction`); **no labels yet**.
- Rule enforced in code and audits: bot actions NEVER become labels; bot_expert corrections
  must be stored under separate label_source.

## C.1 — FC Pro 2026 broadcasts hiện có trên máy (2026-11-02, VERIFIED)
- `C:/Users/atton/Videos/fifa/`: 3 stream MP4 (NK vs T1 4h31m; NK vs T1 chung kết 4h31m;
  NK vs GCT 3h42m; 1080p h264) + `FC_Pro_Video_Research_2026_11_01.zip` (tự giải nén vào
  `out/fc/pro_video_research/`).
- **VERDICT: NOT_USABLE_FOR_TRAINING / PROHIBITED-for-processing** (2 lý do độc lập):
  1. **Rights**: SOURCES_LICENSE.txt ghi rõ "Links are references, not transfer or grant of
     permissions" — YouTube Standard License KHÔNG cấp quyền trích xuất/xử lý; FC Pro rules
     reserve competition commercial media. Do đó không frame nào được Bring vào dataset.
  2. **Tránh nhầm định dạng**: đây là broadcast KHÔNG có gamepad overlay → không tồn tại
     action-ground-truth đường này; policy phân loại `overlay_observed` không thể áp shrift.
  Kết luận: XEM (human analysis, GK note tay pha bóng hiếm: pressing rối lần đầu, build-up
  cánh, set-piece disposal patterns) được; VERIFY không thể dùng bất kỳ hình ảnh/frame do
  tôi để train/label. Mọi per-frame extraction từ 3 video này phải chờ Sếp xác nhận quyền
  (owner's explicit authorization) — T-103 datʁu giữ BLOCKED (RIGHTS_UNVERIFIED).


- Only with explicit permission + gameplay-version info + camera/FPS/HUD quality listed.
- When available: tagged `overlay_observed` (NOT action ground truth); extraction limited to
  situation/pass/shot/positioning/tactical outcome labels + auxiliary temporal/intent
  representation; NOT per-button extraction.
- IDM research = T-103 **BLOCKED** (RIGHTS_UNVERIFIED per Sếp ruling); any candidate sees the
  confidence-calibration + human spot-check gate FIRST.

## D — Bot evaluation (ACTIVE for diagnosis ONLY)
- rounds v4 (r1–r4) + v5 (r1–r6) properly used as failure analysis + state distributions +
  active-learning case-selection (uncertainty/failure picker for human takeover). VERIFIED:
  caches under `data/feature_cache/bot/` isolated with `label_source=bot_observation`.
- NEVER in supervised train set (D-44); this was enforced at G1/G2 by pipeline (T-107) and
  again at GATE-A by cache isolation review.

## E — Opponent observation (ACTIVE, transcript-only)
- Radar `opp` blobs + behavior observed in-recorded rounds:狀 allowed, no input labels (we
  don't know their real inputs). Segmentation opportunity: opponent pressing patterns →
  future curriculum feature; nothing to train from directly.

## Governance table (directive §3 verbatim requirements)
| field | status |
|---|---|
| session_id / source_type / rights_status / gameplay_build / input_scheme / controller_map_version / frame_ts_monotonic / action_ts_monotonic / phase / selected_player_confidence / ball_possession_confidence / action_buttons / LS/RS/triggers / skill_tag / outcome / label_provenance / confidence / split / sha256 | all present in T-109 ledger where KNOWN; `skill_tag` & outcome not yet populated ( companies to be filled by GATE-B QA + segmenter) |
| schema_version + SHA-256 + QC report + dedup + strip pause/menu/goal/replay/frozen/loading | VERIFIED in T-109 pipeline (merkle, strip by non-pitch, dedup by frame i monotonic check); `skill phase` polish pending |
| split by session/match/player, no frame-near leakage, holdout immutable | VERIFIED (leakage PASS 0 findings; holdout untouched for train/early-stop — T-109 + GATE-A rechecks) |
| frame drop / double label / stick drift / invalid transitions / keyboard-vs-pad mismatch | to be measured in GATE-B capture pilot metrics (`timestamp_skew_ms_p50/p95`, drop-frame, double-label, stuck-button, missing-radar, mismatch) |
| gameplay build recording | UNKNOWN/PARTIAL until GATE-B; directive FC Online gameplay 12th 30/03/2026 cited as the reference patch. |
