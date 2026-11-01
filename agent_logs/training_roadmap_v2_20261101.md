# TRAINING ROADMAP v2 — Đồng phát triển Hermes + GPT (2026-11-01)

**Nguồn:** GPT co-analysis conv `6ae6df65-2718-83ec-bcfb-065630d1d0eb` (reply 2m56s, 19,938 chars) + đối chiếu Hermes.
**Phán quyết chung: Hybrid Hierarchical Imitation Learning** — BC + Event-based Actions + Tactical Controller + Opponent Memory + Human-in-the-loop Corrections.
**Dừng hẳn:** tăng model size, tăng pos_weight (kb3/kb4 đã chứng minh bão hòa).

## Xếp hạng ưu tiên (GPT) — Hermes đối chiếu khớp

| Hạng | Mục tiêu | Điểm | Ghi chú Hermes |
|---|---|---|---|
| P0 | Switching — sửa mapping + chứng minh đổi người thật | 10/10 | Actuator verification là BƯỚC 1, rẻ + quyết định mọi thứ |
| P0 | Action redesign — chấm dứt SOUTH/RT spam | 10/10 | Phase-conditioned heads + event decoder |
| P1 | Training data — hybrid + corrections | 9.5/10 | CẦN TAY SẾP |
| P1 | Opponent Memory G1-G4 | 9/10 | Song song, không cần tay |
| P2 | Temporal (GRU nhỏ) | 7/10 | Chỉ sau khi action đạt gate |

## PHÁT HIỆN MỚI QUAN TRỌNG (từ GPT, có nguồn docs chính thức FC Online)

1. **Mapping gamepad CHÍNH THỨC: LB = đổi cầu thủ (phòng ngự); Q = phòng ngự chiến thuật (keyboard); RS+hướng = đổi cầu thủ theo hướng; có thể custom trong game.**
   → ViGEm X360 LB của ta là NÚT ĐÚNG. Vấn đề còn lại là kiểm chứng 3 tầng (command → registered → changed).
2. **SOUTH có 2 ngữ nghĩa theo phase**: tấn công = chuyền ngắn; phòng ngự = áp sát/tranh bóng → KHÔNG biến mọi SOUTH thành xung ngắn; đo riêng SOUTH_attack / SOUTH_defend.
3. **Nhấn ngắn bị MẤT nếu record 10fps** → record input 60Hz, đồng bộ monotonic timestamp với video/radar.

## BƯỚC 1 (ngay, ~1 ngày) — ACTUATOR VERIFICATION [P0, gate quyết định]

30 lần LB có kiểm soát, 3 tầng bằng chứng tách bạch:
- L1 command issued (dc_log) · L2 input registered (ViGEm report) · L3 selected player changed (marker teleport + video).
- **Group control**: các tình huống tương tự KHÔNG bấm LB → đo auto-switch nền.
- Trích loại tình huống: chỉ đếm khi radar marker + ball hợp lệ (trong trận, không menu).

**Gate PASS: ≥95% LB press tạo switch xác nhận (tình huống có thể đổi).**
- PASS → DefenseController = actuator hợp lệ; đủ nền train learned switching head.
- FAIL → rà: (a) game đang dùng profile gamepad nào (Cài đặt điều khiển trong game — Sếp check 10s); (b) custom mapping; (c) hold duration (hiện btn_min_hold 2 frames @10fps = ~200ms — thử 300-500ms).

## BƯỚC 2 (2-3 ngày) — ACTION REDESIGN v2 [P0]

**Kiến trúc (GPT):** Shared visual encoder (giữ nguyên) + 4 heads mới:
- Intent Head: ATTACK / DEFEND / TRANSITION / UNKNOWN
- Event Head: onset PASS/SHOT/SWITCH/TACKLE (BCE/focal, đo event-level F1)
- Hold Head: SPRINT/PRESS/SHIELD + duration (Huber / duration bins)
- Analog Head: LS xy + RT analog (Huber)
- **Action State Machine**: debounce · min/max duration · conflicts · release · cooldown; decoder PHẢI có quyền release nút đang giữ khi đổi phase/lỗi runtime.

**Loss:** L = λe·event + λh·hold + λd·duration + λa·analog + λp·phase + λr·rate. Thứ tự: sửa labels → tách heads → balanced sampling → calibration → focal nếu còn cần. KHÔNG entropy penalty mặc định.

**Thí nghiệm cô lập (GPT):** giữ nguyên champion, chỉ thay action decoder → spam giảm mà recall không mất = nguyên nhân ở decoding; không giảm = xử lý nhãn + heads.

**Gates:** SOUTH/RT active ≤1.5× expert cùng phase · event precision ≥0.85 · onset F1 ≥0.75 · duration p95 ≤1.5× expert · 0 conflict không hợp lệ trong deterministic replay. Precision/F1 đo TỪNG loại event (không macro-average che hành động yếu).

## BƯỚC 3 (3-5 ngày, CẦN TAY SẾP) — EXPERT DATA HYBRID 40/40/20 [P1 9.5/10]

| Phần | Tỷ lệ | Nội dung |
|---|---|---|
| Natural matches | 40% | Trận đủ cả (kể cả đoạn xấu), ghi score/thời gian/chiều sân |
| Structured drills | 40% | switching+defending 30% · passing+receiving 25% · dribbling 15% · finishing 15% · transition 15% — mỗi drill có POSITIVE + HARD-NEGATIVE |
| Human corrections (DAgger-lite) | 20% | Bot chơi → gặp lỗi → Sếp tiếp quản sửa → chỉ lưu frame có expert action hợp lệ |

- **Record input 60Hz** (record_pad nâng polling; nhấn ngắn bị mất ở 10fps).
- Mục tiêu 2 tuần: 40,000-80,000 expert frames · ≥8 phiên độc lập · ≥300 switching events · đủ ATTACK/DEFEND/TRANSITION · provenance 100%.
- Holdout 2,573 frames GIỮ NGUYÊN; validation mới theo trận/phiên (không tune liên tục trên holdout).
- Auto-label pass/shot: intent (từ gamepad) + outcome (radar bóng rời/người nhận) — không đủ bằng chứng = outcome_unknown, KHÔNG tự gán fail.

## BƯỚC 4 (song song, không cần tay) — OPPONENT INTELLIGENCE G1-G4 [P1 9/10]

- **G1 Recorder** (tái dùng radar.py + episode.jsonl — s3dc1 ĐÃ là prototype radar-logged đầu tiên): sync timestamps, schema 100%, missing-flag.
- **G2 Trajectory & Event Extractor**: ball movement, possession change, pressure, zones — hiệu chỉnh chiều sân, smoothing, tách mất-radar; **không suy danh tính cầu thủ** (radar không có ID ổn định).
- **G3 Style Profiler**: press_intensity, width, side preference, counterattack, directness — confidence theo số tình huống độc lập (không tự tin từ 1 trận).
- **G4 Playbook Memory**: profile versioned + retrieval + abstain khi thiếu evidence.
- **G5 Tactical Conditioning — CHỈ SHADOW** cho tới khi switching + spam PASS: (1) tactical rule adapter đọc profile (KHÔNG retrain — làm đầu tiên); (2) candidate reranking; (3) LoRA/adapter fine-tune sau.
- Gates: G1 schema PASS/mono timestamps · G2 precision ≥90% trên 100 sự kiện audit, không future leakage · G3 ổn định trong trận + calibrated · G4 truy xuất đúng version, thiếu evidence → từ chối · G5 shadow không regression.

## BƯỚC 5 (sau khi action PASS) — TEMPORAL A/B [P2 7/10]

- Thứ tự: stack-3 + radar velocity/history → GRU 128×1 layer seq16 (≈1.6s @10fps, reset tại episode/match end) → transformer chỉ nếu GRU tốt.
- Gate GRU: p95 inference end-to-end <10ms · event F1 +0.03 tuyệt đối · không tăng spam · không giảm pitch_pass. Không đạt trên trận mới → REJECT, giữ model nhẹ.

## BƯỚC 6 (ngày 13-14) — RELEASE GATE

≥10 trận candidate vs champion cùng protocol · video verify · pitch_pass ≥0.60 · spam PASS · switch response PASS · rollback drill · **promote CHỈ sau phê duyệt Sếp**.

## Phân công

| Ai | Việc |
|---|---|
| **Sếp** | (1) Check Cài đặt điều khiển trong game: gamepad mode + nút đổi cầu thủ (10s) — quyết định Bước 1; (2) Record demo/drills + DAgger-lite (Bước 3); (3) Duyệt promote |
| **Devin** | B1 actuator test harness · B2 action heads + state machine (golden replay trước) · B4 G1-G4 code — worktree riêng, không đụng lane |
| **Hermes** | Gate management + verify độc lập + orchestrator + verdict |
| **GPT** | Phản biện tiếp theo từng kết quả gate |

**Nguyên tắc chốt (GPT + Hermes đồng thuận):** Không ép PASS bằng thay ngưỡng sau khi thấy outcome; blocker → FAIL/PAUSED kèm evidence, cải tiến ở branch riêng. Mục tiêu không phải accuracy cao mà là tác nhân biết LÚC NÀO hành động, LÚC NÀO giữ nút, LÚC NÀO đổi người, LÚC NÀO đổi chiến thuật theo đối thủ.
