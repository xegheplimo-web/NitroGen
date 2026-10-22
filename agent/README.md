# agent/ — AI chơi bóng đá trên NitroGen (harness local)

Mục tiêu: dùng checkpoint **NitroGen** (NVIDIA, vision→gamepad) để điều khiển một game bóng đá
**local, không anti-cheat**, đo bằng oracle xác định, và chấm bằng các gate có bằng chứng.

Quyết định gốc: xem [`DECISIONS.md`](DECISIONS.md). Tóm tắt: **không** bơm input vào FC Online.

## Thành phần

| File | Vai trò |
|---|---|
| `nitrogen/soccer_env.py` | Env: `CDPPage` (pixels + key input + oracle), `KeyboardAdapter` (gamepad→phím), `ensure_match()` (tự vào trận), `EpisodeLogger` |
| `scripts/play_soccer.py` | Vòng lặp chơi: obs → policy → action → log. Policy `nitrogen` (zero-shot) hoặc `scripted` (baseline) |
| `agent/gates_soccer.py` | Chấm G1–G6 từ `episode.jsonl` + `summary.json` (không tin self-report) |
| `agent/smoke_pipeline.py` | Smoke test 4 tầng: mở tab → oracle → capture → phím |
| `out/soccer/<stamp>/` | `episode.jsonl`, `summary.json`, `episode.mp4` của mỗi lần chạy |

## Chạy

```bash
# 1) Game local (Modelence dev server) — bắt buộc, static build KHÔNG chạy được
cd E:/open-soccer && PORT=5180 npm run dev      # -> http://localhost:5180

# 2) Chrome debug (dùng chung với các tool khác)
chrome.exe --remote-debugging-port=9222 --user-data-dir=C:\Users\atton\AppData\Local\hermes\chrome-debug

# 3) Baseline scripted (không cần model)
.venv-harness/Scripts/python.exe scripts/play_soccer.py --policy scripted --seconds 60 --reload --record

# 4) NitroGen zero-shot (cần torch + checkpoint)
.venv/Scripts/python.exe scripts/serve.py wheels/ng.pt --game-name "Open Soccer"   # server :5555
.venv-harness/Scripts/python.exe scripts/play_soccer.py --policy nitrogen --seconds 300 --reload --record

# 5) Chấm điểm
.venv-harness/Scripts/python.exe agent/gates_soccer.py --runs out/soccer/<stamp> [--seconds 300]
```

`--source cdp` (mặc định) lấy pixel bằng `canvas.toDataURL` **trong page** (~17 ms/frame);
`--source dxcam` lấy desktop duplication (chỉ dùng khi cần pixel của cửa sổ thật).

## Cơ chế (đã verify)

- **Pixel**: `canvas.drawImage` → 256×256 JPEG trong page → numpy. Không phụ thuộc cửa sổ bị che,
  không phụ thuộc DPI. Đo được: p50 **16.7 ms**.
- **Input**: CDP `Input.dispatchKeyEvent` (keyDown/keyUp). Đo được: **0.6 ms/2 event**.
  Không dùng `pyautogui`/ViGEmBus/DLL injection → không chạm process khác.
- **Oracle**: `window.__pkState({full:true})` trả `clock, score, ball, possession,
  selectedPlayerIndex, mode, running, elapsed, players[], kicks{passAttempts,shotAttempts,...}`.
  Đo được: **0.3 ms**. Oracle **chỉ dùng để chấm điểm**, không đưa vào policy.
- **Menu**: `ensure_match()` tự bấm `PLAY MATCH` → 2× `KeyS` → vào trận; `REMATCH` khi hết trận.
  Lưu ý: HUD **luôn** có nút REMATCH, nên phải dùng `state.running` làm tín hiệu, không dùng text.
- **Pacing**: 13–15 Hz với `--fps 15` (budget = n_actions/fps).

## Bẫy đã gặp (đừng lặp lại)

1. `npm run build` + static server **KHÔNG** chạy: bundle gọi endpoint runtime của Modelence, server
   tĩnh trả `index.html` → `SyntaxError: Unexpected token '<'`. Phải dùng `npm run dev`.
2. Tab ở background (`document.visibilityState === 'hidden'`) → Chrome **nuốt** input event.
   Phải gọi `Page.setWebLifecycleState('active')` (+ `Emulation.setFocusEmulationEnabled`).
3. `dxcam` ném `Invalid Region` với rect âm/ngoài màn hình → clamp vào desktop; hoặc dùng `--source cdp`.
4. `Page.captureScreenshot` ~120–155 ms/frame → chỉ ~7 Hz. Muốn nhanh phải lấy pixel trong page.
5. `Page.setWebLifecycleState` không làm cửa sổ nổi lên; nó chỉ đánh thức tab. Người dùng vẫn dùng
   máy bình thường.
6. Repo **không có** `nitrogen/__init__.py` → script phải tự thêm repo root vào `sys.path`.
7. `serve.py` cũ gọi `input()` để chọn game → treo headless. Đã patch: `--game-name`, env
   `NITROGEN_GAME_NAME`, chỉ prompt khi `stdin.isatty()`.
8. **Lấy mẫu oracle thưa làm sai metric**: log mỗi 6,6 s cho ra "0 % pass completion", trong khi log
   mỗi chunk cho ra 81,8 % — cùng policy, cùng 300 s. Đọc `__pkState()` mỗi chunk (0,3 ms), đừng chia thưa.
9. `transformers>=5` làm hỏng `SiglipVisionModel.vision_model` → pin `transformers<5` (4.57.6);
   `diffusers 0.41` cần `huggingface_hub.resolve_revision` (đã bị bỏ) → pin `diffusers==0.35.2`.

## Trạng thái gate

Xem `agent/GATE_STATUS.md` (cập nhật sau mỗi lần chạy thật).

## FC Online — pipeline Behaviour Cloning (đường đang chạy)

Quyết định D-012: recorder **buộc phải elevated**, vì `fczf.exe` chạy elevated còn process của Hermes là
medium → UIPI chặn Raw Input **và** low-level hook (im lặng, không báo lỗi). Chỉ `WH_KEYBOARD_LL` chạy
elevated mới thấy phím thật.

```bash
# 1) Ghi phiên người chơi (Sếp chơi bình thường; mỗi phiên 1 lần UAC)
powershell -ExecutionPolicy Bypass -File agent\record_fc_admin.ps1 -Seconds 900 -Fps 12 -Out out\fc\dataset\session1

# 2) Ghép 1..N phiên thành .npz (nhãn suy từ key binding thật của game)
.venv/Scripts/python.exe agent/build_bc_dataset.py out/fc/dataset/session1 [out/fc/dataset/session2 ...]

# 3) Train ResNet-18 (3090), split 90/10 theo thời gian, pos_weight cho phím hiếm
.venv/Scripts/python.exe agent/train_bc.py out/fc/bc/session1.npz --epochs 10 --out out/fc/bc/policy.pt

# 4) Chạy policy (SendInput scancode, không DLL)
.venv/Scripts/python.exe agent/play_bc.py --policy out/fc/bc/policy.pt --seconds 120 --record out/fc/bc_run1
.venv/Scripts/python.exe agent/play_bc.py --policy out/fc/bc/policy.pt --seconds 20 --dry-run   # chỉ tính, không gửi
```

Định dạng bản ghi: `frames/000001.jpg` (256×256 squash = đúng input model), `keys.jsonl`
(`{t,key,down,injected}`), `dataset.jsonl` (`{t,file,keys}` — snapshot phím đang giữ mỗi frame),
`meta.json` (`key_events`, `injected_dropped`, `focus_lost`, fps thực).

Lưu ý vận hành:
- Hook bỏ mọi event có `injected:true` → chỉ nhãn phím thật của người chơi.
- Callback hook không được I/O; recorder đệm rồi flush mỗi frame (tránh `LowLevelHooksTimeout`).
- Recorder tự dừng khi mất focus và release phím khi policy dừng — không để phím kẹt.

## FC Online — điều khiển bằng gamepad ảo (ĐƯỜNG CHÍNH THỨC)

Keyboard injection (SendInput/keybd_event/PostMessage) **bị XIGNCODE3 chặn** — xem `DECISIONS.md` D-013.
Đường hoạt động: `ViGEmBus` + `vgamepad` (driver kernel, không DLL inject).

Chuẩn bị (1 lần):
1. Cài `tools/ViGEmBus_1.22.0_x64_x86_arm64.exe` (UAC, `/quiet /norestart`) → service `ViGEmBus` Running.
2. `uv pip install --python .venv/Scripts/python.exe vgamepad`
3. FC Online → Settings → Điều khiển → thiết bị **Tay cầm** (bắt buộc, nếu để Bàn phím thì pad bị bỏ qua trong trận).

Chạy bot:
```bash
# policy BC xuất thẳng nút/stick gamepad (21 button + 2 axis, đã đúng không gian hành động của pad)
.venv/Scripts/python.exe agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt \
    --seconds 90 --fps 12 --stack 3 --record out/fc/pad_run1

# giữ 1 pad neutral khi cần game luôn thấy controller (đừng chạy song song với play_bc_pad)
.venv/Scripts/python.exe agent/pad_keepalive.py --seconds 3600
```

`play_bc_pad.py` chỉ bấm 8 nút gameplay + left stick + 2 trigger; **không bao giờ** bấm START/BACK (sẽ mở
menu pause giữa trận). Có **pitch gate** (`green_dom > 15`) để không gửi input khi game đang ở menu/loading.

Runtime smoothing (mặc định bật, xem `out/fc/research_upgrade_20261021.md` mục 4): `--stick-ema 0.4`
làm mượt hướng stick (0 = tắt), `--btn-min-hold 2` giữ nút tối thiểu N frame vì BCE từng frame không
biểu đạt được "giữ ~150 ms". `--radar-log` ghi blob minimap (vị trí cầu thủ/bóng chuẩn hóa) vào
`<record>/radar.jsonl` — nguồn state low-dim cho aux head/rule layer sau này (`agent/radar.py`,
debug bằng `python agent/radar.py <frame.jpg> --debug out.jpg`).

### Chạy bằng NitroGen foundation model (ng.pt) thay cho BC policy

Model NVIDIA 493M (đã học ~43h EA FC/FIFA trong dataset) chạy qua server zmq; runner dùng chung
guard/pad của `play_bc_pad.py`. **Không** dùng `scripts/play.py` gốc — nó inject xspeedhack vào
process game (D-010 cấm); runner này chỉ capture DXGI + ghi pad ảo.

```bash
.venv/Scripts/python.exe scripts/serve.py out/ng.pt --port 5555          # 1 lần, để nguyên
.venv/Scripts/python.exe agent/play_nitrogen_pad.py --seconds 900 --record out/fc/ng_run1
```

Mỗi `predict` trả chunk 18 action ~0.3s (áp liên tục 60Hz rồi mới capture tiếp). Stick NitroGen
`-1 = lên` → runner đảo dấu `ly` sang XInput `+1 = lên`. START/BACK/GUIDE/thumb bị hard-zero.

Import data public `nvidia/NitroGen` (pretrain): `agent/fetch_nitrogen_fifa.py` map metadata chunk
→ tải video YT → frame 256² + nhãn parquet → `dataset.jsonl` đúng schema `build_bc_dataset.py`.
Lưu ý: nhiều video nguồn đã bị xoá (probe 13 shard chỉ trúng 1 video, đã chết) — runner ng.pt ở
trên là đường dùng trọng tâm dataset mà không cần tải frame về.

### Fine-tune ng.pt trên data FC Online (E:\NitroGen-Full)

Trainer `subbon/NitroGen-Full` đã clone sẵn tại `E:\NitroGen-Full` (vision tower frozen, 36% params,
~13GB VRAM ở batch lớn; chạy được native Windows). Hai bước:

```bash
.venv/Scripts/python.exe agent/to_nitrogen_dataset.py <session_dir...> --out E:/NitroGen-Full/my_dataset
cd E:/NitroGen-Full && NGF_EPOCHS=10 NGF_BATCH=96 ../NitroGen-main/.venv/Scripts/python.exe train.py
```

`to_nitrogen_dataset.py` dịch cả session bàn phím (`keys`) lẫn pad (`buttons`), đảo `ly` sang quy
ước NitroGen (-1=lên). Config trong `train.py` đọc env `NGF_BATCH/NGF_EPOCHS/NGF_COMPILE/NGF_WORKERS`.
Serve ckpt ra đời bằng đúng `scripts/serve.py <ckpt>` (format giống ng.pt).

### Correction takeover — người giành quyền khi bot lỗi (data giá trị nhất)

```bash
.venv/Scripts/python.exe scripts/serve.py out/ng.pt --port 5555
.venv/Scripts/python.exe agent/record_takeover.py --seconds 600 --out out/fc/dataset/takeover1
```

NitroGen đá; Sếp cầm **tay cầm thật** — chạm nút/stick là giành quyền ngay (hysteresis `--release-idle`
1s mới trả lại cho model). `dataset.jsonl` ghi action **đã áp dụng** + trường `src` human/model;
`episode.jsonl` ghi cả action model *suggested* khi bị override (bằng chứng divergence).
Lưu ý binding: nếu game chỉ nhận tay cầm vật lý thì chọn "tay cầm Xbox 360 ảo" trong Cài đặt game
(pad ảo đã mang sẵn input người nên vẫn điều khiển được).

### Ghi dữ liệu người chơi bằng tay cầm thật (đường ưu tiên cho phiên sau)

```bash
.venv/Scripts/python.exe agent/record_pad.py --seconds 1800 --require-pitch --out out/fc/dataset/pad1
.venv/Scripts/python.exe agent/build_bc_dataset.py out/fc/dataset/pad1 --out out/fc/bc/pad1.npz
.venv/Scripts/python.exe agent/train_bc.py out/fc/bc/pad1.npz --stack 3 --freeze layer4 --val-mode middle \
    --epochs 15 --out out/fc/bc/policy_pad1.pt
```

`record_pad.py` đọc XInput (`XInput1_4.dll`) nên **không cần elevated**, và nhãn ra đúng không gian hành động
của bot (21 token + 2 stick) — không phải dịch từ bàn phím. Chỉ ghi frame khi `foreground = FC ONLINE`;
`--require-pitch` bỏ frame menu/loading (menu làm hỏng nhãn: policy học "đứng yên" ở menu).
Đã self-test end-to-end bằng pad ảo: 48 frame → npz 48 mẫu, nhãn EAST/SOUTH/RT khớp lệnh bấm.

## Đo lường phiên chạy (M1 — bộ đo không đụng vào game)

Kế hoạch tổng: `agent/PLAN_FC_V2.md`. Bộ đo hiện có:

```bash
# chạy bot + chụp HUD full-res mỗi 2 giây (để OCR scoreboard/đồng hồ offline)
.venv/Scripts/python.exe agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt \
    --seconds 900 --fps 12 --stack 3 --hud-every 2 --record out/fc/run_x

# đánh giá: metric hành động + stuck detection + OCR HUD (clock/score)
.venv/Scripts/python.exe agent/eval_run.py --dir out/fc/run_x --hud
```

`eval_run.py` sinh ra `<run>/eval.json`:
- **actions**: frames · fps thực · stick_on% · nút/frame · per-button % · **command presses** (số lần *model phát lệnh*
  — KHÔNG phải sự kiện trận đã kiểm chứng) · idle dài nhất · `stuck_events` (kẹt ≥10 s, tiêu chí DONE).
- **hud** (nếu có `hud/` + `--hud`): clock đọc 6/6, score đọc 6/6 trên mẫu `_hudtest` — nhưng **chưa hiệu chuẩn**
  với người: chỉ tin thống kê sau khi đối chiếu ≥50 sự kiện do người gán nhãn (P≥85%, R≥75%, ca mơ hồ = `UNKNOWN`).

**Vì sao phải `--hud-every`:** `video.mp4` của phiên là ảnh 256×256 squash (đúng cái policy thấy) — chữ HUD
trong đó không đọc được. Snapshot HUD lưu riêng ở full-res (480px cao, nén JPEG) nên OCR đọc tốt: 960px là đủ
(score “0-0” OCR thành `00+` → parser tolerant `parse_score_band`).

**Bẫy đã gặp:** Windows OCR (`StorageFile.get_file_from_path_async`) **im lặng trả 0 dòng** khi path tương đối
— luôn `.resolve()` trước khi đưa cho OCR (đã sửa trong `eval_run.py`, xem khối `except` có in lỗi).

**Kết quả baseline `play15`** (900 s, policy_s3): 8.113 frame · 9,0 fps · trên sân 82,5 % · stick 59,6 % ·
0,88 nút/frame · **không có pha kẹt ≥10 s** (idle dài nhất 5,5 s) · latency p50 1,5 ms.


## Bot Console UI (2026-10-18)

`agent/bot_ui.py` — dashboard local (stdlib only, bind 127.0.0.1):

```bash
.venv/Scripts/python.exe agent/bot_ui.py --port 8799   # http://127.0.0.1:8799
```

- Start/Stop `play_bc_pad.py` với policy/thời lượng/fps/stack/HUD; **chỉ 1 bot** — nếu còn process
  `play_bc_pad` do shell khởi động, UI chặn Start và hiện cảnh báo (đây là bẫy thật: 2 bot cùng sống →
  2 pad ảo → game chỉ nhận 1, nhân vật "đứng im").
- Live preview (DXGI → JPEG ~1 fps), HUD snapshot mới nhất, log runner, số liệu episode (frame, nút/frame,
  stick %, phân bố phím), danh sách phiên gần đây.
- Nút **Kiểm tra thiết bị điều khiển** / **Tự chuyển sang Tay cầm** chạy `agent/ensure_gamepad.py`
  (chỉ khi không có bot đang chạy, vì mỗi lúc chỉ được 1 pad).
- Endpoint: `GET /api/state`, `GET /api/frame.jpg`, `GET /api/hud.jpg?dir=`, `POST /api/start|stop|ensure`.

## ensure_gamepad.py — đọc/đặt "Bộ điều khiển: Tay cầm"

```bash
.venv/Scripts/python.exe agent/ensure_gamepad.py --check-only   # chỉ đọc giá trị
.venv/Scripts/python.exe agent/ensure_gamepad.py                # đổi sang Tay cầm nếu đang Bàn phím
```

Game giữ giá trị này **trong RAM** (không có file/registry): sau khi phiên bot kết thúc, pad ảo biến mất và
game quay về "Bàn phím". Menu của game **vẫn nhận pad** kể cả khi đang để Bàn phím (D-014) nên script điều
hướng menu bằng pad. Mỗi bước đều OCR lại màn hình; màn lạ → không gửi input (exit 5) hoặc đóng menu (B) rồi thoát.


## Vòng học liên tục (agent/PLAN_CL_V1.md)

```bash
# sau mỗi phiên: chấm phiên, cập nhật ledger
.venv/Scripts/python.exe agent/episode_finalize.py --scan

# một lệnh đầy đủ (finalize -> replay -> train warm-start -> eval -> promote)
.venv/Scripts/python.exe agent/learning_loop.py --session out/fc/dataset/corr1 --promote
```

`replay_buffer.py` chỉ nhận phiên `human_demo`/`human_correction` có verdict VALID, khoá holdout theo phiên
(`out/fc/bc/holdout.json`), weight correction ×2. `eval_checkpoint.py` so champion vs challenger trên holdout
và in `CANDIDATE_PASS`/`REJECT` + F1 từng nhóm action. Champion hiện tại: `out/fc/bc/policy_s3.pt`
(pointer `out/fc/bc/champion.json`).


## Ghi log phiên (schema v2)

Cả hai runner ghi chi tiết để train/analysis sau mỗi phiên:
- `play_bc_pad.py` (bot): `meta.json` (sha policy, gate, argv, thresholds_source) · `episode.jsonl` (i/t/buttons/lt/rt/lx/ly/gate/lat_ms) · `probs.jsonl` (21 sigmoid + stick thô) · `frames/NNNNNN.jpg` khớp chỉ số `i` · `hud/` (OCR) · `summary.json`.
- `record_pad.py` (người): `dataset.jsonl` (i/t/t_ns/buttons/lx/ly/lt/rt/raw/green_frac/dark/white) · `frames/` · `meta.json` (session_id, gate v3, argv).
- Ngưỡng mặc định 0.5; chỉ thử ngưỡng hiệu chuẩn khi truyền `--thresholds` tường minh (D-019).
- Capture-guard (mặc định ON; `--no-capture-guard` để tắt): mỗi frame quét z-order phía trên cửa sổ game —
  cửa sổ lạ che ≥0.5% diện tích (≥900 px) ⇒ CAPTURE_INVALID: không nhập input, không ghi frame/nhãn; hồi
  phục sau ≥5 frame sạch liên tiếp; stats vào meta/summary (D-23).
- Phase-skip (`--no-phase-skip` để tắt): màn chờ (vào sân/hiệp 2/replay) được tự bỏ qua bằng nút **A** (nút
  PASS trên pad; bàn phím = phím S) khi OCR khớp prompt hợp lệ + WAIT_CONFIRMED (prompt trùng 2 tick OCR liên
  tiếp); bằng chứng ở `phases/` + `phase_log.jsonl`, không bao giờ lẫn vào nhãn training.
  Bấm-1-lần rev2 (Sếp + GPT chốt 18/10, xem D-23): sau mỗi lần bấm KHÓA đến khi về sân HOẶC màn MỚI được xác
  nhận (2 tick liên tiếp, similarity < `PHASE_NEW_SIM`=0.55); kẹt > `PHASE_STALL_S`=30s → log `stuck` (KHÔNG
  tự bấm lại). Hiệu chuẩn trên log thật: cùng màn 0.82–0.91, màn khác 0.18–0.36.
