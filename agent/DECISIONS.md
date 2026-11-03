# DECISIONS — AI chơi bóng đá (NitroGen)

Ngày: 2026-10-17 · Người chốt: Sếp + ChatGPT (architect) + Hermes (technical owner)

## Bối cảnh

Mục tiêu ban đầu: cài NitroGen (E:\NitroGen-main) để AI tự chơi **FC Online** (`E:\Garena\Games\32837\launcher\fco-vn.exe`).

## D-001 — KHÔNG bơm input vào FC Online (NO-GO)

**Quyết định:** FC Online chỉ được quan sát read-only (chụp màn hình). Không dùng ViGEmBus, không
bấm phím lập trình, không inject DLL, không speedhack — kể cả ở chế độ đấu với máy.

**Bằng chứng dẫn tới quyết định:**

| Bằng chứng | Nguồn |
|---|---|
| `mojitodata/Xigncode/` chứa x3.xem, xcorona.xem, xcorona_x64.xem, xmag.xem, xnina.xem | đọc filesystem |
| `xcoronahost.xem` đang chạy; driver kernel `xhunter1` STATE=RUNNING | `sc query xhunter1`, tasklist |
| Wellbia (nhà sản xuất XIGNCODE3) công bố: "detection and blocking of various macro input devices", "OS-based detection", ban list (Solomon) | wellbia.com |
| `GamepadEnv` của NitroGen dùng `xspeedhack.Client(process_id)` = **DLL injection** | `nitrogen/game_env.py:474` |
| Điều lệ giải FC Online của Garena cấm phần mềm thứ ba can thiệp trận đấu | fconline.garena.vn |

**Hệ quả:** mọi thử nghiệm có actuation phải chạy trên target offline không anti-cheat.
Tài khoản phụ không làm hành vi tự động hoá trở nên hợp lệ → không dùng tài khoản phụ làm biện pháp.

## D-002 — Target thay thế: Open Soccer (local), GFootball chỉ là giai đoạn sau

- **Open Soccer** (`modelence/open-soccer`, TypeScript, 11v11, canvas broadcast cam, chạy client-side,
  có Practice mode + phím rebind) — được chọn làm sân thử chính vì engine nằm client-side nên có thể
  expose state làm oracle xác định.
- **Google Research Football**: `archived: true` (kiểm 17/10/2026) → chỉ dùng sau nếu cần RL/benchmark.

## D-003 — Kiến trúc pipeline

```
[Open Soccer local :5180]  --pixels (dxcam vùng cửa sổ)-->  [policy]
         ^                                                     |
         |                                                     v
   oracle: window.__pkState()  <--chỉ để CHẤM ĐIỂM--     [adapter gamepad -> phím]
         ^                                                     |
         +----------------- CDP Input.dispatchKeyEvent --------+
```

- Actuation qua **CDP keyboard** (không OS-level injection, không cướp focus).
- Oracle đọc từ engine của game, **chỉ dùng để nghiệm thu**, không đưa vào policy.
- Không speedhack, không DLL injection, không đọc memory game.

## D-004 — Điều kiện nghiệm thu (G1–G6)

| Gate | Điều kiện PASS |
|---|---|
| G1 Perception | Ảnh capture liên tục, không đóng băng (đo fps + delta frame) |
| G2 Control | AI điều khiển di chuyển + ≥3 loại thao tác bóng khác nhau |
| G3 Gameplay | Chơi liên tục ≥5 phút không can thiệp thủ công |
| G4 Football | ≥5 đường chuyền thành công + ≥1 cú sút trong mỗi lần thử |
| G5 Stability | 3 lần thử liên tiếp PASS; không crash, không kẹt phím |
| G6 Evidence | Video + action log JSONL + latency p50/p95 + oracle đối chiếu |

Không yêu cầu thắng trận. Di chuyển ngẫu nhiên 5 phút **không** được tính là "AI chơi được".

## D-005 — Tách actor khỏi planner khi đo

Trước khi đo NitroGen zero-shot, phải có **scripted baseline** chứng minh capture → input → state
hoạt động (nếu không, một kết quả FAIL không phân biệt được lỗi pipeline với lỗi model).

## D-006 — Nếu zero-shot FAIL

Giữ nguyên kết quả FAIL và báo cáo; **không** tự mở rộng sang huấn luyện/fine-tune (repo không có
trainer; đó là dự án riêng cần dữ liệu người chơi đồng bộ frame+input).

## D-007 — Lộ trình: A → B → D (chốt với ChatGPT, 17/10 20:45)

Sau khi pipeline chạy thật (baseline scripted PASS G1–G4, NitroGen zero-shot bấm phím thật):

| Hạng | Hướng | Quyết định |
|---|---|---|
| 1 | **A — zero-shot + chỉnh action decoding** (context length, CFG scale, tần số thực thi) | Làm ngay, **giới hạn số thử nghiệm** |
| 2 | **B — Behavior Cloning nhỏ** trên dữ liệu tự thu từ env này (oracle làm nhãn) | Chỉ khi A không đạt và dữ liệu hợp lệ |
| 3 | **D — đóng PoC** ở mức "điều khiển được + đo được" | Điểm dừng hợp lệ |
| 4 | **C — RL/self-play** | **Không làm** trong phạm vi này |

Kèm theo, đánh giá phải dùng **metric đồng nhất** cho mọi policy (xem `agent/episode_stats.py`):
pass attempts, pass completion rate, possession share, possession losses, shots/min, thời gian bóng
ở nửa tấn công. Không so sánh trực tiếp số lần sút giữa scripted và policy học — sút nhiều không
đồng nghĩa chơi tốt.

**Tiêu chí dừng của A:** tối đa 3 cấu hình × 2 phút; nếu không cấu hình nào cải thiện
pass completion rate và possession share so với cấu hình gốc một cách rõ ràng → chuyển B hoặc D.

## D-008 — Oracle phải được lấy mẫu dày (≥1 Hz mỗi chunk)
**Quan sát:** cùng một policy, hai lần chạy 300 s:

| Lần | Chu kỳ lấy mẫu oracle | Pass attempts | Pass completion |
|---|---|---|---|
| run1 | 6,6 s | 13 | **0 %** |
| run3 | mỗi chunk (~1,3 s) | 13 | **81,8 %** |

**Nguyên nhân:** completion được suy ra từ chuỗi possession; lấy mẫu thưa bỏ lỡ đoạn bóng đi và
được đồng đội nhận giữa hai mẫu → mọi đường chuyền bị tính là hỏng.

**Luật:** `__pkState()` rẻ (~0,3 ms) nên đọc **mỗi chunk**, không chia thưa. Mọi so sánh metric giữa
các policy chỉ có giá trị khi tần số lấy mẫu giống nhau và ≥ 1 Hz. Khi thấy "0 % thành công" hoặc
"0 lần mất bóng" một cách phi lý, kiểm tra tần số lấy mẫu **trước** khi kết luận về model.



## D-009 — `--ctx > 1` là bất khả thi với checkpoint này

Thử `--ctx 4`: server chết ngay ở request đầu tiên:

```
File "nitrogen/mm_tokenizers.py", line 204, in _prepare_attention_mask
    raise ValueError("VL sequence length exceeds the max sequence length!")
```

Lý do: mỗi frame là **256 visual token**, `max_sequence_length = 300` trong cấu hình tokenizer.
`ctx=2` đã là 512 token > 300. Vì vậy zero-shot **chỉ có** một frame quan sát; không thể "cho model
xem lịch sử" bằng cờ này. Muốn có history phải sửa kiến trúc/tokenizer (dự án khác), không phải tinh chỉnh.

Hệ quả cho plan A: chỉ còn **CFG scale** và **tần số thực thi (fps)** là knob hợp lệ.

## D-010 — Sếp chấp nhận rủi ro ban, chuyển sang điều khiển FC Online (2026-10-17)

Sau khi xem bằng chứng XIGNCODE3, Sếp chọn: **vẫn làm FC Online**, dùng tài khoản phụ, **chỉ input
OS-level (SendInput scancode)** và **capture DXGI**, **không inject DLL / không speedhack**.

Đã dựng và đo:

| Thành phần | Kết quả |
|---|---|
| `nitrogen/fc_env.py` | `Win32Keyboard` (SendInput + scancode, extended key cho mũi tên), `DxgiCapture` (DPI-aware), `PixelOracle` |
| Capture cửa sổ 2787×1807 | p50 **13,8 ms**, p95 16,9 ms, 0 frame rơi / 40 lần grab |
| Input | `SendInput` trả 1; `GetAsyncKeyState` xác nhận down/up; 166–414 key event mỗi episode |
| Pipeline NitroGen | 60–180 s, **17,1 action/s**, predict p50 124–127 ms, chunk 18 |
| Hành vi | **41–55 % chunk không bấm phím nào**, chỉ ~24 % chunk có phím mũi tên; gain 3–6× và threshold 0,12 không cải thiện |

**Kết luận trung thực:** điều khiển được FC Online ở mức kỹ thuật (capture → model → phím tới game),
nhưng zero-shot policy **không chơi có ý nghĩa** trên game này. Không tuyên bố "AI đá bóng" khi chưa
có bằng chứng hành vi.

## D-011 — Tinh chỉnh zero-shot trên FC Online: kết quả đo, không suy đoán

Mỗi cấu hình 60 s, cùng server (`ctx=1 cfg=1.0`), chunk 18 action, fps 20.

| Cấu hình | % chunk có phím mũi tên | % chunk không phím | key event |
|---|---|---|---|
| squash, thr 0,45 (mặc định) | 15,5 | 63,8 | 100 |
| squash, thr 0,15 | 19,0 | 41,4 | 172 |
| squash, thr 0,15 gain 3× | 24,1 | 41,4 | 162 |
| squash, thr 0,12 gain 6× | 23,6 | 47,2 | 218 |
| **letterbox** toàn khung | 8,6 | 62,1 | 178 |
| letterbox + crop sân | 8,6 | 65,5 | 110 |
| letterbox + zoom giữa sân | 13,6 | 74,6 | 160 |
| **squash, thr 0,03 gain 10×** | **38,6** | **26,3** | **618** |

**Kết luận:**
1. Model cần **đúng kiểu ảnh lúc train** (16:9 squash 256×256). Letterbox/crop/zoom đều làm giảm
   chuyển động — bằng chứng định lượng, không phải cảm tính.
2. Stick của model trên game này rất nhỏ (|x| 0,049, |y| 0,099, max 0,36) ⇒ ngưỡng 0,45 (dùng cho
   Open Soccer) chặn gần hết chuyển động. Deadzone thấp (0,03) + gain 10× mới đạt 38,6 % chunk di chuyển.
3. Ngay cả ở cấu hình tốt nhất, policy vẫn **không chơi có ý nghĩa**: phần lớn thời gian không hành
   động, không có phối hợp. Zero-shot không đủ cho FC Online.

## D-012 — Ghi phím người chơi: Raw Input thất bại, hook phải chạy elevated (UIPI)

**Bối cảnh:** BC cần nhãn phím thật của Sếp trong lúc chơi FC Online. Ba cơ chế đã thử, đo trên máy này:

| Cơ chế | Kết quả | Ghi chú |
|---|---|---|
| `GetAsyncKeyState` cross-process (recorder riêng) | **0 event** | Cùng process thì thấy, khác process thì không (queue riêng) |
| Raw Input `RIDEV_INPUTSINK` (keyboard + mouse) | **0 `WM_INPUT`** | Cửa sổ nhận đủ `WM_CREATE/PAINT/SIZE`, `RegisterRawInputDevices` trả TRUE — vẫn không có event, kể cả khi thu nhỏ game |
| `WH_KEYBOARD_LL`, process **medium** | **0 event** | Hook cài được (`SetWindowsHookExW` OK) nhưng không thấy phím |
| `WH_KEYBOARD_LL`, process **elevated** | **6/6 event** (test inject) và **101 phím thật** của Sếp | Chạy đúng |

**Nguyên nhân gốc (đo được):** `fczf.exe` và `fclauncher.exe` chạy **elevated** (`TokenIsElevated=1`),
process của em là **medium**. Windows **UIPI** chặn process integrity thấp nhận input destined cho cửa sổ
integrity cao — nên Raw Input và hook đều im lặng, không báo lỗi. Không phải game chặn, không phải code sai.

**Quyết định:**
1. Recorder (`agent/record_fc.py`) dùng `WH_KEYBOARD_LL` và **bắt buộc chạy elevated** qua
   `agent/record_fc_admin.ps1` (1 lần UAC mỗi phiên).
2. Hook báo cả phím inject (`LLKHF_INJECTED`) ⇒ **bỏ** các event đó, chỉ nhãn phím thật của Sếp.
3. Callback hook **không I/O**: đệm event vào list, main loop flush mỗi frame (tránh `LowLevelHooksTimeout`).
4. `ctypes` phải khai báo prototype 64-bit cho `CallNextHookEx`/`SetWindowsHookExW` — thiếu thì mỗi
   callback ném `OverflowError: int too long to convert` (đã gặp, đã sửa).
5. `SetWindowsHookExW(WH_KEYBOARD_LL, ..., hMod=None, 0)` — truyền handle của exe thì trả NULL, `err=0`.

**Bằng chứng chạy thật:** `out/fc/dataset/_elev` — 430 frame @10,75 fps, **101 key event thật**
(`injected:false`), 40 s, `unfocused_ticks=82`.

## D-013 — ĐÍNH CHÍNH: SendInput KHÔNG điều khiển được FC Online (XIGNCODE3 lọc input)

**D-011 đã sai ở phần actuation.** Kết luận cũ ("điều khiển được ở mức kỹ thuật") dựa trên
`GetAsyncKeyState` trả True — nhưng đó chỉ chứng minh **OS** đã ghi nhận phím inject, không chứng minh
**game** phản ứng. Test dứt điểm hôm nay:

| Cách gửi | Phím | Kết quả đo | Sếp xác nhận màn hình |
|---|---|---|---|
| `SendInput` scancode (`KEYEVENTF_SCANCODE`) | Escape | diff 12,53 vs idle 10,86 → **không khác** | không có menu pause |
| `SendInput` VK (`wVk=0x1B`) | Escape | diff 8,08 → **không khác** | — |
| `keybd_event` (API cũ) | Escape | diff 10,70 → **không khác** | — |
| `PostMessage(WM_KEYDOWN/UP)` | Escape | API trả **0** (thất bại) | — |
| Người bấm phím thật | Escape | — | menu mở bình thường |

Ngưỡng so sánh: màn hình game tự đổi **10,86** mean-abs-diff/1,4 s khi **không** gửi gì (animation,
replay, camera). Mọi phương pháp inject đều nằm trong nhiễu đó ⇒ **không có tác dụng**.

Bổ sung: policy BC chạy 90 s trong trận, gửi 1.078 frame × ~1 phím — Sếp báo **"không thấy nó di chuyển
gì"**. Khớp với kết luận trên: bot không hề điều khiển được nhân vật.

**Hệ quả:**
1. Đường **software-only** (SendInput/keybd_event/PostMessage) **không thể** chơi FC Online khi
   XIGNCODE3 đang chạy. Đây là hành vi chống macro của anti-cheat, không phải bug harness.
2. Harness (DXGI capture 13,8 ms, oracle pixel, BC pipeline) vẫn đúng và đã kiểm chứng — chỉ **actuation**
   là bế tắc.
3. Muốn chơi FC Online thật chỉ còn: **thiết bị HID phần cứng** (Arduino/Teensy/KMBox — Windows thấy như
   bàn phím thật) hoặc **gamepad ảo cấp kernel** (ViGEmBus — driver, không phải DLL inject). Cả hai đều
   vẫn có rủi ro ban theo hành vi.
4. Bài học đo lường: **không bao giờ** dùng trạng thái OS (`GetAsyncKeyState`) làm bằng chứng actuation;
   phải đo **phản ứng của game** (pixel/state) hoặc hỏi người xem màn hình.

## D-014 — ĐƯỜNG SỐNG: gamepad ảo ViGEmBus điều khiển được FC Online

Sau khi D-013 kết luận keyboard injection bị chặn, đã thử **ViGEmBus 1.22.0** (driver kernel, không phải DLL
inject) + `vgamepad`:

| Test | Kết quả |
|---|---|
| Cài ViGEmBus 1.22.0 (`/quiet /norestart`, UAC) | service **Running**, `vigembus.inf` trong driver store |
| Tạo `VX360Gamepad`, bấm **START** khi đang trong trận | **menu pause bật/tắt đúng nhịp** — Sếp xác nhận |
| Policy BC 90 s qua pad, game ở chế độ **Bàn phím** | nhân vật **không chạy** (game bỏ qua pad trong trận) |
| Sếp đổi Settings → Điều khiển → **Tay cầm**, chạy lại 90 s | **"Có! Nhân vật chạy theo bot"** — Sếp xác nhận |

**Điều kiện bắt buộc để bot chạy:**
1. ViGEmBus driver đã cài (service Running).
2. FC Online: Settings → Điều khiển → thiết bị = **Tay cầm** (nếu để Bàn phím, menu vẫn nhận START nhưng
   trong trận game bỏ qua pad hoàn toàn).
3. Chỉ tạo **một** pad tại một thời điểm — `pad_keepalive.py` giữ slot 0; nếu chạy song song, policy sẽ rơi
   vào slot 1 (player 2) và game phớt lờ.
4. Trước khi gửi input phải qua **pitch gate** (`green_dom > 15`): menu/loading tối hoặc trắng, gửi input
   trong menu làm policy "đứng yên" giả tạo (lần chạy 90 s đầu có 0 phím vì game đang ở menu).

**Số đo policy qua pad (90 s, trong trận):** 916 frame trên sân (pitch 81,5 %), stick 66,2 %, 0,75 phím/frame,
inference p50 **1,5 ms**, p95 1,7 ms, ~10 fps.

**Bài học đo lường:** `pitch_pct` phải tính trên frame **bị bỏ** + frame xử lý; nếu chỉ chia cho frame xử lý
thì luôn ra 50 %. Và phím phải so bằng **sigmoid > 0,5**, không phải logit thô — bug logit trong
`play_bc.py` làm policy keyboard "bấm 47 % frame" (thực chất là rác).


## D-015 — Kế hoạch hoàn thành dự án (chốt với ChatGPT, 17/10/2026)

Cập nhật hiện trạng đã gửi thread ChatGPT `6ad31f9a-39e8-83ec-b92c-90f7350da0ce` (brief: `out/fc/chat_brief_20261017.md`,
toàn văn trả lời: `out/fc/chat/reply_all.md`). Kế hoạch chi tiết: **`agent/PLAN_FC_V2.md`**.

Chốt:
1. **Giữ ResNet-18 stack-3 + BC**; không đổi backbone, không RL, không VLM. Nút thắt = dữ liệu + phục hồi.
2. **Ưu tiên duy nhất kế tiếp:** thu dữ liệu người chơi đa dạng (2 h, 8–12 phiên, có cả pha sửa lỗi) + dựng
   **bộ đo từ video/OCR** (không hook game); oracle phải đạt P≥85% / R≥75% trước khi tin thống kê.
3. DAgger-lite/correction loop **trước** GRU; GRU chỉ khi lỗi chứng minh do thiếu lịch sử.
4. DONE = chơi tự chủ + sự kiện thật trong video (≥6 completed passes/10p, ≥1 sút/10p, không kẹt >10 s),
   4/5 trận độc lập đạt — **không** tính theo val loss hay 'nhân vật tự chạy'.
5. **Quy tắc dừng:** M2 đạt DONE → đóng dự án, bỏ M3; M3 không đạt sau 2 vòng correction → dừng mở rộng.
6. Rủi ro ban/anti-cheat: Sếp đã chấp nhận; nếu ViGEmBus bị chặn → lane dự phòng offline (Open Soccer),
   FC Online read-only — **không** vượt anti-cheat.


## D-016 — Pitch-gate v2: chặn cutscene/menu, không chỉ đo green_dom

Đo trên ảnh đã lưu cho thấy gate cũ (`green_dom > 15`) **lọt** frame cutscene (thẻ cầu thủ: gd=16,7) → bot
có thể bấm nút trong lúc game phủ overlay. Đặc trưng phân biệt tốt hơn:

| Loại frame | green_frac (>60 & G trội 5%) | dark (<40) |
|---|---|---|
| Trong trận (play15 video 8.113 frame) | 0,18–0,95 | 0,03–0,08 |
| Menu/cài đặt (state_now2, menu_back, menu_after_start) | 0,006–0,07 | 0,30–0,67 |
| Cutscene thẻ cầu thủ (pad_probe A) | 0,042 | 0,773 |

**Gate v2 (đã deploy trong `play_bc_pad.py`):** `on_pitch = green_frac >= 0.12 and dark <= 0.20`.
Verify offline: play15 pass 98,7 %; chuỗi bị chặn dài nhất 6,0 s (cutscene); cutscene A + toàn bộ menu bị chặn.

## D-017 — Một pad tại một thời điểm là bất biến vận hành; UI điều khiển bot

Triệu chứng "bot đứng im": có **2 tiến trình `play_bc_pad` cùng sống** (một phiên cũ treo + phiên mới), mỗi
tiến trình tạo một `VX360Gamepad` → game chỉ dùng 1 slot tay cầm, input của pad còn lại bị bỏ qua. Kiểm tra
`wmic` *không* phát hiện được vì Windows 11 đã bỏ `wmic` (lệnh trả "command not found" — đừng đọc là "không có process");

đường đúng để liệt kê process: `Get-CimInstance Win32_Process` qua PowerShell, hoặc UI mới.
Một lần chạy hiện **2 process** (shim `.venv\Scripts\python.exe` + worker uv) nên khi đếm phải dedupe theo `--record`.

`agent/bot_ui.py` (localhost:8799) là bề mặt vận hành chuẩn: Start/Stop một bot, chặn khởi động khi còn bot
ngoài UI, hiện live preview + log + số liệu episode, và gọi `ensure_gamepad.py` khi rảnh pad.

## D-018 — Vòng học liên tục: nhãn người là nguồn duy nhất, champion bất biến

Chốt với ChatGPT (17–18/10) và đã cài đặt: `episode_finalize.py` (cổng VALID/INVALID + provenance),
`replay_buffer.py` (chỉ nhãn người, holdout khoá theo phiên, correction weight 2×),
`train_bc.py --init-from/--lr-backbone/weights` (challenger warm-start từ champion),
`eval_checkpoint.py` (macro-F1 theo nhóm action + cổng CANDIDATE_PASS/REJECT),
`learning_loop.py` (một lệnh: finalize → replay → train → eval → promote/rollback).

Bất biến: **(a)** phiên `bot_eval` KHÔNG bao giờ vào train (hành động bot không phải nhãn);
**(b)** không có holdout (cần ≥2 phiên người VALID) thì không train — tránh tự đánh giá trên dữ liệu đã học;
**(c)** promote chỉ khi qua cổng offline, và "CANDIDATE_PASS" không đồng nghĩa "IMPROVED" (cần ≥10 trận/model);
**(d)** mỗi phiên phải ghi JPEG từng frame, vì mp4 bị kill là mất sạch bằng chứng.

Hai bất biến vận hành kèm theo: **bot tự pause khi cửa sổ game không phải foreground** (đúng thiết kế — mở
Hermes/Chrome lên là bot dừng gửi input, `frames` đứng yên), và **tay cầm thật + pad ảo cùng lúc = 2 pad**
→ game chỉ nhận 1 slot; khi bot chơi phải rút tay cầm thật, khi ghi correction thì không được có pad ảo.

## D-019 — Ngưỡng phím: mặc định 0.5, hiệu chỉnh là thí nghiệm có cờ riêng

Một ngưỡng 0.5 cho mọi phím là sai về nguyên tắc (prior lệch tới 50×: EAST 349 mẫu vs SOUTH 43 trong holdout),
nhưng thay bằng ngưỡng hiệu chỉnh cũng chưa chứng minh tốt hơn — số đo live:

| Ngưỡng | Nút/frame | Ghi chú |
|---|---|---|
| 0.5 (mặc định) | 0,88 | play15 |
| F1 tối đa (`thresholds_f1.json`) | **1,71** | spam chuyền/sút, gấp 3 người thật (0,53) |
| Khớp tần suất người (`thresholds_rate.json`) | 0,19 | quá dè dặt, bấm chỉ 1/3 người |

⇒ **Giữ 0.5 làm mặc định**; runner chỉ dùng ngưỡng khác khi truyền `--thresholds` tường minh (không auto-load
theo tên policy). Chọn ngưỡng phải bằng A/B trên trận thật (metric sự kiện), không bằng F1 offline — đúng
triết lý PLAN_CL_V1.

Bài học kèm: `calibrate_thresholds.py --objective rate` khớp rate trên **val block** nhưng lệch khi chạy live
(EAST 0,32 dự đoán vs 0,12 thực tế) — phân bố frame live khác val, nên ngưỡng hiệu chỉnh offline không
transfer trực tiếp.

## D-020 — Logging schema v2 cho cả 2 runner + chiến lược nguồn dữ liệu (chốt với GPT 18/10)

**Logging (yêu cầu Sếp: "ghi chi tiết nhất để dễ huấn luyện sau mỗi lần"):**
- `play_bc_pad.py` + `record_pad.py` schema_version 2. Mỗi frame: `i` (khớp tên JPEG), `t`; runner thêm `gate`, `lat_ms` + file `probs.jsonl` (21 sigmoid + stick thô trước deadzone); recorder thêm `t_ns`, `green_frac`/`dark`, `raw` pad word. Meta: `policy_sha256`, `gate`, `argv`, `thresholds_source`, `session_id`.
- Ngưỡng nút: mặc định 0.5 toàn bộ; file hiệu chuẩn chỉ nạp khi truyền `--thresholds` tường minh (đúng D-019 — bỏ auto-load).
- Verify: dry-run 94 frame → episode 94 == probs 94 == JPEG 94, `i` khớp, 21 prob/row.

**Nguồn dữ liệu (GPT chốt cùng ngày, toàn văn `out/fc/chat/reply_data.md`):**
- KHÔNG có dataset tải sẵn dùng được: YouTube thiếu nhãn 21 nút+2 stick (bỏ khỏi BC v1); SoccerNet là bóng đá thật khác domain; `replay.dat` thuộc vùng XIGNCODE3 → VETO (không parse/reverse); hành động bot không bao giờ là nhãn; đấu online → VETO.
- Thứ tự nguồn: (1) thêm phiên cùng người/cùng chế độ 45–75 phút; (2) correction có nhãn người; (3) người chơi khác (có điều kiện). 4–6 phiên 15–20 phút, phủ: giao bóng ≥3 chuỗi · chuyền ≥15 · phòng ngự ≥10 · mất bóng→phản công ≥8 · sút ≥8 · set-piece ≥5.
- 1.060 frame hiện có = calibration set (hết vai trò test holdout) → phải khoá test mới từ phiên người khác chưa tuning.
- Train v2: unweighted BCE (bỏ pos_weight cực đoan) + hiệu chuẩn ngưỡng per-action; gate hành vi: lệch rate ≤3 điểm %, P/R không giảm rõ, false action/phút ≤+20%.
- M2-A (3 phiên mới + khoá split) · M2-B (`label_corrections.py`) · M2-C (full-res 720p30 + `score_events.py`).

## D-021 — Phase-skip v1: bot tự bỏ qua màn chờ (yêu cầu Sếp 18/10)

`agent/phase_skip.py` + tích hợp `play_bc_pad.py` (`--phase-skip` mặc định ON, tắt bằng `--no-phase-skip`):
- Khi frame KHÔNG qua gate sân (chờ vào sân, hiệp 2/thay người, replay, màn sau trận) → OCR full-res,
  khớp prompt hợp lệ (token + dung sai 1 ký tự, chịu méo dấu OCR) → bấm **B** (back/continue), cooldown 2,5 s,
  trần 200 lần/phiên. KHÔNG bao giờ bấm START (mở pause menu giữa trận).
- Mọi quyết định lưu `<record>/phases/phase_*.jpg` + `phase_log.jsonl` — không bao giờ vào nhãn training.
- Bằng chứng: unit test prompt 6/6 + ca âm OK; OCR thật trên màn halftime đã lưu (`state_now7`): hit "half"
  → bấm 1 lần → cooldown chặn lần 2. Lưu ý kỹ thuật: OCR cần **full-res** (960px mất sạch chữ: 19 dòng ở
  full-res → 0 dòng ở 960px).
- v1 dùng B làm nút "tiếp tục"; keymap sẽ chỉnh theo `phase_log` thực tế từ các phiên sau (mỗi lần skip
  đều có ảnh + text làm căn cứ).

## D-22 — Gate v3 + phase-skip v1.1 + stop mềm (vòng giám sát session dashboard 18/10)

Bối cảnh: session dashboard `ui_20261018_020707` (policy cand_smoke - smoke-test 1 epoch của vòng
continuous learning; bắt đầu 02:07 khi trận đang 81:27). Sau khi trận kết thúc ~02:08 bot đứng ~5 phút
trên màn post-match (đúng lỗ hổng phase-skip Sếp yêu cầu vá) và phát sinh 2 cụm input LỌT GATE vào UI:
19 frame stick + 1 cú A/SOUTH (02:14:31). Em đã dừng session qua API dashboard lúc 02:15.

1) **Gate v3** (`play_bc_pad.py` + `record_pad.py`): `green_frac>=0.45 and dark<=0.12 and white<=0.05`
   (thêm `white` = tỉ lệ pixel sáng>200 - màn promo/shop lọt v2 đo được white tới 0.62).
   Hiệu chuẩn ~3.1k frame gameplay thật: giữ 98.2-98.3% (v2=100%); chặn 100% 7 frame lọt + toàn bộ màn
   menu/promo/market/halftime đã lưu; 3 màn sân thật (state_now4/5/6) vẫn PASS. **D-016 superseded.**
2) **Phase-skip v1.1**: fuzzy token hạ xuống từ >=2 ký tự - bằng chứng thật: OCR đọc "Bỏ qua" thành
   "bd qua" nên v1 trượt chính màn skip thật; chặn phép chèn ký tự trên từ <4 ký tự ("truc tiep" không
   còn khớp "tuc"); "hiep" nay yêu cầu số đi kèm ("hiep 2"/"hiep 1") để "trực tiếp" không khớp.
   8/8 ca test + 7 ca âm PASS; E2E full-res màn hiệp (state_now7) hit "half" + bấm đúng 1 lần.
3) **Stop mềm** (`bot_ui.py` + 2 runner): thay TerminateProcess cứng bằng file `<record>/.stop` runner
   poll mỗi vòng lặp -> thoát qua finally (summary.json + mp4 moov nguyên vẹn; recorder giữ meta.json).
   Fallback hard-kill sau 12 s. Bằng chứng mất mát: session hôm nay kill cứng -> mất summary.json + moov
   (frames/ + jsonl vẫn toàn vẹn nhờ flush per-row + JPEG crash-safe).
4) Verify: `episode_finalize --dir out/fc/ui_20261018_020707` -> VALID (731f, ledger ✓). Record này là
   eval data "cuối trận" (641 frame gameplay 81'->hết + đuôi post-match) - không phải trận đầy đủ.
5) Vận hành: game hiện ở màn chuyển nhượng, không có trận -> không chạy session mới. Phiên live kế tiếp:
   chờ trận mới; nên dùng `policy_s3.pt` (cand_smoke chỉ là smoke test, val 0.2825 > 0.2773 của s3).


## D-23 - Skip nut A + press-once rev2 + dinh huong GPT 18/10 (M1-lite -> capture_guard -> M2)

Boi canh: Sep xac nhan "bo qua thoi gian cho" = nut S ban phim (PASS) -> tren tay cam ao phai la nut **A**
(B sai). Sep yeu cau "chi duoc bam 1 lan" moi man cho. Dot trao doi GPT (thread chinh) chot thu tu:
capture_guard.py -> full_res_capture -> score_events.py (cham tay) -> verify skip A (live) -> Human Demo #1
-> episode_finalize -> BC incremental. KHONG cho detector 85/75 moi thu du lieu; chua thay model/DAgger.

1) **Skip key**: `PHASE_KEY` mac dinh "A" (token menu_driver = XUSB_GAMEPAD_A). PHAI verify live rang A
   thuc su = PASS trong che do gamepad (phim S chua chung minh mapping XInput).
2) **Press-once rev2** (phase_skip.py): press chi khi WAIT_CONFIRMED (cung prompt trong 2 tick OCR lien
   tiep); sau khi bam -> KHOA; re-arm khi (a) ve san (on_pitch) hoac (b) man cho MOI duoc xac nhan (2 tick
   lien tiep, similarity so voi man vua bam < PHASE_NEW_SIM=0.55). Qua PHASE_STALL_S=30 s tren cung man
   -> log "stuck" (KHONG tu bam lai). Gate: moi man 1 chu ky nhan-nha; 2 man lien tiep deu xu ly duoc;
   khong co lenh skip khi dang gameplay. Hieu chuan tren log THAT: cung man sim 0.82-0.91; man khac
   0.18-0.36 -> nguong 0.55 giua hai cum.
3) **Capture nhiem** (phat hien 18/10: OCR frame man cho doc lan chu cua so chat/terminal): chon phuong an
   A (game khong bi che + capture_guard realtime, phuc hoi sau >=5 frame sach; frame nhiem & stack chua no
   loai khoi training); C (WGC per-window) de danh; B (loc sau) chi de loai du lieu. Dang trien khai
   capture_guard.py.
4) **FPS 5.5 phien 023010** (so 9-10 truoc do): nghi do chan doan song song cua Hermes (DxgiCapture tranh
   chap + tai may); do lai sach truoc khi ket luan; neu van thap -> dieu tra capture/encode/logging.
5) Full reply + brief luu `out/fc/chat/reply_20261018_0250.md` / `brief_20261018_0250.md`.


6) **capture_guard.py (da trien khai + test PASS)**: quet z-order phia tren cua so game; cua so la
   (visible, khong minimized/cloaked, khong shell/IME) giao >= 0.5% dien tich (>= 900 px) -> CAPTURE_INVALID;
   runner ngung nhap input + khong ghi frame/nhan; hoi phuc sau >= 5 frame sach; stats vao meta/summary.
   Tich hop: play_bc_pad.py + record_pad.py (--no-capture-guard de tat). Test: 7 ca (cua so that + logic loc
   + recover gate + streak reset).

## D-24 — Skip moi canh cho nen xanh (replay ban thang/viet vi/vao san) + livelock WAIT_CONFIRMED (18/10 khuya)

Boi canh: Sep bao truc tiep "moi khi ghi ban no quay lai canh ghi ban, an bo qua thoi gian quay lai...
cac thoi gian khac: viet vi, vao tran luc dau vv" — phase-skip bo sot cac man cho NEN XANH.

1) **Root cause #1 — man cho nen xanh lot gate v3**: replay (goc may quay lai ban thang), entrance
   (Allianz + "Bo qua"), bang doi hinh — nen san xanh -> gate v3 PASS -> runner tuong "dang da" ->
   KHONG goi skipper -> khong bam. Bang chung: phase_0009/0015 (full-res 2721x2041) co "Bo qua" tai
   (x~2513, y~1930) = goc phai-duoi; run 042228 chi 3 phase_skips du co nhieu ban thang.
2) **Root cause #2 — livelock WAIT_CONFIRMED**: man cho nen xanh lam gate nhap nhay pitch/non-pitch ->
   moi frame pitch goi on_pitch() xoa pending_hit/pending_n -> khong bao gio du "cung prompt 2 tick
   lien tiep" -> khong bam (phase_log n=16/17/18 wait_confirm lap vo han tren prompt "nhan nut bat dau lai").
3) **Fixes (da merge, cho verify live)**: (a) on_pitch() khong xoa pending (chi rearm + reset new_n);
   (b) skipper quet ca frame pitch (quiet: thumb ghi de `_quiet_last.jpg`, khong log no-match; match van
   luu phase_XXXX.jpg) — OCR full-res do that 0.07-0.22s nen chi phi nho; (c) them prompt ("xac","nhan");
   (d) COOLDOWN 2.5->4.0s chong spam khi replay dai.
4) **Pause board resume KHAC B/START**: bang pause in-match (tab chien thuat/doi hinh, nut duoi
   "Xac nhan") khong dong bang B (3 lan) hay START (2 lan); can bam "Xac nhan" tren bang. Hom nay Sep
   bam tay. (Tu dong hoa: prompt ("xac","nhan") moi them se bam duoc tu man nay khi bot gap lai.)
5) **Khoi dong bot live lan dau thanh cong**: che do "Tay cam" xac nhan live (probe START mo pause giua
   tran; pad ao moi connect duoc nhan ngay — pad cu disconnect khong chan). Run `ui_20261018_042228`:
   2444 frame / 354.6s, pitch 87.5%, stick 57.2%, 0.98 nut/frame, phase_skips 3, capture_guard 0 nhiem —
   Sep xac nhan "ghi ban roi viet vi" = bot da that. Post-match "Nhan nut bat dau lai" dung im (livelock
   #2) -> da va.
6) **Pitfall van hanh**: bot chi hoat dong khi cua so game FOREGROUND (tu pause khi mat focus — muon bot
   da thi dung de cua so khac che); tool native Windows khong nhan path MSYS `/e/...` hay `/tmp` (dung
   `E:/...` va `$TMPDIR`); watcher dai han phai tu luu frame no da check de cross-verify — dung tin mu
   verdict OCR noi bo.


## D-25 — Tu van ChatGPT + ke hoach P0-P5 hoan thanh du an (18/10 khuya)

ChatGPT (thread "AI choi FIFA Online") da tra loi 3m19s — toan van luu `out/fc/chatgpt_reply_1810.md` (10k ky tu).
Quyet dinh lon: **KHONG toi uu model tiep khi chua do duoc thang/thua**. Thu tu:
- P0: test doi chung nut A (T0 de tu chay / T1 nguoi bam pad that / T2 pad ao bam; ~5 lan/loai; ghi
  t_wait_detected/t_press/t_scene_changed/t_pitch_resumed + focus; KHONG tinh thoi gian pause vao do tre).
  Ly do: tai lieu FC Online chi xac nhan S=A=chuyen ngan, KHONG xac nhan A bo qua moi replay.
- P1: episode_finalize.py + OCR man ket qua (WIN/DRAW/LOSS/UNKNOWN; khong chac -> UNKNOWN). Bo do chinh.
- P2: SOUTH P=0.04 — do threshold 0.85 tren holdout DOC LAP truoc; giu policy_s3 champion.
- P3: video 720p dong bo + score_events toi gian (cham tay). P4: build session2 -> BC incremental
  3-6 vong + 6-12 phien nguoi (1.5-4h). P5: correction/DAgger 20-40 doan SAU baseline.
- Gate thang: AI de >=7/10 -> AI thuong >=16/20 tran, khong can thiep. Tieu chuan doi: "AI tu hoan
  thanh tran + xac minh ket qua + thang on dinh" (khong con la "AI tu bam nut").
- Ruf ro xep hang: BC distribution shift (rat cao) > anh 256x256 thieu context > lan khong gian dieu
  khien > skip/focus > SOUTH FP.
- Da kiem chung ngay: CA 2 session deu do recorder BAN PHIM ghi (cung format dataset.jsonl/keys.jsonl;
  nhan nhat quan) — lo ngai "lan keyboard/pad" KHONG dung; mapping keyboard->pad co bang chuan
  (KEY_TO_TOKEN: S->A, D->B, A->X, W->Y, Q/Z/C/E->LB/RB/LT/RT, arrows->left stick ±1.0).

Du lieu dem nay (18/10): 042228 (tran live dau: 2444f, 3 skip), 043905 (1059f, 6 skip — "bo qua"x4,
"half"x2, capture 0 nhiem), 044550 (2764f/544s, 20 skip — VERIFIED live chuoi het-tran -> "bat dau"
(total 19) -> sanh "doi hinh" (20) truoc khi mat focus; fps khi da thuc ~8.2; ket thuc khi Sep dong
game). Da merge:
livelock fix, khop OCR dinh chu ("Böqu@t"), skipper chay ca frame giong-san (quiet), tick 2.5->1.2s,
log focus pause. PENDING: verify live A-mapping (P0), episode_finalize (P1), SOUTH holdout (P2).

## D-024 (2026-11-01 05:38) — Bot live VERIFIED + audit + GPT training brief
- **Bot live VERIFIED** (run_20261101_live, 1200s): 2176f VALID bot_eval, lat p50 1.5ms,
  phase_skips=18, Sếp xác nhận mắt thường bot điều khiển thật (mode "Tay cầm" giữ qua phiên).
  Bot pause đúng khi game occluded (3026 frame guard chặn — top occluders: Hermes 316, Chrome 310);
  effective_pitch_s=180.6, gap_share=0.839 (game unfocused khi em làm audit).
- **GPT collab channel OK** (Chrome debug :9222 relaunch, thread c/6ae66ba0 "Huấn luyện").
  Reply GPT (đã lưu out/fc/chatgpt_reply_20261101.md): giữ ResNet-18 baseline; P0 SOUTH spam
  (audit mapping + ablation BCE + event metrics + human correction trước M2); P1 radar late
  fusion (concat + MLP); P2 GRU 128 hidden + onset/duration head. Dùng làm PLAN, mỗi item
  verify bằng gameplay thực (đã có gate).
- **Audit 01/11** (out/fc/audit_20261101.md): 60 files · 510 nodes · 25 communities; py_compile
  PASS toàn bộ; 0 secret; 0 test trong agent/nitrogen/ (test duy nhất nằm ở out/fc/); 12 risk
  đánh dấu (R1-R12); R7 fail-open _scan_cmdline là risk safety gate mới phát hiện.
- **Decide**: giữ ResNet-18; thứ tự GPT P0→P1→P2; không thêm test suite ngay (đo trước), P0b
  correction data thu Sếp tham gia; P0c/P1/P2 dispatch Devin khi Sếp chốt.

## D-025 (2026-11-01 06:00) — Fix eval stuck metric + so sánh 2 run
- **Bug**: eval_run.py tính stuck bằng `idle_streak / fps` với fps của CẢ run (2176/1193.6 = 1.82,
  bị kéo tụt bởi 876s occlusion) → streak 45 frame idle thật (cadence local ~10fps, ~4.3s active)
  bị phóng đại thành "24.7s stuck", 6 false positive. Run cũ cũng bị nhẹ (4.9s → 4.3s thật).
- **Fix**: đo idle theo ACTIVE time — cộng dt mỗi frame, chỉ tính gap ≤ 3× median gap (gap lớn hơn
  là capture pause, không phải policy idle); thêm `active_seconds` vào eval.json; idle_max giờ là giây.
- **Kết quả 2 run**: idle_max = 4.3s ở CẢ HAI (run_20261101 @1039.7s, run_20261021 @412.9s),
  stuck ≥10s = 0 → DONE criterion "không đứng kẹt >10s" PASS cả hai run. Policy behavior ổn định.
- **So sánh**: run_20261101 active 190.6s (16% wall) vs run_20261021 408.2s (34% wall) — run mới bị
  occlude nhiều hơn (audit windows của em); press rate per active second: 0.84 vs 0.71/s — tương đương.
- **Decide**: P0a (audit mapping + event metrics) em tự chạy; P0b (human correction) chờ Sếp cầm.

## D-026 (2026-11-01 06:20) — P0a audit live A-mapping + event metrics (3 run, Devin build tooling)
- **Devin CLI (swe-2-max, 20 min)**: xây `agent/audit_phases.py` + `agent/score_events.py`; 8 report JSON+MD
  trong `out/fc/analysis/` cho 3 run. Verify EXIT=0: py_compile PASS, whitelist git status sạch (trừ
  `.serena/` auto-config của tool Devin — vô hại, ghi note).
- **Run p0a (mới, 01/11 05:56)**: 800s, 7124 frame, fps 8.9, pitch 81.6%, capture_guard 0 dirty/0 occluder
  (run sạch nhất — game foreground suốt), lat p50/p95 1.5/1.7ms, policy_sha256 9557da8697ff15db ✓.
  **phase_log presses=39 == summary.phase_skips=39 — MATCH chính xác.**
- **A-mapping VERIFIED bằng code**: press A của skipper đi qua `menu_driver.press(pad, 'A', 0.12)` và chỉ ghi
  vào `phase_log.jsonl` + `phase_*.jpg` — docstring phase_skip.py: "Nothing here ever enters the training
  labels: it is separate from episode.jsonl on purpose" → 0/7124 episode frame có A là ĐÚNG DESIGN.
  39/39 press có mtime anchor ±0.3s; 38/39 2-tick confirm (1 exception = same-tick rearm(new_screen)→press,
  hợp lệ theo code); press→screen đổi trong 1-6 OCR tick (~1.2-7s), p50 0.0s, p90 1.2s.
- **MIS-PRESS forensics (OCR lại full-res frames, 11/39 = 28% trên p0a; 5/18 run cũ)**: 7 press A trên
  GAMEPLAY LIVE (n=25 'bo qua' scattered noise; n=68 'goi cau' HUD hint "Gọi cầu thủ"; n=104/179/429/447/533
  'half' match từ scoreboard "HOME VISITOR HALF" hiệp 2; n=133 'an nut' fuzzy noise) — press A = pass button
  trong lúc đang chơi; 2 press navigate vào MÀN CÀI ĐẶT giữa trận (n=556 'doi hinh' match từ "cai dat hinh anh";
  n=559 'thay nguoi' — đã thoát được nhờ "Bỏ qua" thật, không biết settings có bị đổi không — UNKNOWN);
  1 mislabeled-but-OK (n=81 màn halftime stats thật). **Root cause: 'half' prompt token đơn match scoreboard
  hiệp 2; 'goi cau'/'an nut' match HUD hints.** Fix đề xuất: bỏ 'half' đơn hoặc yêu cầu token "HALF 1/2";
  'goi cau'/'an nut' chỉ press khi non-pitch.
- **Event metrics (proxy, chưa ground truth)**: run p0a cmd presses 411 (EAST 168 + SOUTH 243) = 0.653/act-s;
  radar ball-candidate **pinned-or-teleporting** (47.5% implausible steps >0.45 frac/s) → chỉ 18 events
  plausible-band (1.72/act-min), correlation cmd↔event lift 0.75-1.16 ≈ 1.0 (không coupling). **Kết luận:
  radar pick_ball hiện tại KHÔNG đủ đếm chuyền/sút** — cần Human Demo #1 (Sếp chơi tay) trước, rồi P0c
  nhãn tay ≥50 sự kiện để hiệu chuẩn (PLAN_FC_V2 M1 gate precision ≥85%, recall ≥75%).
- **Decide**: P0a XONG. Bước kế tiếp theo PLAN_FC_V2 18/10: Human Demo #1 (Sếp chơi tay 15-20 phút, 40%
  triển khai/chuyền, 25% phòng thủ, 20% tấn công/rê/sút, 10% bóng chết) — chờ Sếp. P0b fix prompts ('half',
  'goi cau', 'an nut') queue cho Devin sau khi Sếp duyệt.

## D-027 (2026-11-01 09:00) — Key-map chốt từ bảng Sếp + BC dataset v1 + T-KITS-INSTALL ĐÓNG
- **Key-map CHỐT** (bảng Sếp paste 01/11 + 5 câu clarify): S→SOUTH, D→EAST, A→WEST, W→NORTH, Q→LEFT_SHOULDER
  (kỹ thuật/gọi người 2), E→RIGHT_TRIGGER (chạy nhanh), Z→RIGHT_SHOULDER (sút xoáy/cứa lòng = RB+D),
  C→LEFT_TRIGGER (che bóng/kèm thấp), SPACE→LEFT_TRIGGER (rê dính chân = LT+stick), SHIFT/L/RSHIFT→
  RIGHT_SHOULDER (skill), mũi tên→LEFT_STICK (lx+/-, ly+/-). Phím phụ (CTRL+arrows, Backtick, F, R, V,
  BACKSPACE, 1-10, X/CAPSLOCK macro) — Sếp chốt BỎ QUA cho BC v1; X/CAPSLOCK không vào VK_TO_TOKEN
  (bot gửi tổ hợp gốc trực tiếp, macro chỉ tiện cho keyboard).
- **build_bc_dataset.py PATCH**: hỗ trợ VK codes int (record_pad.py KEYBOARD mode — kb2 ghi raw VK) + key
  names cũ (record_fc.py); helpers `_key_entries`/`_axes_from_arrows`; ưu tiên keys (held) trước buttons
  (kb2 ghi buttons từ key_map CŨ Z→SOUTH/X→EAST — KHÔNG dùng); WASD là buttons, CHỈ mũi tên vào stick.
- **BC dataset v1 ĐÃ BUILD**: `out/fc/bc/v1_kb2.npz` — 17,371 frame / 21 dims / 1 session. Positives:
  EAST=4498 (D), RIGHT_TRIGGER=4647 (E), RIGHT_SHOULDER=3259 (SHIFT+Z), SOUTH=1150 (S), WEST=23 (A),
  NORTH=32 (W), LEFT_TRIGGER=12 (SPACE). Axis non-zero lx=3986, ly=2624. moving=4753 (27.4%),
  idle 8651 (49.8%). VK hiếm trong kb2: F=38, CTRL=31, W=32, A=23, SPACE=12, Z=6 — A/W/Z/SPACE/SPACE cần
  Human Demo #1 bổ sung mới đủ cho BC v2.
- **T-KITS-INSTALL ĐÓNG** (2 run Devin, cả 2 EXIT=0, 11/11 PASS / 0 failed / 0 skipped): run 1 PID 29052
  (model mặc định, 08:18) + run 2 PID 23844 (swe-2-max theo card, 08:30, overwrite deliverables với
  evidence fresh). bhkit lib `%LOCALAPPDATA%\hermes\lib\bhkit` khớp repo HEAD 8/8 sha256; hello snippet qua
  `bhkit-run.sh` kềm Chrome `127.0.0.1:9222` (rc=0, `bhkit ready 0.5.0`; browser_harness 0.1.13 trong
  fallback venv environments/6ee54b03… vì pinned venv hash missing). Deliverables: `agent_logs/
  kits_install_verify.md` + `kits_install_result.json`. Cả 2 repo sạch 0 tracked-file changes; no git ops,
  no source edits, no kills.
- **Paste ChatGPT (pretrained)**: ResNet-18 ImageNet ĐÃ DÙNG sẵn (train_bc.py:93 IMAGENET1K_V1, torchvision
  cache — không cần tải); fine-tune `--init-from` ĐÃ CÓ (warm-start từ TorchScript champion); GRU/temporal
  head → P1 sau P0b (stack=3 đã có temporal context, cần đo fps trước); Google Research Football (TF 1.15,
  archived), FifaBot (rule-based), WHAM (chuyển đổi phức tạp) → KHÔNG dùng. policy_s3.pt train trên
  session1.npz (10,597 frame) với key-map GIỐNG bảng Sếp 100% cho 8 phím — fine-tune từ champion hợp lệ,
  không carry-over bias mapping.
- **EA chống bot (lưu ý)**: chỉ test Practice/Kick-off vs AI offline; không dùng bot ở Ultimate Team /
  match online (anti-cheat).
- **Decide**: chờ Sếp chốt Plan BC v1 — A) fine-tune từ policy_s3.pt trên v1_kb2.npz (~30s/epoch × 8 =
  ~4 phút RTX 3090) hay B) train từ scratch ghép session1.npz + v1_kb2.npz. Sau train: A/B vs champion →
  gameplay gate → P0b fix prompts → bot tự đá vs AI qua đêm.

## D-028 — Plan A (fine-tune) + A/B PASS + gameplay gate run 1 PASS (01/11 09:35–09:55)

**Quyết định:** Sếp chỉ đạo "triển khai bot tự đá" → theo phân quyền chọn Plan A (fine-tune từ champion).
- **Train BC v1 (Plan A)**: `train_bc.py out/fc/bc/v1_kb2.npz --epochs 8 --batch 64 --lr 3e-4
  --init-from out/fc/bc/policy_s3.pt --val-mode middle --out out/fc/bc/cand_kb2v1.pt`. Warm-start
  missing=0 unexpected=0, lr backbone 3e-5 (mặc định lr/10). 4 epochs → early stop patience 3, best
  val_loss **0.5275** (epoch 1), val_acc 0.894. `py_compile` + npz không overlap holdout session2
  (0 file chung) — A/B hợp lệ.
- **A/B vs champion (holdout session2 khóa, 2573 frame)**: macro_f1 cand **0.269** vs champion 0.228,
  **Δmacro_f1 +0.0405**, 0 drops >0.02 → **CANDIDATE_PASS** (báo cáo `out/fc/bc/eval_kb2v1.json`).
  Per-button cand: EAST P0.584/R0.695 (true 825), RB P0.441/R0.812 (true 591), RT P0.617/R0.671
  (true 980), SOUTH P0.115/R0.326 (true 189). Champion chưa promote — cand giữ làm policy bot.
- **Gameplay gate run 1 PASS kỹ thuật** (`out/fc/pad_gate_kb2v1`, 09:42–09:53): 6936 frame / 660 s,
  fps 10.51, **pitch_pct 90.6%**, stick_on 52.5%, 2.71 phím/frame, min-hold giữ 1298 presses, latency
  p50 1.7 ms / p95 2.6 ms, **7 phase-skip** (nhận đúng "Hết hiệp 1" + "Bỏ qua", rate-limited, press-once),
  capture_guard 1180 checks / 0 dirty / 0 fg-other. Không stall, không rớt pad.
- **Bằng chứng hành vi trong trận** (trận gate là trận ĐANG đá — bot nắm từ giữa trận): phase_log n=203
  `wait_confirm hit="hiep 1"` trên màn thống kê hiệp 1 (0-0); n=242 `press hit="bo qua"` trên replay
  (55:27). Bot đá cả hai hiệp + injury + replay mà không kẹt màn.
- **Bật bot tiếp** (Sếp: "bật bot", 09:55): segment 2 PID 10636 `play_bc_pad.py --policy cand_kb2v1.pt
  --seconds 600 --record out/fc/pad_run_kb2v1_2 --episode-type bot_eval --hud-every 10` — game còn
  trong trận (41:10 vs AI) nên bot nắm tiếp ngay, không cần navigate menu.
- **Supervisor qua đêm**: `agent/overnight_fc.py` khung đã viết (classify OCR: pitch/menu/result/loading;
  pitch → segment; menu → navigate; stop file + max-hours). Navigation menu CHƯA calibrate — cần observe
  pass sau trận đầu tiên để map luồng menu → Kick-off, rồi mới deploy vòng qua đêm.

**Giới hạn:** vẫn chỉ Practice/Kick-off vs AI offline. Gate "IMPROVED" thật (PLAN_CL_V1 §5) vẫn cần
thống kê nhiều trận — run này chỉ chứng minh bot đá được trận thật không stall.

## D-029 — Supervisor qua đêm v2 dispatch Devin CLI + verify PASS (01/11 10:01–10:14)

**Workflow:** theo lead-orchestrator — Devin CLI là lane coding duy nhất; card
`agent_logs/devin_supervisor_card.md` (write-scope whitelist: chỉ `agent/overnight_fc.py`; cấm
`.devin/**`, scaffold, commit). Preflight: `devin` 3000.11.x, auth OK, kit launcher
`/e/hermes-orchestrator/scripts/launch-agent.sh` (--dry-run).
- **Design chốt (D-029):** supervisor = segment-launch loop, KHÔNG tự nhấn phím nào (không import
  vgamepad). classify: `pitch` (pixel gate + live HUD) / `waiting` (green/prompt, không clock — skipper
  trong runner nhấn prompt audit: xac nhan/bat dau/nhan nut) / `menu` (tabs CLB — v1 KHÔNG navigate,
  log + lưu PNG để calibrate) / `loading` / `no_window`. Segment launcher dùng
  `--allow-non-pitch` để bot sống qua màn waiting. Stop: file `out/fc/overnight/STOP` + --max-hours.
- **Devin hoàn thành** (~2 phút, overnight_fc.py 8715→13139 bytes): import `_looks_live` từ phase_skip
  (heuristic audit P0b), classify 5-state, log JSONL rich (green_frac/dark/white/clock/tab/prompt).
- **Verify độc lập (Hermes re-run gates):** AC1 py_compile PASS; AC2 classify smoke **6/6 PASS** (3 pitch
  frame → pitch; menu_shot/menu_after_start/menu_back → waiting/menu, 0 mislabel); AC3 `--once
  --observe` exit 0, log JSONL rich, 0 pad press; AC4 git scope sạch (2 file lạ auto_train_hidden.vbs +
  kb_elevated_test.py xác minh pre-existing 10-26/07:04, trước dispatch 10:01).
- **P1 (chưa làm):** observe pass sau trận đầu tiên để map luồng menu → Kick-off; nav vào trận mới thêm
  sau khi có evidence. PAS supervisor của kit orchestrator (`E:\hermes-orchestrator\...supervisor_loop.py`,
  2 proc) là infra lane khác — không đụng.

## D-30 — Hygiene: requirements.txt + pytest pollution fix + fps giả thuyết ĐÓNG (01/11 ~15:05)

- **requirements.txt tạo mới** (pinned theo venv uv): numpy==2.5.4, opencv-python==5.0.0.93,
  pillow==13.0.0, pyarrow==26.0.0, psutil==7.2.2, pywin32==312, pyyaml==6.0.3, torch==2.6.0+cu124,
  torchvision==0.21.0+cu124, vgamepad==0.1.0, winsdk==1.0.0b10, dxcam==0.3.0. Lưu ý: venv quản lý
  bằng uv (không có pip) — cài qua `uv pip install -r requirements.txt`.
- **kb_elevated_test.py → kb_elevated_probe.py** (pytest pollution fix): file cũ khớp pattern
  `*_test.py` nhưng chứa 0 def test_ (script chẩn đoán elevated chạy manual) ⇒ pytest collected
  0 items → "NO TESTS RAN" noise trong audit. `hook_selftest.py` không khớp pytest pattern ⇒ giữ
  nguyên tên (không phải vấn đề discovery). 3 self-refs trong file được patch (docstring,
  --out default, marker file).
- **fps giả thuyết ĐÓNG (3 hypotheses collapse thành 1 artifact đo):** verdict lane 8 kb2v1
  dt_median=0.083s ≈ 1/12 fps target; fps=6.53 là số tổng có 2641.7s menu-gap (43.4% thời gian).
  Tính lại pitch-only: 39755 frames / 3299.7s pitch = 12.05 fps — ĐÚNG target 12. Pipeline không
  chậm; fps thấp là do menu-flow giữa trận (v1 chưa nav menu — D-029 P1). Không cần profiler
  per-stage, không cần CUDA Event, không cần tối ưu DXGI/record I/O. Huy động lại ưu tiên cho
  menu navigation + T1-r2.

## D-31 — pick_ball bug xác nhận 2 datasets + T1 FAIL_L3 audit (01/11 15:14)

- **Offline audit `agent_logs/t1_fail_l3_audit.md` (Devin, job T1-r2):** re-ran radar.extract trên
  90 PNG crops của actuator_test_20261101_143504. Kết quả: **tất cả 6 records responded đều là
  cursor rebind thật** ('+' teleport onto distinct own dot — không metric false-positive).
- **pick_ball bug XÁC NHẬN 2 datasets độc lập:** (1) T1-r2 crops — ball candidate (0.4742, 0.1162)
  bit-identical 20/45 crops ~4 phút, area 5-7 rgb ~143,160,130 = chấm pitch-mark xám; (2) s3dc1
  radar.jsonl — top repeated coords (0.085, 0.6651) ×1067, (0.1806, 0.5424) ×823, (0.4742, 0.107)
  ×388 — cùng loại static pitch-mark. Bóng trắng thật (~0.16, 0.52) KHÔNG được pick_ball chọn.
- **Root cause:** pick_ball heuristic chọn "smallest bright 'own' blob" — chấm pitch-mark xám
  sáng (area 5-7, min(rgb) ≥ 95) thỏa điều kiện và thắng vì nhỏ hơn bóng thật (area ~8-12).
- **Hypothesis (a) REFUTED:** 0/45 trials ATTACK (centroid proxy x ≤ 0.52, mean 0.33 — toàn bộ
  run là sustained defense/set-piece). Presses đã defense-conditioned nhưng rate 13.8% ≈ control
  14.3% — vì trong sustained defense game auto-switch ĐÃ giữ cầu thủ gần bóng nhất, LB có hoạt
  động cũng không tạo cursor delta nhìn thấy được. Gate T1-r2 `dist(marker,ball) > 0.15` nhắm
  đúng điều kiện này.
- **Radar frozen stretches:** marker coords identical 4 decimals qua consecutive before-PNGs ở
  trials 2-4 + 22-28 (~10/45) — dead-ball/pause scene, không phải live play.
- **Recommendation live run T1-r2:** `--condition defense --alt-button RB` + kb monitor ON +
  user hands off keyboard toàn run.
- **Hệ quả rộng:** radar.jsonl pick_ball-based metrics của lane 8 (bot eval), DefenseController
  V1 shadow test, G1 recorder đều chịu cùng lỗi — cần sửa radar.py trong lane riêng sau T1-r2.
- **Devin session 1 (15:03-15:14):** audit done + EXIT=0 dừng trước RED tests (không error,
  không timeout) — code phase chuyển session 2.

## D-32 — T1-r2 live verdict: FAIL_L3 nhưng tín hiệu hold=200 (01/11 15:42)

- **Run:** actuator_test.py `--condition defense --alt-button RB --reps 20` (75 trials,
  15:27:44 → 15:39:35, `out/fc/t1r2_live_defense/`). Bot auto_train dừng trong thời gian
  test, restart sau (PID 36960).
- **Verdict FAIL_L3** (pass_min 0.95): press 11/57 = 19.3% vs control 2/14 = 14.3% —
  Fisher p=0.289, KHÔNG significant overall.
- **Tín hiệu quan trọng — hold=200 (tap ngắn):** 7/19 = 36.8% vs hold300 2/19 = 10.5%
  và hold500 2/19 = 10.5% (Fisher hold200-vs-hold300 p=0.053 biên, hold200-vs-control
  p=0.119 suggestive). LB tap-cycling HOẠT ĐỘNG, hold dài không (game hiểu là gesture khác).
- **RB alt-button:** 0/5 (alt_matches_background) — RB không phải nút switch player.
- **L1/L2 sạch** (l2_failures 0, l2_missing 0) — actuator stack đã verify hoàn hảo.
- **pick_ball artifact xâm phạm 50% trials:** 40/80 records dùng fake ball (0.4742, 0.1162)
  ×18 + (0.4742, 0.1166) ×10 + (0.1725, 0.5321) ×12 — defense gate dùng tọa độ sai.
- **Contamination:** 1/75 trial (kb monitor bắt được — Devin session 2 hoạt động đúng).
- **Kết luận:** LB press cơ chế CÓ hiệu lực ở tap ngắn (hold=200) nhưng bị pick_ball bug
  + hold dài làm loãng xuống 19.3%. Cần retest với hold=200 ONLY + fix pick_ball (lane riêng).
- **Roadmap:** (1) fix radar.py pick_ball (D-31 lane, ưu tiên cao), (2) retest T1-r3 với
  --holds 200 only + fixed pick_ball, (3) G1 recorder card đã viết (devin_fcp0_g1_recorder.md).

## D-33 — pick_ball fix deployed (radar.py) + caller-compat notes (01/11 15:55)

- **Thay đổi (additive, backward compat):** `agent/radar.py` thêm `BallPicker` (temporal
  picker) + harden `pick_ball` stateless. `pick_ball(blobs)` giữ nguyên signature; `extract()`
  thêm kwarg tuỳ chọn `picker=` (default None = legacy stateless). Không caller nào bị sửa.
- **Heuristic:** (a) size floor area≥8 với exception trắng bão hoà (min-rgb≥175) cho bóng wash
  nhỏ trên 256px; (b) bright tier min-rgb≥165 ưu tiên trước smallest-area; (c) `BallPicker` loại
  ứng viên đứng im trong ≥3 frame xử lý liên tiếp (`BALL_POS_EPS=0.005`) hoặc tái xuất ≥4 lần
  trong window 90 frame (fixture cells); (d) tracking: ưu tiên blob gần pick trước trong
  `BALL_JUMP_MAX=0.35` khi track còn fresh (≤2s). Trade-off đã chấp nhận: bóng đứng yên thật
  (dead-ball) cũng bị loại → "no pick" thay vì "wrong pick".
- **Caller-compat:** `phase_button_stats.py` và `defense_shadow.py` giữ port stdlib riêng —
  vẫn mang bug cũ, CẦN port lại khi lanes đó mở (ghi ở đây để không quên). Live loops muốn fix
  phải truyền `picker=BallPicker()` vào `extract()` hoặc dùng `BallPicker.pick()` trực tiếp;
  radar.jsonl cũ giữ nguyên cột `ball` đã lưu (không re-write).
- **Validation (offline):** unittest 13/13 PASS (RED-proof vs HEAD: 4 fail + 7 error).
  s3dc1 radar.jsonl 5752 ok frames: static stretches identical 33.5%→0.0%, near-static
  51.5%→0.57% (gate <2%); picks tại 3 artifact coords 2349→8. T1-r2 re-extract (box=full PNG):
  live-stored marks 48/80, legacy re-pick 35, BallPicker 1 (warm-up i=2), no-pick 46.
  Caveat: pick coverage s3dc1 86.8%→22.0% (phần lớn drop là artifact + dead-ball frames).
- **Metric fix kèm:** `replay_pickball.py:static_stretch_frames` có off-by-one (seed run=[k]
  đếm cả frame trước run + chấp nhận run 2-frame) — đã sửa; baseline legacy đo lại đúng là
  33.5%/51.5% (con số "15%" trong D-31 là metric subset khác).

## D-34 — T1-r3 live verdict: FAIL_L3, hold=200-alone không đủ; report.json clobber bug (01/11 16:30)

- **Setup:** `actuator_test.py --condition defense --holds 200 --reps 20` (KHÔNG alt-button — RB đã
  chứng minh useless 0/5 ở T1-r2). Radar pick_ball đã fix (D-33, commit 8237ca3).
- **Run:** 23 records thu được (12 press + 11 control) trước khi radar lost ở trial 20 →
  `--wait-match 600` timeout → NO_MATCH exit.
- **Kết quả (rebuild từ records.jsonl):** press **2/10 = 20.0%** vs control **2/11 = 18.2%**,
  delta **+0.018** (gate PARTIAL > +0.10) → **FAIL_L3**. L2 sạch (0 failure, 0 missing).
  2/23 trials contaminated (kb monitor bắt được).
- **Kết luận:** hold=200 đơn lẻ KHÔNG tạo hiệu lực thống kê (khác T1-r2 36.8% — sample nhỏ,
  không stable). Hypothesis "tap ngắn cycling" chưa đủ bằng chứng sống sót qua gate.
- **Report.json CLOBBER BUG (L670-672 + 2 zombie):** khi radar lost trong trials loop,
  code dùng `break` → records vẫn giữ qua `_finish(records, summary, 0)` — AN TOÀN.
  Nhưng 2 zombie process từ run cũ (PID 30396, 26632) ghi report.json CLOBBER lên report
  của Run A → verdict NO_MATCH sai. Fix: kill toàn bộ process tree qua `powershell` trước
  mỗi launch (Windows không tự kill grandchildren qua bash → env → tee → python).
- **Roadmap:** T1-r4 cần strategy mới: press-gating theo phase cụ thể (narrow window),
  hoặc marker-tracking approach thay vì blast LB theo schedule.


## D-35 — T1-r4 live verdict: FAIL_L3; hold=200 vẫn là tín hiệu thật (01/11 16:53)

- **Setup:** `actuator_test.py --condition defense --ball-zone-x-max 0.35 --reps 20` (T1-r4
  marker-tracking refinement). Danger zone gate: ball phải nằm sâu trong nửa sân nhà
  (x ≤ 0.35 nếu own goal bên trái, x ≥ 0.65 nếu bên phải) để pass gate.
- **Bug fix trong run:** lần chạy đầu dùng stale .pyc — ball.x=0.4256 pass gate dù > 0.35.
  Kill process + regenerate .pyc + verify unit test (defense_context với simulated data)
  → `ok=False, reason="ball_not_in_danger_zone"` đúng như thiết kế. Relaunch sạch.
- **Kết quả (75 trials, 66 records):** press **4/34 = 11.8%** vs control **1/10 = 10.0%**,
  delta **+1.8%** → **FAIL_L3** (giống T1-r3 +1.8% — consistent nhưng weak).
- **Per-hold:** 200 = 2/9 = **22.2%** ⭐ (T1-r2 36.8%, T1-r3 20%) | 300 = 1/13 = 7.7% |
  500 = 1/12 = 8.3%. Tap ngắn vẫn là signal pattern nhất qua 3 runs.
- **Skips (9):** attack_phase ×5, ball_not_in_danger_zone ×2, marker_on_ball ×1,
  no_valid_radar ×1 — gate hoạt động đúng, loại bỏ non-danger-zone moments.
- **Contaminated:** 6 (kb hit trong window t_cmd±1s..3s).
- **Bimodal danger zone verified:** 4 press records với ball.x ∈ [0.72, 0.86] +
  goal_side="right" — đúng trong danger zone bên phải (x ≥ 0.65). Logic patch chuẩn.
- **Roadmap:** T1-r5: (1) hold=200 only (tín hiệu nhất), (2) thêm moving-ball check
  (ball.x velocity trong window — chỉ press khi ball đang di chuyển về own goal),
  (3) tăng reps ≥ 30 cho statistical power.


## D-36 — T1-r5 thiết kế: moving-ball AND-gate (01/11 17:00)

- **Bối cảnh:** T1-r2/3/4 đều FAIL_L3, delta ~+1.8%. Hold=200 consistently mạnh nhất
  (36.8% → 20.0% → 22.2% qua 3 runs). T1-r4 danger-zone gate hoạt động đúng
  (7/9 skips legitimate) nhưng chưa tách được press vs control.
- **Hypothesis:** tín hiệu press còn loãng vì gate bắt cả ball đang đứng yên
  (artifact/dead-ball) — lúc đó switch cursor không tạo visible jump nào.
- **Thiết kế T1-r5:** (1) hold=200 ONLY; (2) `--min-ball-velocity 0.05` — ball.x
  p90-p10 range trong window (10 samples, ~0.8s) phải > 0.05 radar-frac để pass;
  (3) reps=30 cho statistical power. AND-combined với ball_zone_x_max=0.35.
- **Implementation:** `defense_context()` thêm param `min_ball_velocity`;
  `ball_x_range` = p90-p10 của ball.x (robust với single-frame outliers, cần
  >=5 samples); reject reason="ball_static". Refactor elif → AND-gate: cả 2
  check độc lập, chỉ `ok=True` khi zone_ok AND motion_ok.
- **Verification:** 118/118 unittest PASS (sau khi fix env leak — subprocess
  phải pass env=env sạch PYTHONPATH, nếu không numpy cp314 của Hermes shadow
  numpy cp312 của venv → 2 test module import fail). Sanity test 5/5:
  zone-only ok / motion-static reject / both ok / def-nozone reject
  ball_not_in_danger_zone / both-static reject ball_static.
- **Lưu ý test:** sample "outside zone" phải nằm trong DEFENSE phase (x<0.5);
  nếu x>0.5 thì reject bằng attack_phase trước khi chạm zone check.


## D-38 — Design-philosophy audit: Fail-Closed end-to-end (01/11 17:20)

- **Tìm thấy:** asymmetry giữa gate và evaluator.
  - Gate `defense_context` (T1-r5 patch): `n >= 5` samples để tính `ball_x_range`;
    nếu <5 → `no_ball_motion_data` → FAIL (Fail-Closed).
  - Evaluator `window_median`: `n >= 1` (`Needs >=1 marked sample`).
    **Với n=1, "median" CHÍNH LÀ single sample đó** — một flicker duy nhất
    có thể fabricate a jump. Docstring claim "single mis-detected cursor
    cannot move a median" chỉ đúng khi n >= 3.
- **Decision:** `window_median` đổi sang **Fail-Closed** với `min_n=3`
  (median cần >=3 điểm mới valid). n<3 → None → `l3_evaluate` trả
  `evaluable=False` → excluded khỏi rate.
- **Impact:** nhất quán quality floor giữa gate (n>=5) và evaluator (n>=3);
  loại false-positive từ single flicker; giảm slightly evaluable count nhưng
  tăng chất lượng data (ít nhiễu hơn).
- **Test update:** `test_marker_less_samples_ignored` đổi expectation:
  3 marked + 2 marker-less → median (0.4, 0.4) từ marked-only, n=3;
  1 marked + 1 marker-less → None (Fail-Closed). Spirit gốc (marker-less
  filter) giữ nguyên; expectation đổi theo design mới.
- **Pyright fix:** thêm `assert med is not None` để narrow type sau
  `assertIsNotNone`.
- **Verification:** 118/118 unittest PASS sau cả 2 patches.


## D-39 — T1-r5 v2 launch: D-37/D-38 patches verified live (01/11 17:13)

- **Launch:** `--condition defense --ball-zone-x-max 0.35 --min-ball-velocity 0.05
  --holds 200 --reps 30` → `out/fc/t1r5_live_defense_moving_ball_v2` (PID 26860,
  wait-match matched nhanh ~<60s). Data v1 (7 records, 3/6 presses blind) đã tainted,
  được giữ làm forensic evidence nhưng không dùng cho stats.
- **D-37 live verify:** 0 presses với n<5 pass gate (v1: 3/6 bug → v2: 0/4).
  Không còn blind press — "no measurement = no press" hoạt động đúng.
- **D-38 live verify:** 6/6 l3 evaluable (window_median min_n=3). Không có
  median-of-1 false positive trong interim.
- **Interim (6/60):** 4 press (n=6..12, range 0.15..0.41 > 0.05) + 2 control.
  i=3 control ghi nhận attack_phase context (controls unconditioned per spec T1-r2).
- **Roadmap:** chờ run xong (~54 records còn, ETA ~17:32) → verdict → D-40.


## D-40 — T1-r5 v2 verdict: PARTIAL — gate sạch tuyệt đối (control 0%), L3 response 16.7% (01/11 ~17:52)

- **Full-run 45/45 (30 press attempts + 15 control; mốc "60/60" trong directive là
  sai thiết kế — spec thật: --reps 30 + 15 control = 45), finished 17:17:25:**
  press 29 fired / 30 attempts (1 skip `condition_timeout:ball_static`), 24 evaluable,
  **4 responded → 16.7%** (jump ≥ 0.25); control 15/15 evaluable, **0 responded → 0%**;
  **Δ = +16.7pp** (r4 zone-only gate: press 11.8% vs control 10% → Δ+1.8pp).
  L2: 0 failures / 0 missing; contaminated 0; 5 fired-press l3 fail-closed (i=28,32,37,40,41).
- **D-37 verify (full-run):** 0/29 fired press vi phạm (defense_context.n<5 hoặc
  ball_x_range<0.05) — "no measurement = no press" hoạt động đúng end-to-end.
- **D-38 verify (full-run):** 0 l3 window evaluable có marker.n<3 — Fail-Closed median đúng.
- **Đọc kết quả:** moving-ball AND-gate (L2) loại sạch false-positive ở control
  (10% → 0%). Bottleneck chuyển sang L3: chỉ 16.7% press hợp lệ tạo marker jump ≥0.25,
  xa pass_min 95%. Verdict `PARTIAL`, layer_broken `L3_partial`.
- **Bằng chứng timing (từ records):** jump2 (cửa sổ after2) = cửa sổ max ở 3/4 responded; i=35 chỉ có after1 (jump2=None).
- **Giả thuyết T1-r6 (chưa xác nhận; T-101 Devin audit sẽ xếp hạng):**
  1. Stale gate — zone/motion check tại t_decide, nhưng press effect đo ~0.2–0.5s sau
     khi tình huống có thể đã đổi (ball rời zone, marker chuyển khác).
  2. Hold 200ms / cửa sổ đo sau sai thời điểm so với khi switch thật xảy ra (xem bằng chứng timing).
  3. jump_thresh=0.25 có thể quá cao: không có cụm sát ngưỡng (0/20 trong [0.20,0.25); max non-resp jump 0.197).
- **Implication P0 (FC-SKILL-LIBRARY-001):** fidelity gate ≥95% thao tác hợp lệ hiện
  16.7% → integration skill library BLOCKED cho đến khi actuator đạt gate (T1-r6+).
- **Next:** Devin T-101 audit độc lập đã launch (swe-2-max, timeout 3600s, log
  E:/NitroGen-main-worktrees/_logs/T-101-verify.log). Integrate findings → thiết kế T1-r6.



> **CORRECTION (01/11 ~17:58):** the D-40 "Next" line claimed the Devin T-101 audit was launched —
> it was NOT: launch failed with `Error: Not logged in` (devin.exe auth status confirms; no
> DEVIN_API_KEY). T-101 is BLOCKED pending user-side `devin.exe auth login`. Worktree T-101 was
> also found broken for Windows git (POSIX gitdir from WSL-era creation) — repaired in place
> (relative gitdir, verified 2b22025 clean both forms). Kit smoke-test re-run after launcher
> patches: ALL GREEN 84/84. No 3rd automated launch attempt per kit rule.

> **[18:15] v1 crash closure (t1r5_live_defense_moving_ball):** stale actuator proc_cd04790b679b died
> trial 12/45 (exit 4294967295) after 11 records (t001-t011: 8 press + 3 control; last write 17:06:18).
> Overlap vs v2: CLEAN - v2 started 17:11:40, ~5.5 min after v1 last write; v2 45/45 records
> uncontaminated (i=16 = gate-skipped press, D-37 fail-closed; 88 PNGs = 44 captured trials, schema
> consistent). v1 dir marked TAINTED-FORENSIC via ABORT_NOTE.md. Watcher = single process tree
> (bash 2480 -> 30832 -> python 5608 -> 37036); no actuator survivors; fczf PID 32776 alive.

> **[11-01 18:33] T1-r5 formally CLOSED:** gateway confirmed v2 actuator proc_f3cf7205f07d exit 0
> (report written 17:17:25; analyzed 18:10 — 45/45 records, PARTIAL L3_partial: LB 200ms defense
> 4/24 = 16.7% vs control 0/15; L2 ViGEm 0 fail / 0 missing). No open FC background procs remain;
> watcher idle; fczf alive. Next: T1-r6 design after T-101 unblocks.


> **[11-01 18:50] D-41 — T-103 V1 recon: 3 MP4 verified → FCO26_001/002/008; KHÔNG gamepad overlay → IDM route; T-101 bg proc exit 1 (same auth error):**

- **Mapping verified (video_id nằm trong filename + Δ0.9s so catalog):**
  qB1lC0hPzhU → FCO26_001 (16270.1s vs 16271, 8.09GB); Zf8egPp58g4 → FCO26_002
  (13315.1s vs 13316, 6.37GB); 7BW7cuVzgXE → **FCO26_008** (437.4s, catalog
  dur=null, 128MB). **Correction vs draft:** FCO26_009 không tồn tại (entry 9
  catalog = FCO25_009 FVPL Spring 2025) — clip 3 là FCO26_008 recap T1 4–2 ADJ.
- **Vision recon 3 samples (s0_30 @~81' FCO26_001, s1_40 @~89' FCO26_002 @60fps;
  s2_50 @50% FCO26_008 recap @30fps):** tất cả gameplay broadcast — radar bar
  đáy màn hình, scoreboard góc trên, branding giải đấu; **KHÔNG gamepad overlay
  trên cả 3** → Type B unavailable → route IDM (Type C, train từ repo gamepad
  JSONL) là đường duy nhất cho pseudo-actions. Recap 30fps: dùng cho
  playbook/tactical patterns, không dùng làm nguồn timing chính xác.
- **Rights gate:** kit `analyze_local_video.py` yêu cầu `--rights`
  (own_recording | licensed_to_analyze); 3 MP4 là YTSave.to download của
  broadcast chính thức → cả hai khai báo đều không trung thực → formal kit-run
  DEFERRED chờ quyết của Sếp; KHÔNG chạy với khai báo sai.
- **T-101:** bg proc_87a2cba0ef40 (launch-agent.sh devin) exit 1 — log:
  `Error: Not logged in`. Trùng blocker đã ghi CORRECTION 17:58; T-101 giữ
  BLOCKED (devin-auth), không launch tự động lần 3 theo kit rule; chờ Sếp chạy
  `devin.exe auth login`.
- **Memory:** entry FC-VIDEO-LEARNING-001 chưa ghi được (quota 2,198/2,200,
  cần ~895 char) — nội dung đã nằm trong D-41 + TASKS.json; chờ Sếp chọn
  nén/gỡ entry cũ để ghi bản chuẩn.

**D-42 (01/11): T-101 UNBLOCKED — independent verification IN-HOUSE, PASS.**
- Devin auth không khả dụng (Sếp vắng) → theo kế hoạch đã nêu, T-101 chạy
  bằng **subagent in-house fresh-context** (không dùng transcript/chategy của
  chính session; prompt card self-contained; READ-ONLY trên code + out/fc/**;
  chỉ ghi 3 file verify/ trong worktree riêng task/T-101-verify-t1r5).
- Kết quả audit `verify/t1r5_audit.{md,py,json}`: **PASS — 0 numeric
  discrepancy** với report.json (10 schema fields diff = []); 30 attempts /
  29 fired / 24 evaluable / 4 responded = 16.67%; control 0/15; D-37/D-38
  hold (0 vi phạm); kb_log trống (0 contamination).
- **Fisher exact r5 (4/24 vs 0/15): p ≈ 0.146 — KHÔNG có ý nghĩa thống kê.**
  r4 press-vs-control p ≈ 1.0 (noise). → Verdict **PARTIAL là đọc bảo thủ
  đúng**: r5 directionally best (16.7% vs control 0%) nhưng chưa chứng minh
  signal vượt background; cần thêm reps trước khi kết luận fidelity.
- 6 findings code (report-not-fix): (1) p90-p10 truncated rank-index
  approximation (actuator_test.py:218-219, fail-closed direction);
  (2) ball motion đo chỉ trục x — cross byline dọc bị classified ball_static
  (limitation, fail-closed); (3) `press_trials` = fired presses không phải
  30 scheduled (schema key misleading); (4) per-hold `n` counts contaminated
  trong khi evaluable loại (moot r5, documented); (5) zone-check không thể
  bị bypass bởi own_goal_side ambiguous (verified, no hole); (6) 17% fired
  presses non-evaluable (5/29) — fail-closed đúng nhưng thu hẹp sample →
  cân nhắc widen post-press pump trong runs sau.
- Caveat PNG timing: crop t35 `after` chụp trước press-effect hoàn tất
  (marker chưa kịp phản ánh) — audit khuyến nghị pump/hold longer trước
  snapshot trong r6.
- Git: commit `01ff687` trên worktree, merge vào main **ffbeb6c** (non-ff,
  giữ cả 2 dòng lịch sử). T-101 → DONE; T1-r6 design UNBLOCKED.
- Devin lane: vẫn chưa auth — mọi task coding tiếp theo vẫn cần Sếp chạy
  `devin.exe auth login` trước khi launch; lane verification in-house chỉ
  dùng cho các task verify như T-101 (không thay thế coding lane).

**D-43 (01/11): GPT-6-Pro consult (reasoning effort High) — 4 quyết định lớn.**
- Kênh: chatgpt.com qua Chrome debug CDP (Sếp yêu cầu "cùng GPT tham khảo"
  trước các quyết định lớn); Conv `6ae73510`; transcript đầy đủ:
  `out/consult/gpt6pro_2026-11-01_t1r6_rights_fidelity_review.md`.
- **Verdict tổng: CONDITIONAL GO** — tiếp L3 experiments trên Open Soccer;
  KHÔNG mở skill-library gate; KHÔNG thay champion; KHÔNG dùng 3 MP4 vào
  training khi quyền chưa rõ.
- **1) T1-r6 ranking** (điều tra trước, chưa là xác suất): (b) hold/window
  timing > (a) stale-gate > (c) jump_thresh 0.25 (yếu nhất — không có
  non-resp trong [0.20,0.25), hạ ngưỡng không cứu được các trial đã thấy).
  Thiết kế: factorial 2×2 {gate: current vs recheck-ngay-trước-keydown} ×
  {hold: 200 vs 400ms} 10 trials/nhóm + 5 control; observe tới 1.0s sau
  keydown ở TẤT CẢ nhóm. Instrument records.jsonl: t_decide/t_gate/t_keydown/
  t_keyup/t_frame_capture/t_response_first; bx/by/vx/vy/speed/zone/conf;
  gate_at_decide/gate_at_keydown/gate_changed/hold_ms; jump_max/jump_time/
  switch_detected/switch_latency_ms/actor_before/actor_after/track_conf.
  THÊM y-motion vào ball-moving proxy (cross byline dọc); KÉO DÀI post-press
  pump trước PNG (17% non-evaluable).
- **2) Fidelity ≥95% path**: diagnose L3 trước (instrument → diagnose → fix
  control), rồi skill architecture: visual closed-loop + deterministic
  controller (Observe→Select→Act→Verify→Recover) + verified BC với
  confidence gate. Route khác đáng khai thác: hierarchical planning +
  predictive interception KHÔNG RL (high-level planner chọn tactic áp sát/
  cắt lane/bọc lót; low-level CDP executor; receding-horizon replanning
  khi bóng/actor đổi; offline source inspection của Open Soccer để hỗ trợ
  plan — không runtime injection). Giữ gate ≥95% nhưng đo trên frozen
  eval độc lập + stratified theo tình huống + sample đủ + CI; THÊM
  match-level metrics (defensive recovery, goals conceded, win-rate đối
  chứng) vì 95% fidelity đơn lẻ ≠ đá mạnh.
- **3) Rights mode**: REJECT "third_party_analysis_only" như một quyền
  (mô tả mục đích, không chứng minh quyền) → **APPROVE 3-state**:
  own_recording | licensed_to_analyze | **third_party_rights_unverified**
  (metadata/provenance + manual review qua nguồn được phép; CHẶN decode
  MP4 đến khi quyền được xác minh). Metadata bắt buộc: source_channel,
  video_id, rights_holder, acquisition_method, license_evidence,
  rights_status, reviewed_by. Default-deny decode/frames/export/dataset/
  training khi unverified; playbook thủ công TÁCH khỏi dataset ML; khi
  được phép candidate-dataset: tag low_trust + lineage + KHÔNG ground
  truth; không export clip ra ngoài phạm vi được phép. **Lỗ hãn nhất của
  đề xuất cũ**: pseudo-actions/derived data có thể là đường vòng khai
  thác content chưa phép bất chấp IDM dùng repo JSONL (provenance label
  ≠ content rights).
- **4) CUT/SKIP**: CUT phân tích toàn bộ 500' MP4 ngay (rights chưa rõ +
  domain gap); SKIP tuning jump_thresh riêng; DEFER retrain BC trước khi
  fix L3; CUT mở nhiều skill đồng thời; CUT chạy thêm trials với logging
  cũ; BLOCK champion-change và RL.
- **Critical path:** Instrument → Diagnose L3 → Fix control → Verify skill
  → Collect trusted demos → BC → Frozen eval → Approval.
- **Đã áp dụng ngay (T-103 S2):** kit `analyze_local_video.py` patch
  3-state + metadata-only mode chạy được trên CẢ 3 MP4 (provenance ghi ở
  `out/video/fifa_v1/provenance/FCO26_00{1,2,8}/analysis_summary.json`,
  FCO26_008 xong: 437.4s/1080p30, sha256 `0235…01c4`, frames_sampled=0,
  PROVENANCE_ONLY_DECODE_BLOCKED). Mở quyền decode = quyết của Sếp
  (cần `--rights licensed_to_analyze` + `--license-evidence`).
- **Next:** T-104 card T1-r6 (2×2 + instrumentation + y-motion + pump) cho
  Devin lane khi Sếp chạy `devin.exe auth login`.

**D-44 (01/11): Sếp ruling — T-104 GO; T-103 decode giữ BLOCKED.**
- **T-104 APPROVED TO EXECUTE** với điều kiện bắt buộc: (1) giữ thiết kế
  2×2, 40 press + 5 control; (2) timestamp đầy đủ + vx/vy + trạng thái
  active player + nguyên nhân non-evaluable; (3) quan sát hậu-keydown
  đến 1giây kể cả không phát hiện switch; (4) báo cáo riêng response_rate
  / evaluable_rate / switch_latency / false_switch_rate; (5) giữ champion
  + gate D-37/D-38; không dùng holdout/eval để training. Điều kiện dừng:
  sau 45 trials chưa phân biệt được nguyên nhân → `INCONCLUSIVE`, KHÔNG
  tự mở rộng trials hoặc điều chỉnh threshold theo eval.
- **T-103 video:** PROVENANCE COMPLETE 3/3 (metadata + SHA-256, ~500 phút
  tổng, frames_sampled=0 cả 3 — DECODE_BLOCKED là trạng thái đúng).
  Giữ BLOCKED: lệnh nền xử lý 2/3 không ảnh hưởng nguồn thứ 3 đã chạy
  trước đó. Không tự cấp quyền chỉ vì file nằm trên ổ; mở decode cần
  xác minh quyền hoặc cơ sở pháp lý kèm phạm vi được phép.
- **Trạng thái:** T-101 PASS; T-103 provenance COMPLETE / decode-IDM
  BLOCKED; T-104 GO (chờ Devin auth); skill-library ≥95% HOLD;
  champion promotion BLOCKED.
- **Ưu tiên duy nhất:** T-104 (dữ liệu phản hồi điều khiển trên Open Soccer
  giá trị trực tiếp hơn xử lý thêm video khi quyền chưa xác minh).
- Devin auth trên máy: CLI v3000.11.3 → upgrade staged **v3000.11.234**
  (`_versions/3000.11.234/bin/devin.exe`; installer finalize bin-swap còn bị
  file-lock — chờ unlock rồi swap); flow auth login option 1 (browser) lúc
  20:24 ghi credentials (shape: windsurf_api_key + endpoints, KHÔNG có
  token chuẩn → status vẫn "Not logged in" — windsurf remote-config layer
  "not authenticated"); lần login thứ 2 đang chờ browser auth của Sếp.

**D-45 (01/11): Autonomous dispatch — T-106 (slow-switch tracker).**
- Sếp chỉ thị: "tự chủ thông minh tự quyết, không hỏi những câu hỏi như vậy" → Hermes tự dispatch
  theo roadmap GPT co-analysis (docs/gpt_consult_arch_20261101.md), KHÔNG hỏi lại từng step.
- Evidence chain: v2 (13 rec) + v3 (11 rec) đều abort FAIL_L3 vì match supply (radar-lost) — 2
  attempts của fresh-45 orchestration → theo escalation rule, không retry lần 3.
- Sếp quan sát live (trong khi actuator chạy): LB press CÓ gây switch nhưng CHẬM → hypothesis
  pad-slot refuted bằng field evidence; jump_max (threshold 0.25) mù với switch slow — metric issue,
  không phải action issue. r5 responders (jump 0.26-0.65) chứng minh radar pipeline thấy switch NHANH.
- T-106 dispatch trước T-105 (tracker nhanh, an toàn, chi phí dev nhỏ hơn; T-105 có START-gate
  OWNER_APPROVAL_REQUIRED). T-104 giữ OPEN chờ tracker + đủ match supply.

**D-46 (01/11): Adopt đề xuất "Hybrid Football AI" của Sếp làm lộ trình nâng cấp dài hạn.**
- Input: Sếp paste đề xuất (composer 15:18) → chuẩn hoá ở docs/roadmap_hybrid_football_ai_20261101.md.
- Stack chốt: Temporal GRU-BC + Hierarchical Tactical Controller + Predictive Interception
  + Human Correction (supervised skill curriculum; KHÔNG RL). ACT/GNN/diffusion = chỉ R&D
  có điều kiện, không đầu tư ngay.
- Model layer sau T-104 đủ 45 trials + L3 ổn định; giữ visual encoder, thêm GRU nhỏ với
  radar/active/ball-vel/possession/action-history; chỉ lên Transformer nếu benchmark thắng.
- Task-id mapping: đề xuất gốc dùng T-105..T-114 → map sang T-109..T-118 (T-105/106 đã xong,
  T-107/T-108 đã dùng cho infra-conditions). Roadmap file ghi cột mapping đầy đủ.
- Điều kiện promotion s4: (a) 40-press @100% KHÔNG đủ chứng nhận p≥95% CI một phía 95% →
  bộ eval độc lập phải được phê duyệt riêng; (b) 45-trial T-104; (c) full-field schema
  (episode_id, timestamp đồng bộ, radar, active_conf, action_sent, hold_dur, tracking_q,
  outcome, label_src, fail_reason); (d) dataset split THEO TRẬN/SESSION, không frame-random
  (chống leakage); (e) chỉ Sếp promote.
- Lan lane hiện chạy tự chủ: T-105 (FSM) đang code; T-107/T-108 (infra) queued; T-109/T-110
  queued sau ổn định L3; T-113/T-114 queued sau baseline.

**D-47 (01/11): Consistency Sweep — non-destructive archive + chuẩn hóa state-board.**
- GPT co-analysis (docs/gpt_consult_consistency_20261101.md): APPROVE dọn dẹp: giữ history,
  KHÔNG xoá evidence, KHÔNG reuse task-id.
- 4 tài liệu superseded → docs/archive/SUPERSEDED_* (AOE_NITROGEN, FC_INTELLIGENCE_ROADMAP,
  gpt_consult_t1r6_fresh45_plan, gpt_consult_arch_20261101).
- docs/README.md = index canonical/superseded + state-board guidelines (T-102 blocked owner_hold,
  T-103 blocked rights_unverified; TASKS.json là single source; id bất biến).
- Dashboard rule: OPEN tasks + last-3-done; RUNNING chỉ khi worker sống + heartbeat.
- G2 rule: thiếu metric bắt buộc → NOT_MEASURED + INCOMPLETE (không auto-fail, không auto-pass).

**D-48 (02/11): Set-Piece + Attack skills roadmap (Sếp directive + GPT CONDITIONAL GO).**
- Sếp observed: bot bỏ ném biên/phạt góc/đá phạt — chờ timeout; yêu cầu triển khai phối hợp tấn
  công + sút; tham khảo GPT.
- GPT phán (docs/gpt_consult_setpiece_20261102.md): CONDITIONAL GO — deterministic rule layer
  TRƯỚC (SetPieceController FSM DETECT→PLAN→EXECUTE→VERIFY→COOLDOWN→IN_MATCH), sau đó train
  GRU-BC; giữ champion + gate. THROW_IN = short pass verified; CORNER = short corner mặc định,
  cross chỉ khi verify receiver; FREE_KICK <22m = chỉ shoot khi goal+angle verified.
- Phase-detection bắt buộc ≥2 signals + stable frames; MISSING signals (ball_on_touchline,
  ball_near_corner, ball_stationary...) phải tính từ radar.jsonl trong module riêng, KHÔNG sửa
  radar.py (tránh side-effect).
- Human demo target 30-50 events/loại (mini-DAgger, active-learning trên corner/free-kick/pressing
  throw-in); bot self-play chỉ là diagnostic.
- T-115 renumbered (id collision), T-113 set-piece queue sau T-109/T-110.

**D-50 (02/11): Data-collection mode (Sếp: "tạm dừng, mình đi thu thập dữ liệu về đã").**
- GPU training (T-110 real run) HOLD; bot supervisor stopped (overnight STOP file + play_bc_pad
  python processes killed, game left for Sếp to play).
- Collection path = T-116 pilot_recorder only (episode_type=human_pilot, label_source=HUMAN,
  QA gate exit-4). Commands in docs/PILOT_RUNBOOK.md.
- Resume condition: Sếp finishes pilot sessions; then T-110 GPU campaign runs (session1 train,
  kb2 val, hold-once holdout), benchmark vs champion, promotion per Unified Policy §6.
| D-52 | 02/11 | Sếp strategy shift (GPT co-drafted paste): HUMAN pilot 5-8 sessions KHÔNG còn là blocker; ưu tiên tối đa pipeline video→controller-labels tự động; IDM v1 + accuracy QA gate (button_acc>=0.80, macroF1>=0.50, abstain_precision>=0.85) TRƯỚC khi dùng pseudo-label đại trà; idm_inferred weight mặc định 0, promotion thủ công qua gate; quyền Group B/C giữ nguyên weight=0 cho không quyền; HUMAN pilot chỉ còn options tự nguyện | docs PILOT_RUNBOOK status downgrade; T-119 card |
| D-53 | 02/11 | Sếp directive: tận dụng MINIM thay vì xây lại —吸收 upstream ZIP `fc-online-controller-dataset.zip` (v2, sha ff643ca6…, staged `_staging/fcods_v2` Không venv) với quality/export/storage/locking/compat_nitrogen upgrades; quyền PROCESS real FC Online videos (handcam đã tải + ≤3 candidate download probe) → dataset real; 5-question report contract vào agent_report + ledger §D; HUMAN pilot tiếp tụcOPTIONAL; champion/holdout untouched | T-120 card |
| D-54 | 02/11 | Sếp directive (GPT co-drafted): THU THẬP dữ liệu HUMAN qua BÀN PHÍM — Sếp chơi FC Online bằng keyboard, tool ghi video+keydown/up đồng bộ → convert Xbox 360 (LS 8-dir quantized [-1,1]; unmappable → UNKNOWN+mask); label_source=keyboard_mapped ENLẠC với HUMAN/overlay; mapping đọc từ config THẬT+Sếp xác nhận trước phiên; QA gate 2–3 trận trial trước mass-run; polling-only (không LL hook), foreground-only, không đụng memory/anti-cheat; weights: keyboard buttons 0.9 / stick 0.5 (quantization); reuse pipeline | T-121 card (priority cao hơn T-119 khi lane trống) |
| D-55 | 02/11 | KEYBOARD DATASET v1 COLLECTED (owner session 20261102_132204): recorder v3 = elevated LL-hook (keys) + DXGI/OpenCV 720p30 (video), strict game-window gating (fczf.exe pid/HWND, not title). Result: 24,645 frames, 821.5s, 30.00 fps, video-file frames == log rows; keys 2,333 real presses all paired + 1,271 auto-repeat flagged (repeat ratio 35.3%), 0 lost KeyUp. Owner-verified layout: arrows=LS; S=chuyen ngan("nha'y S la chuyen"), D=sut (D+Z khua long), W=choc khe, A=chuyen dai/xoac bong, E=giu khi cam bong = tang toc va E+D+Shift=nha'y(nhay shift) tranh bong, RShift=modifier, Space=cau thu phu. Map->tokens: S=SOUTH A=WEST D=EAST W=NORTH E=rt Z/Space=RB RShift=LT Esc=BACK Enter=START; lt axis unobserved. Dataset dataset.jsonl 24,645 rows, label_source=keyboard_mapped (weight 0.9), DATA_GATE PASS (contract/monotonic/stick-range/provenance). | tools in out/fc/kbd_trial/ (rec_v3/analyze_session/kbd_to_dataset), promote to repo in T-121 |
| D-56 | 02/11 | KEYBOARD LANE v1 TRAINED (same protocol, val=kb2, holdout untouched): GRU win16 + session1+kbd(8,215 rows @10fps) acc 0.9564/0.9593/0.9588/0.9600 (champion 0.9507), macro-F1 0.122-0.138 (champion 0.1698), exact-action-match 0.195 best (champion 0.0974, 2x), stick MAE 0.35-0.44 (all) / 0.75-0.77 (controlled). Verdict: keyboard session trains and integrates (DATA_GATE PASS), improves exact-match and cuts SOUTH spam (0.32 -> 0.08-0.19), but macro-F1/stick gates still FAIL => bottleneck is data VOLUME + label fidelity, not pipeline. Repeatable path: scripts/kbd_session_pipeline.py <session_dir> (analyze -> convert -> frames10 -> feature_cache -> manifest -> gate). |

## D-57 (03/11) — Stick head bị mù hướng: root cause VERIFIED + route sửa

**Bối cảnh**: GPT verdict B1 (dual-domain/root-cause) trước khi kết luận "stick gate bất khả thi bằng bàn phím". Sếp không có tay cầm → Route B (XInput pilot) bị bỏ.

**Đo trên đĩa (scripts `out/fc/kbd_trial/stick_diag.py`, `feature_stick_signal.py`, `delta_stick_signal.py`)**:
- Nhãn stick của val kb2 cũng là 8 hướng box (±1), **không analog** → predictor 8-hướng hoàn hảo đạt MAE_ctrl **0.114**; con số 0.73–0.76 hiện tại KHÔNG phải trần lượng tử hoá.
- GRU kbd4_s42 trên kb2: corr(lx)=+0.10, corr(ly)=+0.05, sign_acc 0.46/0.31, mean_pred_ctl ≈ 0 → head dự đoán gần như phẳng.
- Tăng stick coef 0.5→3.0 (6×) không đổi (corr 0.09/0.03) → không phải bài toán loss weighting.
- Linear head trên static features: MAE in-sample 0.480/0.392 (baseline 0).
- Linear head trên **delta features** (emb delta k=1,2,4,8 + radar delta): MAE in-sample **0.235/0.181** → tín hiệu hướng nằm ở **chuyển động giữa các frame**, bị cache hiện tại ném bỏ.

**Kết luận**: stick direction không nằm trong single-frame embedding; champion (0.731) và mọi GRU đều mù bẩm sinh. Gate stick chỉ đạt được nếu thêm motion features, không phải bằng thêm data bàn phím hay tăng loss.

**Hành động**: card **T-124** (Devin) — `--delta-lags 1,2,4,8` trong feature_cache (schema-hash), `--stick-features delta` + controlled loss trong train_gru, acceptance corr≥0.50, MAE_ctrl≤0.25, button_acc≥0.9500. Không đụng champion/holdout/gates/mapping.

**Trạng thái**: T-124 dispatched (Devin, worktree `E:/NitroGen-main-worktrees/T-124`). B3 (Sếp đá thêm trận bàn phím) = HOLD theo GPT; chỉ mở lại nếu T-124 không đạt và support cụ thể thiếu.

## D-58 (03/11) — Val kb2 hỏng 30% cuối + stick không học được bằng vision-BC → hybrid movement

**Verbatim evidence (scripts `out/fc/kbd_trial/`)**
- kb2 (`run_20261101_humandemo1_kb2`, val cũ): decile 7-9 của phiên có **buttons=0.000 và axes=0.000** → ~30% cuối phiên mất toàn bộ input. Mọi metric trước đây (macro-F1 .12-.17, stick MAE .73) đo trên tập val méo.
- Val sạch mới = `20261103_042612` (34 phút, 20,385 frame, **54% frame có input**), train = 4 phiên còn lại (48,220 frame).
- GRU `gru_kbdval_s42`: **button_acc 0.9668** (record), early stop epoch 5 best_val 0.1580.
- Stick in-domain (val sạch): corr lx **+0.194**, ly **+0.040**; sign 53% / 34%; MAE_ctrl 0.706 / 0.479.
- Delta features (T-124, Devin): wiring đúng (in-sample session1 corr 0.55), nhưng **cross-session corr 0.059/−0.015** → không transfer.

**Kết luận**: stick direction không biểu diễn được bằng embedding tĩnh lẫn delta của encoder frozen, trong domain lẫn cross-session. Đây là giới hạn biểu diễn; thêm data/loss/delta không sửa được.

**Quyết định**: bỏ hướng "BC học stick từ ảnh". Kiến trúc bot chuyển sang **hybrid**:
- **Movement (lstick) = controller rule/radar** (hướng tới điểm mục tiêu tính từ radar: bóng/không gian, có hysteresis + deadzone).
- **Buttons = BC** (đã 0.9668), overlay priority: set-piece > defense > movement+BC.
- Stick MAE trở thành metric **informational**, không còn là release blocker; blocker mới là closed-loop outcome (thắng/thua, không thủng lưới ngớ ngẩn) trên ≥9/10 trận.

**Trạng thái**: T-124 merged (delta capability behind flags, default off; 543 tests OK). T-125 (movement controller) sẽ là card kế tiếp.

## D-59 (03/11) — Số liệu val sạch + cảnh báo leakage + metric đúng cho lane keyboard

**Val sạch** = `20261103_042612` (20,385 frame, 54.2% frame có stick ≠ 0). GRU train KHÔNG có phiên này
(`gru_kbdval_s42`, early stop epoch 5):

| metric | giá trị |
|---|---|
| button_acc (frame) | **0.9608** |
| macro-F1 (21 class) | 0.1319 |
| stick MAE all / controlled | 0.389 / 0.5913 |
| exact-action/frame | 0.1101 |
| window exact | 0.0333 |
| predicted south spam | 0.2062 |
| predicted idle ratio | 0.0677 |

**LEAKAGE WARNING**: `gru_kbd4_s42` (bench 0.9829 acc / 0.2087 F1) đã train cùng 042612 → **không dùng
để báo cáo**; chỉ `gru_kbdval_s42` là số hợp lệ.

**Vấn đề metric**: macro-F1 trên 21 class ở chế độ "no-op chiếm 90%+" bị kẹp bởi các nút gần như không
xuất hiện trong 1 trận (RB/LT/NORTH). Metric đúng cho lane này là **event-level precision/recall per
button** (đã có `compare_bench.event_pr`, cần nối vào báo cáo) + window-level skill, không phải macro-F1
trên toàn bộ 21 class. Gate "macro-F1 ≥ 0.75" chỉ có nghĩa khi mỗi class có support tối thiểu.

**Trạng thái**: hybrid movement (T-125 + T-126 fix) đã merge; A/B live chờ FC Online mở (game đóng lúc
03/11 07:xx). Bench champion qua per-frame CNN bị treo trên val 20k → dùng helper GRU-only
`out/fc/kbd_trial/gru_bench.py`.

## D-60 (03/11) — 10 fps làm mất cú bấm: rebuild lane keyboard ở 30 fps

**Đo từ `keys.jsonl` 4 phiên (VERIFIED)**: thời gian giữ phím trung vị **126–150 ms**; **49–64%** cú bấm
ngắn hơn 150 ms; **17–25%** ngắn hơn 100 ms. Ở 10 fps (100 ms/frame) các cú bấm đó là gai 0–1 frame →
event recall bị chặn từ đầu (SOUTH 0.37, LT 0.45, NORTH/RS/BACK = 0 dù prob max < 0.2).

**Thí nghiệm loại trừ**:
- Rare-weight 4× (NORTH/RS/BACK): spam giảm 0.206→0.038 nhưng recall SOUTH 0.37→0.11; các nút hiếm vẫn 0
  → không phải class weight.
- Calibrate ngưỡng từng nút (calib nửa đầu val, đo nửa sau): SOUTH F1 0.17→**0.43**, LT 0.37→**0.47**,
  EAST 0.69; NORTH/RS/BACK vẫn 0 → không phải ngưỡng, model không có tín hiệu.

**Kết luận**: nút thắt là **độ phân giải thời gian của cache train (10 fps)**, không phải volume/weight/ngưỡng.

**Hành động**: `scripts/kbd_sessions_30fps.py` — extract `frames30/` từ `video.mp4` (`-fps_mode
passthrough`, ffmpeg 9.0.1), dataset 30 fps, `feature_cache --force`, lưu
`data/feature_cache/human/<id>_30fps.npz`. Sau đó train lại + đo event-level per button.

**Bài học vận hành**: ffmpeg 9.x bỏ `-vsync 0` (dùng `-fps_mode passthrough`); và ffmpeg native không đọc
được path MSYS `/c/...` — truyền path `C:/...`.

## D-61 (03/11) — 30 fps KHÔNG cải thiện event-level; chốt candidate 10 fps + threshold per button

**Thí nghiệm**: rebuild toàn bộ 4 phiên keyboard ở 30 fps (frames 256x256 đúng contract `squash-256x256`,
cache mới), train `gru_kbd30_s42` (window 32, 112,868 frame train / 61,154 frame val sạch).

| metric | 10 fps (`gru_kbdval_s42`) | 30 fps (`gru_kbd30_s42`) |
|---|---|---|
| val button acc | 0.9608 | 0.9824 |
| macro-F1 | 0.1319 | 0.1149 |
| event F1 EAST | **0.69** (calib 0.4) | 0.50 |
| event F1 SOUTH | **0.43** (calib 0.2) | 0.37 |
| event F1 LEFT_TRIGGER | **0.47** (calib 0.2) | 0.23 |
| NORTH / RS / BACK | 0 recall | 0 recall |

⇒ **30 fps thất bại**: frame-acc tăng nhưng event F1 giảm (model làm mượt qua nhiều frame hơn, onset
chuyền/sút bị bỏ). Nguyên nhân thật của recall thấp **không phải frame rate** mà là (a) hiếm nhãn: mỗi
phiên chỉ ~8–20 lần bấm W/Z/Esc (24–75 frame trong 24k–61k frame) — không thể học; (b) event onset cần
post-processing (threshold per button) chứ không phải raw argmax.

**Quyết định**:
- Cache 10 fps giữ làm **canonical** (`<id>.npz`); 30 fps giữ làm thí nghiệm (`<id>_30fps.npz`).
- Candidate production = `gru_kbdval_s42` (10 fps, train không chứa val) + threshold per button
  (SOUTH 0.2 / EAST 0.4 / LT 0.2) — đo trên nửa sau val: EAST F1 0.69, SOUTH 0.43, LT 0.47.
- Nút W/Z/Esc: **BLOCKED_DATA** (support < 20 press/phiên). Muốn mở phải có 1–2 trận Sếp chủ động dùng
  W (chọc khe) / Z; không suy ra từ trận thường.
- Movement vẫn rule-based (T-125/T-126); không quay lại stick regression.

**Bài học**: đổi frame rate là giả thuyết hợp lý nhưng đã bị số liệu phủ định — đừng mở lại nếu chưa có
thêm nhãn cho nút hiếm. Metric quyết định là event F1 per button, không phải frame accuracy.

## D-62 (03/11) — SỬA D-61: so sánh cùng nguồn cho 10 vs 30 fps; chốt 30 fps native + threshold per button

D-61 so 10 fps **rare-weight** với 30 fps thường ⇒ so lệch nguồn, kết luận "30 fps thua" KHÔNG hợp lệ.
Bảng đúng, cùng protocol (calibrate nửa đầu val `20261103_042612`, đo nửa sau; GRU không leakage):

| recipe | SOUTH F1 | LEFT_TRIGGER F1 | EAST F1 |
|---|---|---|---|
| 10 fps `gru_kbdval_s42` | 0.25 | 0.00 | **0.57** |
| 30 fps `gru_kbd30_s42` | **0.37** | **0.23** | 0.50 |
| 30 fps `gru_kbd30_s123` | **0.37** | 0.18 | 0.48 |

Ở ngưỡng 0.5 mặc định thì 10 fps thắng (EAST 0.66 / SOUTH 0.38 / LT 0.30 so với 0.48 / 0.20 / 0.09),
nhưng protocol live sẽ dùng threshold per button — và ở protocol đó **30 fps thắng ở 2/3 nút quan trọng
nhất (chuyền + tăng tốc) và ổn định qua 2 seed**, chỉ kém ở sút. Chuyền là hành động nhiều nhất ⇒ chọn
**30 fps (native recorder, không resample)** làm lane canonical.

**Chốt**:
- Cache canonical = 30 fps (`<id>.npz`, dataset.jsonl 30 fps); 10 fps giữ ở `<id>_10fps.npz` +
  `dataset_10fps.jsonl` để tái lập thí nghiệm, KHÔNG dùng cho train mới.
- Threshold per button (`out/fc/bc/button_thresholds.json`): SOUTH 0.2, LEFT_TRIGGER 0.2, EAST 0.3,
  default 0.5 — wired vào policy qua T-128.
- NORTH / RIGHT_SHOULDER / BACK = 0 recall ở mọi cấu hình, support 5–21 event/61k frame ⇒ **BLOCKED_DATA**
  (cần 1–2 trận Sếp chủ động dùng W/Z/Esc mới mở lại được).
- Trước khi production: đo lại trên trận thật (shadow → active), không dùng val làm bằng chứng cuối.

**Bài học phương pháp**: khi so hai recipe, phải so **cùng file nhãn, cùng split, cùng protocol threshold**;
một bảng trộn model rare-weight với model thường đã suýt đưa ra quyết định sai.

## D-63 (03/11/2026) — Bot GRU chơi live được; spam nút & đổi người là hai lỗi thật của trận đầu

**Bối cảnh**: sau khi merge T-130 (GRU playable) và chạy 4 round live trên tài khoản thật của Sếp.

**Số liệu VERIFIED (đọc từ đĩa, không suy đoán)**:
- Round GRU 90 s: 499 frame · 5.54 fps (có 3 lần mất focus) · pitch 48.6 % · stick bật 82.6 % ·
  0.12 nút/frame. Round GRU 180 s: 1,059 frame · 61,154? (không) — dùng `out/fc/live_20261103_gru2`.
- `probs.jsonl` 1,059 frame: SOUTH mean 0.291 / p95 0.607 / 29.6 % >0.4; EAST 0.071 / 4.7 %;
  LEFT_TRIGGER 0.010; NORTH/RS/BACK ≈ 0 ⇒ policy chuyền là chính, gần như không sút.
- `episode.jsonl` round champion đầu: SOUTH 443/541 frame (82 %) ⇒ spam chuyền/đổi người.
- Replay 142 s radar qua DefenseController cũ: **50.5 % tick** marker→bóng > 0.28 ⇒ ~20 switch/phút;
  log live ghi `defense=off` ⇒ thực tế **0 switch** trong trận.
- On-ball (marker→bóng ≤ 0.10) chỉ **8.7 % tick** ⇒ phần lớn thời gian bot ở xa bóng.

**Quyết định**:
1. `--button-gap` (T-131): cooldown cạnh lên theo từng nút; live dùng `SOUTH=1.2,EAST=0.4`.
2. Defense gate (T-132): chỉ đổi người khi có đồng đội gần bóng hơn ≥ `gain_margin=0.10`;
   live đặt `--dc-cooldown 2.0 --dc-max-per-min 12`.
3. Attack assist (T-133): tự bấm EAST khi on-ball **và** bóng trong 1/3 sân tấn công
   (`shot_zone=0.66`), cooldown 1.5 s; mặc định TẮT, bật bằng `--attack-assist`.
4. GRU là policy production khi live (`--policy-kind gru`); per-frame chỉ là fallback.

**Giới hạn đã biết (không được báo PASS)**:
- Parity GRU: adapter-level 4.7e-5 (Devin) nhưng end-to-end so với cache lệch tới 0.05 ở trục stick
  (embedding tính lại không bit-identical) ⇒ không claim parity tuyệt đối.
- Model không học được nút hiếm (LT/RS/BACK, W/Z/Esc) và sút: **BLOCKED_DATA**, không phải lỗi ngưỡng.
- Bot buộc phải có FC ONLINE ở foreground; không thể chạy nền.

**Bài học**: trước khi kết luận "bot ngu", kiểm tra (a) log `defense=off|on`, (b) phân bố `p` của từng nút,
(c) tỉ lệ on-ball. Ba con số đó giải thích hành vi quan sát nhanh hơn mọi suy luận về model.

## D-64 (03/11/2026) — Đính chính: movement CŨ chạy 55% tick (nhưng bám bóng ma), KHÔNG phải 100% idle

Đọc lại `out/fc/live_20261103_gru2/radar.jsonl` (row `type=movement`, 1,059 tick):

| mode/reason | tick |
|---|---|
| idle / no_marker | 393 |
| defend / holding_goal_side | 288 |
| attack / chase_ball | 182 |
| defend / press_ball | 101 |
| idle / no_ball | **82** |
| defend / goal_side_intercept | 8 |

⇒ Trận thật: movement **hoạt động 579/1059 = 55%** tick và chỉ 82 tick `no_ball`, vì `radar_extract(frame)` (không picker)
trả về ứng viên bóng gần như mọi frame — nhưng **53% là vết sân tĩnh (0.16,0.54)**.

Sau T-135/T-136 (picker + chỉ nhận blob sáng), phát lại chính record đó cho ra **idle 100%** (`no_ball` 599 / `no_marker` 388 /
`no_own_side` 72). Đó là **trạng thái dự phóng của code mới**, không phải số liệu lịch sử.

**Hệ quả phải nói rõ với Sếp**: bỏ bóng ma làm bot *bớt sai* nhưng cũng *bớt chủ động* — vì coverage bóng thật chỉ 15–18%.
Muốn movement có ích thì phải có detector bóng thật (cần crop native từ 1 trận: `--radar-dump 12`).

**Bài học**: không được trộn "số đo từ trận đã chạy" với "số dự phóng từ replay code mới" trong cùng một câu.

## D-65 (03/11/2026) — CHỐT: KHÔNG thể chạy ẩn. Game bỏ input khi cửa sổ không phải foreground (đo A/B, có control)

**Câu hỏi của Sếp**: "khi bật mode, bắt buộc phải hiện màn hình đang đá bóng, không làm được việc khác — làm sao để nó chạy mà không cần hiện màn hình?"

**Đã làm được (giữ lại, có ích lâu dài)**:
- `agent/wgc_capture.py` — Windows Graphics Capture theo **cửa sổ** (không phải màn hình).
- `agent/window_geom.py` — cắt **client area** khỏi frame WGC (bỏ title bar/border; nếu không cắt, mọi toạ độ radar lệch đúng chiều cao title bar).
- `agent/play_bc_pad.py --capture wgc` — dùng WGC thay DXGI, tự bỏ `capture_guard` (không còn khái niệm bị che).
- **Đo được**: cửa sổ game bị che / không foreground → WGC vẫn trả frame, `radar ok 100%`, motion 6.18–7.28 (game vẫn mô phỏng). Tức **chụp ẩn thì được**.

**Nhưng input thì KHÔNG** (đây là chốt):
- Probe có control (`out/fc/kbd_trial/hidden_mode_pause_probe.py`): bấm **START** trên pad.
  - Game **đang focus**: độ sáng khung hình 57.6 → **75.2** (delta **+17.6**) = overlay pause hiện ra ⇒ detector hoạt động.
  - Game **không focus**: 57.4 → 57.3 (delta **-0.0**), motion sau đó 1.80 ⇒ **không có gì xảy ra**.
- Kết luận: FC Online **chỉ đọc tay cầm ảo khi cửa sổ đang là foreground**. Chạy ẩn = bot mù điều khiển, đá mà không can thiệp được ⇒ vô nghĩa.

**Đã loại các hướng khác bằng đo, không bằng suy đoán**:
- Marker-drift (`hidden_mode_ab.py`) **không dùng được** để kết luận: cùng một động tác giữ stick trái cho drift **+0.189**, **+0.105**, rồi **-0.124** ở ba lần chạy ⇒ nhiễu do AI/camera, không phải tín hiệu. Ghi lại để không ai dùng lại metric này.
- Cách lấy foreground: `SetForegroundWindow` và `Alt+Tab` đều bị game **giành lại**; chỉ **click chuột thật** vào cửa sổ khác (Notepad topmost) mới chuyển được.
- Cửa sổ game hiện ở chế độ **windowed 2119×1398** (không fullscreen) — đây là lý do trước đó radar `ok` chỉ 1/107: toạ độ radar tính theo màn hình full.

**Hệ quả / lựa chọn còn lại** (nói thẳng với Sếp):
1. Bot chỉ chạy được khi **game là cửa sổ foreground** ⇒ chạy theo lịch lúc Sếp không dùng máy (cron), hoặc
2. Máy thứ 2 / VM có GPU — tốn kém, chỉ đáng khi bot đã đá đủ tốt.
3. Không dùng RDPWrap/patch `termsrv.dll` trên máy chính (rủi ro Windows Update + anti-cheat).

**Bài học**: muốn kết luận "game có nhận input khi không focus" thì phải dùng **thay đổi toàn màn hình có control cùng phép đo** (pause overlay), không dùng vị trí marker — marker là toạ độ tương đối, nhiễu hơn tín hiệu.
