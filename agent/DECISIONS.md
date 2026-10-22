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
