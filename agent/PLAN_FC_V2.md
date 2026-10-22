# PLAN — FC Online Bot v2 (chốt qua thread ChatGPT "AI chơi FIFA Online", 17/10/2026)

Nguồn: `out/fc/chat/reply_all.md` (toàn văn trả lời). Trạng thái bằng chứng đã gửi: `out/fc/chat_brief_20261017.md`.

## Chốt hướng

- **Giữ nguyên ResNet-18 stack-3 / BC** làm baseline. Không đổi backbone, không VLM, không RL.
- Nút thắt thật = **độ phủ dữ liệu + phục hồi ngoài phân phối**, không phải GPU/tốc độ (inference 1,5 ms).
- Thứ tự ưu tiên: (1) dữ liệu đa dạng → (2) DAgger-lite/correction loop → (3) GRU nhỏ (có điều kiện) → (4) aux heads (để sau).
- **Quy tắc dừng:** M2 đạt DONE → đóng dự án, bỏ M3. M3 không đạt sau 2 vòng correction có kiểm chứng → dừng mở rộng, ghi rõ năng lực đạt được + ca thất bại. Không chuyển RL chỉ vì BC chưa hoàn hảo.

## Lộ trình

### M1 — Khóa baseline + bộ đo video/OCR (Hermes tự làm, không cần Sếp)
- Lưu checkpoint hiện tại (`out/fc/bc/policy_s3.pt`) làm đối chứng cố định.
- Dựng harness đo từ **video + OCR** (không hook/RAM game): OCR scoreboard + đồng hồ (đã có `agent/ocr.py`); đếm sự kiện bóng (chạm bóng, chuyền, sút) từ video.
- **Hiệu chuẩn oracle:** gán tay ≥50 sự kiện chuyền/sút + tập frame có/không bóng; chỉ nhận thống kê tự động khi **precision ≥85%, recall ≥75%**; ca không xác định ghi `UNKNOWN`.
- Gate: log hành động ↔ video đồng bộ; xác nhận "hoàn thành trận"; bộ đếm đạt ngưỡng precision/recall.

### M2 — Dữ liệu 2 giờ + BC v2 (cần Sếp chơi)
- **Mục tiêu: ~2 giờ dữ liệu sạch, 8–12 phiên độc lập 10–20 phút** (~85k frame thô @11,8 fps; frame liền kề tương quan mạnh).
- Tỷ trọng tình huống mục tiêu: triển khai/chuyền 25% · tấn công/rê/sút 20% · phòng thủ/truy cản 25% · chuyển trạng thái/mất bóng 20% · bóng chết/hiếm 10%.
- Thu cả 2 chiều tấn công (trái→phải, phải→trái); nhiều trạng thái tỷ số; **ghi cả pha sửa lỗi của người chơi**.
- Ghi bằng `agent/record_pad.py` (tay cầm thật, XInput, không cần elevated).
- Split train/val/test **theo phiên/trận độc lập** (giữ holdout là trận riêng, không chia block).
- **Giảm `pos_weight` cực đoan; hiệu chỉnh ngưỡng từng action trên holdout, báo cả precision + recall.**
- Gate: so sánh hành vi live + completed passes — **không chấp nhận chỉ val loss giảm**.
- Ngưỡng mở rộng: 2h xong mà còn cải thiện rõ → lên 3–4h; nếu +1h không cải thiện trên test độc lập → dừng thu đại trà, phân tích lỗi theo tình huống.

### M3 — Correction + temporal (có điều kiện)
- Thu correction theo **sự kiện lỗi**: kẹt 8–10 s / di chuyển sai mục tiêu kéo dài / lặp lỗi → đánh dấu *failure event*; người tiếp quản 10–30 s rồi bàn giao.
- Lưu riêng đoạn AI gây lỗi + đoạn người sửa; chỉ hành động người = nhãn chuyên gia. Mục tiêu 30–50 correction episodes.
- Đo thêm: **Interventions/10 phút** + **Recovery success rate** (tự phục hồi trong 10 s).
- Không để 2 nguồn điều khiển cùng tác động khi chuyển quyền.
- GRU (hidden 128–256 trên embedding, chuỗi 8–16 bước) **chỉ khi** lỗi chứng minh do thiếu lịch sử; reset hidden khi chuyển phiên; không chạy liên tục qua menu/halftime.
- Thử 1 cải tiến đầu vào trước khi phình kiến trúc: giữ tỷ lệ khung hình + bảo toàn minimap (A/B với bản center-squash).
- Gate: giảm ≥30% interventions so với BC v2 HOẶC +≥20% completed passes/10 phút, không làm xấu rõ rệt chỉ số khác.

### M4 — Nghiệm thu cuối (cần Sếp xác nhận)
- 5 trận độc lập, không dùng training/tuning; ghi video + báo cáo từng trận.
- Gate: **≥4/5 trận đạt bộ DONE** dưới đây + 5/5 trận có báo cáo nguyên nhân.

## Tiêu chuẩn DONE (chuẩn hoá theo 10 phút gameplay thực)

| Tiêu chí | Ngưỡng PASS |
|---|---|
| Tự chủ | Hoàn thành trận không cần người sửa |
| Phối hợp | ≥6 completed passes / 10 phút |
| Tấn công | ≥1 cú sút hợp lệ / 10 phút |
| Chuỗi phối hợp | ≥1 chuỗi 2 đường chuyền liên tiếp mỗi trận |
| Phục hồi | Không kẹt / giữ hướng vô nghĩa >10 s liên tục |
| So với BC ban đầu | +≥30% completed passes/10 phút trên tập kiểm thử tương đương |
| Độ ổn định | Không crash, không mất đồng bộ action ↔ hình ảnh |

Sự kiện (chuyền/sút) chỉ tính khi **có bằng chứng video**, không tính theo lệnh model phát ra. Không đòi thắng trận.

## Phân vai

- **Hermes:** M1 (harness đo video/OCR + hiệu chuẩn), điều phối, train, chạy live, verify, persist bằng chứng.
- **Sếp:** M2 (chơi 2h đa dạng bằng tay cầm thật), M3 (tiếp quản khi có failure event — nếu chọn), M4 (xác nhận nghiệm thu).
- **ChatGPT (architect):** review kế hoạch/bằng chứng qua thread khi cần.

## Rủi ro (đã ghi nhận)

- XIGNCODE3 có thể chặn ViGEmBus trong tương lai → lane dự phòng = Open Soccer/game cục bộ cho offline test; FC Online chuyển read-only; **không** tìm cách vòng anti-cheat.
- Rủi ro ban: Sếp đã chấp nhận, dùng tài khoản phụ.


## Cap nhat 18/10 (dem) - huong hoan thanh chot voi GPT (thread 6ad31f9a)

Thu tu (Hermes tu chay): `capture_guard.py` -> `full_res_capture` -> `score_events.py` (cham tay:
completed_pass/shot/goal/stuck + 50-100 nhan ground truth) -> verify live skip nut A -> **Human Demo #1**
(Sep choi tay, 15-20 phut; uu tien chuyen+phong ngu+chuyen trang thai ~40/35/15/10%) -> `episode_finalize.py`
-> BC incremental vong 1. KHONG cho detector tu dong 85/75 moi thu; KHONG thay model/DAgger. Gate M1:
timestamp dong bo, khong nhiem cua so khac, khong mat video, >=8 fps. Chi tiet: out/fc/chat/reply_20261018_0250.md.
