# GPT Consult — T1-r6 fresh-45 plan (2026-11-01, conv 6ae73510)

## Verdict: CONDITIONAL GO (fresh-45)

1. **Pad-slot hypothesis** — trung bình–cao thuyết phục về orchestration bug (2 actuators + 2 VX360Gamepad concurrent; protocol r6 first attempt sai thứ tự), nhưng CHƯA chứng minh cơ chế pad-slot. r5 đáp ứng 4/24 responder với cùng pipeline; r6 response 0/7 có thể do pad-slot, hoặc n=7 quá nhỏ (P(0|16.7%) = 29%).
2. **Preflight** (P0): kill mọi bot/actuator; đếm ViGEm virtual pad trong PnP; git status mức process. P1: probe XInput slot read-only. P2: test input hiển thị trong menu bằng chính pad actuator (LB trong menu) — cần record bằng chứng.
3. **Fresh-45 APPROVED** với điều kiện: preflight sạch → bot vào menu → tạo trận mới → kill bot → cleanup pad/process → 2-3s → launch DUY NHẤT một actuator --wait-match 120 --out t1r6_factorial_v3 (seed cố định, không chọn theo response). Giữ 2×2, 40+5. 13 records run trước giữ nguyên, tag `ABORTED_PROTOCOL_INVALID`, KHÔNG gộp.
4. **Rủi ro phải báo Sếp**: fresh match không bảo đảm pad được rebind; cần ghi bằng chứng process-count, pad-count, XInput slot, preflight results trước trial 1.
5. **Nếu fresh-45 vẫn 0%**: diagnostic stepdown (không tự tạo thêm trials/expansion): P0 probe XInput/pad identity/forward visibility, P1 visual probes keydown, P2 thêm radar sample-stream quanh keydown + PNG before/after (15-30 phút), P3 --no-press control-only baseline cùng trận.

## Armour over the fresh-45 protocol
- Single actuator only; pad được spawn duy nhất sau khi game vào trận; pad.reset() trước; **tránh điều kiện hai pad concurrent**.
- Preflight process+device evidence trước trial 1.

---
*Generated from GPT-5.3-flash browser consult on 2026-11-01.*
