# PLAN — Continuous Learning v1 (chốt với ChatGPT, 2026-10-18)

Mục tiêu: bot **tốt dần qua từng trận**, nhưng checkpoint chỉ được thay khi đủ bằng chứng.
Không đổi backbone (ResNet-18 stack-3), không GRU/RL/VLM trong vòng này.

## Nguyên tắc bắt buộc

1. **Champion bất biến** — chỉ thay checkpoint giữa các trận, luôn có đường rollback.
2. **Không có nhãn mới thì không BC incremental** — hành động bot tự sinh KHÔNG phải ground truth.
3. **Chỉ ghi `IMPROVED` khi có bằng chứng gameplay** — qua offline eval thì chỉ là `CANDIDATE_PASS`.

## Vòng lặp

```
trận kết thúc (episode.jsonl + video + HUD + meta)
   → episode_finalize.py   (VALID/INVALID + provenance)
   → replay_buffer.py      (tách human_demo / human_correction / bot_eval)
   → train_incremental.py  (challenger từ champion: backbone LR 1e-5, head LR 1e-4, 2–4 epoch)
   → eval_checkpoint.py    (holdout cố định + F1 theo nhóm action)
   → promote.py / rollback.py  (atomic pointer, chỉ khi PASS)
```

## Loại episode

| Loại | Vai trò |
|---|---|
| `human_demo` | nhãn BC chính, giữ kỹ năng nền |
| `human_correction` | nhãn BC ưu tiên 1 — sửa đúng chỗ bot sai |
| `bot_eval` | **chỉ để đánh giá/chọn chỗ cần correction** — không vào train |

## Chống trôi

- Khởi tạo từ champion; dữ liệu cũ 70–80 %, dữ liệu mới có nhãn sạch 20–30 %.
- Anchor replay ≥15 % batch từ dữ liệu chuyên gia gốc.
- Sample theo phiên/tình huống, không theo frame liền kề.
- Rollback khi: F1 nhóm action quan trọng giảm >2 điểm %, tần suất nhãn hiếm (S) lệch mạnh, tỷ lệ kẹt tăng,
  lỗi runtime/môi trường.

## Định nghĩa "tốt hơn"

- Screening: 3 trận/champion + 3 trận/challenger (loại candidate kém).
- Promotion: ≥10 trận/model, điều kiện sân/đối thủ tương đương, xen kẽ model.
- Metric: `completed_passes/10'`, `shots/10'`, `stuck_events/10'`, `interventions/10'`, `full_match_completion`.
- `IMPROVED` = một metric chính tăng ≥20 % tương đối, các metric còn lại không giảm đáng kể, bootstrap 95 % dương.

## Nhịp

5–10 phút xử lý sau mỗi trận là chấp nhận được. Trận bot thuần → chỉ phân tích + xếp hàng correction;
trận có human correction → train candidate ngay.

## Checklist triển khai

| Ngày | File | PASS gate |
|---|---|---|
| 1 | `episode_finalize.py` | 100 % episode có verdict VALID/INVALID + provenance |
| 2 | `label_corrections.py`, `replay_buffer.py` | không có bot action gắn nhãn human; không rò rỉ holdout |
| 3 | `train_incremental.py` | train tái lập, checkpoint cũ nguyên vẹn, loss hữu hạn |
| 4 | `eval_checkpoint.py`, `score_events.py` | phát hiện suy giảm nhóm action; metric có UNKNOWN |
| 5 | `promote.py`, `rollback.py`, `learning_loop.py` | thử promote/rollback, mất nguồn giữa chừng, 1 bot process, không đổi model giữa trận |

Nguồn: trao đổi ChatGPT thread `6ad31f9a…` (reply3), lưu ở `out/fc/chat/reply3.md`.
