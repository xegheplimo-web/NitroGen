# JOB #3 — kb4_posfix: retrain pos_weight cap 8.0 (spam fix, single-variable A/B vs kb3)

## CONTEXT (đã verify độc lập — không cần khám phá lại)

- Champion: `out/fc/bc/policy_s3.pt` — holdout macro_f1 0.2283, **SOUTH spam 56.8%** (true 12.7%), RT spam 1.6% (true 2.1%). Champion TỰ NÓ đã spam SOUTH.
- Candidate kb3 (`cand_kb3_idle01.pt`): macro_f1 0.2750 (+0.0467) NHƯNG spam SOUTH 96.2% / RT 39.5% → **PROMOTION REJECTED** (job #1).
- Root cause ĐÃ ĐO (không đo lại): spam là lỗi MODEL, không phải lỗi threshold. `agent/calibrate_thresholds.py` trên kb3: precision SOUTH = 0.097 **ngay cả tại threshold 0.9** (head bão hòa); calibration macro F1 rơi 0.440→0.355. ⇒ Fix duy nhất đúng: giảm pos_weight lúc train.
- pos_weight hiện tại (auto `np.clip(neg/pos, 1.0, 50.0)`, in trong log train): EAST 2.3, LEFT_TRIGGER 50.0, NORTH 50.0, RIGHT_SHOULDER 7.9, RIGHT_TRIGGER 3.6, **SOUTH 16.2**, WEST 50.0.
- Data: `out/fc/bc/replay_kb3_idle01.npz` (27,968 frames; session1 + humandemo1_kb2; idle weight 0.25 đã bake trong `weights` array; train tự đọc `d["weights"]`). **DÙNG LẠI NGUYÊN — không build lại.**
- Recipe kb3 (baseline so sánh): warm-start `--init-from out/fc/bc/policy_s3.pt`, epochs 8, patience 3, val_mode middle. kb4 = CÙNG recipe, chỉ khác pos_weight cap. Single variable.
- Eval gate mới (job #2 vừa thêm vào `agent/eval_checkpoint.py`): tự verdict CANDIDATE_FAIL khi `predicted_south_spam_rate > 2× true` hoặc `predicted_rt_spam_rate > 2× true` (spam factor 2.0, stick eps 0.15 — mặc định).
- GPU shared: bot lane 8 (PID 3432/2816) đang chơi, dùng ~4GB/24GB. Train ResNet-18 batch 64 vừa đủ. **KHÔNG restart bot.**

## TASK

1. **`agent/train_bc.py`**: thêm flag `--pos-weight-cap` (float, default None).
   - None ⇒ hành vi cũ y nguyên: `np.clip(neg / np.maximum(pos, 1.0), 1.0, 50.0)`.
   - Khi set ⇒ `np.clip(neg / np.maximum(pos, 1.0), 1.0, args.pos_weight_cap)`.
   - KHÔNG đổi gì khác. Diff tối thiểu.
2. **Train kb4** (VRAM check trước: `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` ≥ 8000 thì chạy; dưới thì chờ 60s và check lại, tối đa 5 lần):
   ```
   E:/NitroGen-main/.venv/Scripts/python.exe -u agent/train_bc.py out/fc/bc/replay_kb3_idle01.npz --out out/fc/bc/cand_kb4_posfix.pt --init-from out/fc/bc/policy_s3.pt --epochs 8 --patience 3 --pos-weight-cap 8.0
   ```
   (Lưu ý: `npz` là ARG VỊ TRÍ — đứng trước các flag. Tee stdout+stderr vào `agent_logs/kb4_posfix.log`.)
3. **Eval holdout LOCKED** (không train trên nó, chỉ eval):
   ```
   E:/NitroGen-main/.venv/Scripts/python.exe -u agent/eval_checkpoint.py --npz out/fc/bc/replay_s2run_holdout.npz --champion out/fc/bc/policy_s3.pt --candidate out/fc/bc/cand_kb4_posfix.pt --json out/fc/bc/eval_kb4_posfix.json
   E:/NitroGen-main/.venv/Scripts/python.exe -u agent/eval_idle_metrics.py --npz out/fc/bc/replay_s2run_holdout.npz --eval-json out/fc/bc/eval_kb4_posfix.json
   ```
   (Flag eval là `--json` store_true + path — đúng như eval_kb3 đã chạy. eval_idle_metrics merge 3 metric vào JSON.)
4. **Report** `E:/NitroGen-main/agent_logs/kb4_posfix.md`: cycle ID `kb4_posfix`, timestamp start/end, pos_weight thực tế in ra, bảng epoch, bảng eval (macro_f1 champion/candidate, per-action P/R/F1, 3 metric spam: predicted_idle_ratio / predicted_south_spam_rate / predicted_rt_spam_rate), **verdict do gate tính** (CANDIDATE_PASS / CANDIDATE_FAIL + reason), và dòng rõ ràng: "KHÔNG promote — chờ Hermes verify + gameplay test".

## ACCEPTANCE CRITERIA (Hermes verify độc lập sau khi Devin xong)

- Diff `train_bc.py` chỉ thêm flag, hành vi default không đổi.
- `cand_kb4_posfix.pt` + manifest json + `eval_kb4_posfix.json` (có đủ 3 metric sau merge) tồn tại.
- Report paste stdout THẬT (số pos_weight, epoch lines, eval metrics) — không report số bịa.
- Verdict trung thực: nếu Δmacro_f1 ≤ 0 hoặc spam > 2× true ⇒ ghi CANDIDATE_FAIL + nguyên nhân. **KHÔNG BAO GIỜ báo PASS chỉ vì loss giảm.**

## CONSTRAINTS

- **KHÔNG tạo/ghi file trong `.devin/`** (ForceAsk → chết phiên non-interactive). Bỏ qua toolchain-setup hook, không scaffold config/toolchain files.
- KHÔNG đụng: lane 8 (PID 3432/2816), watcher (PID 12416), `champion.json`, `policy_s3.pt`, `replay_s2run_holdout.npz`, `eval_kb3_idle01.json`, các npz gốc, `cand_kb3_idle01.*`.
- KHÔNG promote, KHÔNG sửa champion.json, KHÔNG restart/kill bất kỳ process nào.
- Whitelist ghi: `agent/train_bc.py`; `out/fc/bc/cand_kb4_posfix.*`; `out/fc/bc/eval_kb4_posfix.json`; `agent_logs/kb4_posfix*`. Mọi path khác = READ-ONLY.
- Python duy nhất: `E:/NitroGen-main/.venv/Scripts/python.exe` (numpy 2.5.4 + torch 2.6.0+cu124). Nếu import numpy lỗi `No module named 'numpy._core._multiarray_umath'` ⇒ env parent bị PYTHONPATH bẩn — spawn subprocess với env sạch (bỏ PYTHONPATH/PYTHONHOME).
- Kiểm numpy trước khi train: `python -c "import numpy; print(numpy.__version__)"` phải ra 2.5.4.

## STOP CONDITIONS

- VRAM free < 8000 MiB sau 5 lần chờ → dừng, ghi BLOCKED vào report, thoát.
- Train crash 2 lần cùng lỗi → dừng, ghi nguyên nhân + log, thoát.
