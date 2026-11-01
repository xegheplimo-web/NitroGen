# Devin Task: FC Online — Combined Replay Buffer + Idle-Frame Downweighting (kb3_idle01)

**Context:** Hermes is the Lead Orchestrator. You (Devin) are the ONLY coding agent.
**You build a training job for the FC Online bot. You do NOT touch the bot or the champion.**

## Current state (verified 2026-11-01 11:48 Asia/Ho_Chi_Minh)

- Bot lane 8 is RUNNING: PID 3432 (parent) + PID 2816 (child uv python) — `play_bc_pad.py --policy out/fc/bc/cand_kb2v1.pt --seconds 7200 --record out/fc/pad_run_kb2v1_8`. **DO NOT TOUCH. DO NOT KILL. DO NOT MODIFY.**
- Champion: `out/fc/bc/policy_s3.pt` (button_acc 0.9728 on session1 val, macro_f1 0.2283 on holdout session2)
- Candidate playing: `out/fc/bc/cand_kb2v1.pt` (button_acc 0.8917, macro_f1 0.2688 — +0.0405 over champion, PASS on holdout)
- GPU: RTX 3090, 3976/24576 MiB used, 21% util — plenty of VRAM for concurrent training.

## Data audit findings (verified 2026-11-01 12:00)

1. **Combined session1 + humandemo1_kb2 = 27,968 frames; 40.1% are FULLY IDLE** (no button + no stick). The bot learns "stand still" because it's the majority class in training.
2. `session1` (10,597): 24.3% idle; `humandemo1_kb2` (17,371): 49.8% idle.
3. **Distribution mismatch:** train has RT 26.8% vs holdout 2.1%; train EAST 25.9% vs holdout 44.5% → candidate spams SOUTH (1190 predicted vs 189 true) and RT (983 vs 53) on holdout.
4. **`replay_buffer.py` discover() bug:** `d.name.startswith(("session", "human", "corr"))` does NOT recognize `run_20261101_humandemo1_kb2` — so the newest human demo session (17,371 frames) is never included in the replay buffer automatically.

## Task

Build a combined replay buffer (session1 + humandemo1_kb2) with idle-frame downweighting, train a challenger warm-started from the champion, evaluate on the LOCKED holdout session2, and report metrics. **Do NOT auto-promote.**

### Step 1: Build combined dataset (idle downweighting)

Write a script `agent/build_replay_kb3.py` that:
1. Loads `out/fc/bc/session1.npz` (10,597) + `out/fc/bc/v1_kb2.npz` (17,371)
2. Computes a weights array: **1.0 for frames with ANY active button OR stick movement; 0.25 for fully idle frames (no button AND no stick)** — with stick threshold `|lx| > 0.01 OR |ly| > 0.01`
3. Concatenates files/buttons/axes/session_ids with session_ids: 0 for session1, 1 for humandemo1_kb2 (so the stack loading clamps at session boundaries)
4. Writes `out/fc/bc/replay_kb3_idle01.npz` (files/buttons/axes/session_ids/weights) + a manifest JSON `out/fc/bc/replay_kb3_idle01.json` (frame counts, idle fraction, weight distribution, per-session counts)
5. Excludes `session2.npz` (LOCKED holdout — never train on it) and `session3.npz` (INVALID, 0 buttons, 0 stick, 12,655/50,622 frame mismatch)

### Step 2: Train challenger

```bash
cd E:/NitroGen-main
.venv/Scripts/python.exe -u agent/train_bc.py out/fc/bc/replay_kb3_idle01.npz \
  --epochs 8 --batch 64 --lr 3e-4 --init-from out/fc/bc/policy_s3.pt --lr-backbone 3e-5 \
  --val-mode middle --out out/fc/bc/cand_kb3_idle01.pt
```

- **Do NOT change `train_bc.py`** — the weights mechanism already exists via `d["weights"]` in the npz.
- If `train_bc.py` fails or a genuine bug blocks the task, fix it minimally and document the fix.

### Step 3: Evaluate on the LOCKED holdout

```bash
.venv/Scripts/python.exe -u agent/eval_checkpoint.py --npz out/fc/bc/replay_s2run_holdout.npz \
  --champion out/fc/bc/policy_s3.pt --candidate out/fc/bc/cand_kb3_idle01.pt \
  --out out/fc/bc/eval_kb3_idle01.json
```

### Step 4: Report metrics

Write `out/fc/bc/eval_kb3_idle01.json` with:
- macro_f1, button_acc, axis_mae (champion vs candidate)
- per_action precision/recall/f1/support for EAST, NORTH, RIGHT_SHOULDER, RIGHT_TRIGGER, SOUTH, WEST
- **NEW: predicted_idle_ratio** — fraction of holdout frames where the model predicts no button AND no stick movement
- **NEW: predicted_south_spam_rate** — predicted SOUTH count / holdout frames
- **NEW: predicted_rt_spam_rate** — predicted RIGHT_TRIGGER count / holdout frames
- verdict: CANDIDATE_PASS if macro_f1 gain >= 0.01 and no per-action drop > 0.02

### Step 5: Report to `E:/NitroGen-main/agent_logs/kb3_idle01.md`

Include:
- Combined dataset stats (frame counts, idle fraction, per-button distribution)
- Training history (per-epoch train_loss, val_loss, val_button_acc, seconds)
- Holdout eval: macro_f1, button_acc, axis_mae, per-action, predicted_idle_ratio, predicted_south_spam_rate
- Verdict (CANDIDATE_PASS or FAIL) + reason
- Any deviations from the task

## Constraints

- **DO NOT TOUCH the running lane:** PID 3432 (parent) + PID 2816 (child uv python)
- **DO NOT TOUCH the champion:** `out/fc/bc/policy_s3.pt`, `champion.json` (read-only)
- **DO NOT TOUCH the locked holdout:** `out/fc/bc/session2.npz`, `out/fc/bc/replay_s2run_holdout.npz` (read-only)
- **DO NOT AUTO-PROMOTE:** champion.json stays policy_s3.pt, the bot keeps playing cand_kb2v1.pt
- **DO NOT MODIFY** play_bc_pad.py, train_bc.py, eval_checkpoint.py, replay_buffer.py — unless a genuine bug blocks the task
- **Do NOT train on locked holdout or eval data**
- **Do NOT use the 642 bot self-play frames as ground truth** (no human labels)
- **Do NOT train on session3 (INVALID)**, session4 (tiny, no verdict), or kb3_lb_switch (no verdict)

## Expected outputs (Hermes will verify independently)

1. `out/fc/bc/replay_kb3_idle01.npz` exists with 27,968 frames (10,597 + 17,371)
2. `out/fc/bc/replay_kb3_idle01.json` manifest with idle fraction ~14.4% (after downweighting)
3. `out/fc/bc/cand_kb3_idle01.pt` exists with a training manifest
4. `out/fc/bc/eval_kb3_idle01.json` exists with verdict + all metrics
5. `out/fc/bc/champion.json` is UNCHANGED (path still policy_s3.pt)
6. The lane 8 is STILL RUNNING (PIDs 3432 + 2816)
7. `agent_logs/kb3_idle01.md` report exists
