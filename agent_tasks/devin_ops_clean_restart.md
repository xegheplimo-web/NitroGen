# OPS CARD: Kill duplicate FC-Online bot lanes → start ONE canonical lane → verify with evidence

## TASK
Two bot lanes are running simultaneously and fighting over the virtual gamepad. You must:
1. Kill ALL `play_bc_pad.py` bot processes (both lanes, kill by PID only).
2. Start exactly ONE new canonical lane (command below), detached so it survives your session.
3. Verify with direct evidence that the bot is actually playing (frame delta + phase log + OCR head text).
4. Write an evidence report at the pinned deliverable path.

## CURRENT STATE (measured by Hermes ~11:20 local Asia/Ho_Chi_Minh, re-measure yourself)
- Lane A (WRONG, kill): python processes with CommandLine containing `agent/play_bc_pad.py --seconds 3600`
  (no --policy flag → defaults to policy_s3.pt, no record dir). Measured PIDs ~30884 (venv python) + ~2948 (uv child).
- Lane B (WRONG, kill): CommandLine containing `--policy out/fc/bc/cand_kb2v1.pt --seconds 900 --record out/fc/pad_run_kb2v1_6`.
  Measured PIDs ~36216 + ~33968. The 900 s segment may expire by itself — kill whatever remains.
- Game window "FC ONLINE" (fczf.exe) is running and foreground. DO NOT touch the game process.
- Two lanes sending input to the same game is harmful — that is exactly why both must die first.

## GOAL
Exactly ONE bot lane running the canonical command below, playing continuously, verified by direct evidence.
No duplicate lanes. No unverified "it is playing" claims.

## OWNERSHIP SCOPE
- You MAY: run PowerShell Get-CimInstance / Stop-Process (BY PID ONLY), mkdir directories, start the
  canonical lane detached, read any file under E:\NitroGen-main, write ONLY under
  E:\NitroGen-main\out\fc\ops\ and E:\NitroGen-main\agent_logs\ (plus the lane's own record dir out\fc\pad_run_kb2v1_7\).
- You MUST NOT:
  - modify any source code (agent/*.py, nitrogen/*.py are READ-ONLY);
  - delete or truncate existing data under out/fc/pad_run_kb2v1_1 .. _6 (evidence of previous runs);
  - kill ANY process whose CommandLine does NOT contain `play_bc_pad` — the Hermes gateway
    (python -m hermes_cli.main gateway run), supervisor_loop.py, code-review-graph, gpt2agent are
    OFF-LIMITS. Re-verify CommandLine immediately before every Stop-Process;
  - touch the Devin desktop app (%LOCALAPPDATA%\Programs\Devin\Devin.exe);
  - create or write anything under .devin\ (writes there are ForceAsk and will kill your session);
  - install anything or change git state.

## CANONICAL COMMAND (run from E:\NitroGen-main, detached)
mkdir E:\NitroGen-main\out\fc\ops first, then start detached via PowerShell Start-Process and capture the PID:
```
powershell -NoProfile -Command "Start-Process -FilePath 'E:\NitroGen-main\.venv\Scripts\python.exe' -WorkingDirectory 'E:\NitroGen-main' -ArgumentList '-u','agent/play_bc_pad.py','--policy','out/fc/bc/cand_kb2v1.pt','--seconds','7200','--record','out/fc/pad_run_kb2v1_7','--episode-type','bot_eval','--hud-every','10' -WindowStyle Hidden -RedirectStandardOutput 'E:\NitroGen-main\out\fc\ops\bot_lane_7_stdout.log' -RedirectStandardError 'E:\NitroGen-main\out\fc\ops\bot_lane_7_stderr.log' -PassThru | Select-Object -ExpandProperty Id"
```
Record the returned PID in your report.

## KNOWN EVIDENCE (from Hermes recon — reuse, do not re-derive)
- Frame ledger: one JSON line per frame in out/fc/pad_run_kb2v1_<n>/episode.jsonl (`wc -l` = frame count).
- Phase log with OCR head text: out/fc/pad_run_kb2v1_<n>/phases/phase_log.jsonl — each entry has a
  "head" field containing the OCR text captured at that moment (clock/score/team names appear in it).
- Prior failure mode (Hermes made this mistake — do NOT repeat it): a lane with a LIVE python process
  was claimed "playing" while frames were frozen at 44 for 6 minutes. A live process alone is NOT evidence.
- PowerShell native checks only: `ps -p` / `tasklist | grep` give false "not found" on Windows MSYS — never rely on them.

## ACCEPTANCE CRITERIA (every one needs evidence in the report)
1. After cleanup: ZERO python processes with `play_bc_pad` in CommandLine (verify with PowerShell
   Get-CimInstance before starting the new lane), then exactly 2 (parent + child) for the new lane.
2. New lane started: report the PID; out/fc/pad_run_kb2v1_7/episode.jsonl exists.
3. Frame delta > 0 measured across a >= 20 s window: two `wc -l` measurements at least 20 s apart,
   both numbers quoted in the report.
4. Phase log advancing: the tail of out/fc/pad_run_kb2v1_7/phases/phase_log.jsonl shows entries the
   lane itself created (check timestamps/entry n) — quote the last 3 entries' "head" text.
5. OCR evidence the match is live: two phase_log entries >= 30 s apart whose "head" text differs
   (clock/score/scoreboard changing). If heads are identical, say so honestly — do not claim liveness.
6. Report file at E:\NitroGen-main\out\fc\ops\devin_restart_verify.md with sections:
   STATUS (PLAYING / NOT_PLAYING / UNKNOWN), EVIDENCE (raw command outputs with timestamps),
   VERIFIED vs UNKNOWN labels, exact canonical command used, and the lane PID.
   Final line of the file MUST be exactly one of: `FINAL: PLAYING` / `FINAL: NOT_PLAYING` / `FINAL: UNKNOWN`.

## CONSTRAINTS
- Windows host, bash = git-bash/MSYS. PowerShell for process ops. Never pass /e/... MSYS paths to
  native tools — use E:/... style.
- Never `taskkill /F /IM python.exe` (kills the gateway). Kill by PID only after CommandLine verification.
- Do not force focus on the game window. If the bot log shows `unfocused -> input paused`, report it as-is.
- If the bot exits immediately or crashes, quote the stderr log you captured and stop.

## STOP CONDITIONS
- Frame delta = 0 across two 20 s-apart measurements after a clean start → write report with
  FINAL: NOT_PLAYING and stop.
- You cannot determine which processes belong to the bot after verification → write report with
  FINAL: UNKNOWN and stop.
- Any situation where killing could hit a non-bot process → stop, write report, stop.

## BUDGET
Finish within 25 minutes total. A bot-start + 2 frame measurements takes ~2 minutes; use the
remaining budget for the evidence report, not for extra retries (max 2 start attempts).
