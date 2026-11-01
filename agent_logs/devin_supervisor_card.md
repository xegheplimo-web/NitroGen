# Task: Rewrite agent/overnight_fc.py (supervisor v2) — segment-launch loop on audited heuristics

You are working in repo E:/NitroGen-main — an FC Online bot harness. A policy model drives a
virtual Xbox 360 pad (ViGEmBus) via `agent/play_bc_pad.py` to play matches. An overnight
supervisor is needed so the bot keeps playing match after match. The current draft
`agent/overnight_fc.py` has a broken `classify()`; rewrite it per this card.

## Read these first (context you need)

- `agent/play_bc_pad.py` — the bot runner. Key facts: pitch gate spec is
  `{"green_frac_min": 0.45, "dark_max": 0.12, "white_max": 0.05}` (see meta/log lines around
  line 227 and the green_frac formula around line 298); it has an `--allow-non-pitch` flag;
  it integrates `PhaseSkipper` in its non-pitch branch.
- `agent/phase_skip.py` — AUDITED waiting-screen presser (P0b audit). `ADVANCE_PROMPTS`
  (~line 82): ("tiep","tuc"), ("bo","qua"), ("het","hiep"), ("hiep","2"), ("thay","nguoi"),
  ("xem","lai"), ("nhan","nut"), ("bat","dau"), ("xac","nhan"), ... It presses ONLY after the
  same prompt is OCR-confirmed on 2 consecutive ticks (press-once, cooldown 3 s).
  `_looks_live()` (~line 139) + `_LIVE_CORE`/`_LIVE_HUD`/`_CLOCK_RE` (~line 134) detect
  live-match HUD text (clock regex + tokens like "lt","rt","ls","visitor","vs","1st","2nd").
- `agent/menu_driver.py` — OCR helpers `dump(path)`/`find(...)`/`normalize(s)` (Windows
  winsdk OCR, returns [(text, y, x)]) and a BUTTONS pad map. You will NOT press pads here —
  only reuse the OCR helpers if convenient.
- Evidence frames already on disk for the smoke test (all full-res, BGR when loaded by cv2):
  - `out/fc/_live_full.png`, `out/fc/_live_full2.png` — LIVE MATCH pitch frames (OCR reads
    a clock like "67:53", "vs AI", scoreboard names).
  - `out/fc/pad_run_kb2v1_2/hud/hud_0034.jpg` — in-match HUD snapshot (pitch).
  - `out/fc/menu_shot.png`, `out/fc/menu_after_start.png`, `out/fc/menu_back.png` —
    lineup-confirmation / club-menu frames. They are GREEN-DOMINANT but have NO live clock;
    their text carries "xac nhan" / lineup words / bottom tabs like "quan ly ct", "ttcn",
    "theo doi", "shop", "clb", "su kien".
- `agent/overnight_fc.py` — current draft. Its segment-launcher skeleton (run_segment,
  stop file, observe mode, main loop, logging) is roughly right; `classify()` is wrong
  (hand-rolled tokens misclassify lineup frames as pitch). Rewrite per this card. You may
  keep any draft structure that fits.

## Design decision — do not deviate

The supervisor NEVER presses any pad/keyboard key itself. It is a segment-launch loop:

1. `classify(frame)` -> one of: `"pitch" | "waiting" | "menu" | "loading" | "no_window"`.
   - `pitch` = live-match frame (pixel gate passes AND live HUD text present).
   - `waiting` = greenish or prompt-bearing screen WITHOUT a live clock (lineup confirm,
     post-match boards, halftime stats standalone) — safe to launch a segment: the runner's
     audited PhaseSkipper will press the correct prompt ("xac nhan", "tiep tuc", "nhan nut").
   - `menu` = club main UI (bottom-tab tokens present, no live clock) — do NOT launch a
     segment from here in v1; log + save the frame for later calibration.
   - `loading` = dark / no-text frame — wait, never press.
2. On `pitch` or `waiting`: launch one segment =
   `python agent/play_bc_pad.py --policy <policy> --seconds <segment-seconds> --record
   <out/fc/overnight/seg_<ts>> --episode-type bot_eval --hud-every 10 --allow-non-pitch`
   as a subprocess with cwd = repo root, capture the exit code. (Add `--allow-non-pitch` so
   the skipper can advance waiting screens; it is verified in the runner.)
3. After each segment: classify again and loop. Between iterations, if state is
   `loading`/`unknown`/`no_window`, sleep 8 s and re-classify.
4. Stop conditions: `out/fc/overnight/STOP` file exists, `--matches N` reached (0 = run until
   max-hours), or `--max-hours` elapsed (default 8).
5. `classify()` heuristics — port the AUDITED ones, do not invent:
   - Pixel gate: port the exact green_frac formula + thresholds from `play_bc_pad.py`
     (green_frac > 0.45, dark <= 0.12, white <= 0.05 on the downsampled frame).
   - Live HUD: reuse `phase_skip._looks_live` (import it) or replicate its token sets exactly.
   - Lineup/menu text: normalize() the OCR text; lineup-confirm signals are "xac nhan",
     "bat dau", "doi hinh" WITHOUT a live clock; club-menu signals are the bottom tabs.
   - Edge case: lineup frames are green-dominant — the pixel gate alone cannot separate them
     from pitch; the live-clock/HUD check is what separates them. Make that explicit in code.
6. OCR: reuse `menu_driver.dump(path)` (async winsdk) via the existing helpers, or import
   `_ocr` the same way the draft does. OCR cost is ~0.1-0.3 s per full-res frame — fine at
   loop granularity (once per segment boundary, not per frame).

## Safety requirements (hard)

- FORBIDDEN to import or use vgamepad in overnight_fc.py. The supervisor launches subprocesses,
  it never presses keys.
- Write scope STRICTLY: `agent/overnight_fc.py` ONLY. Do not touch `play_bc_pad.py`,
  `phase_skip.py`, `menu_driver.py`, `DECISIONS.md`, `GATE_STATUS.md`, or any other file.
  No new files besides the one deliverable.
- FORBIDDEN: creating/writing anything under `.devin/` (scaffold writes hit ForceAsk and kill
  the session), `.serena/` scaffolding, pyproject/setup files, git commits, git branches.
- Do not write `.agent_report.md`.
- Keep the docstring honest: Practice/Kick-off offline only (EA anti-cheat constraint),
  never online modes.

## Acceptance criteria — run them yourself and print results

1. `python -m py_compile agent/overnight_fc.py` -> exit 0.
2. Smoke-test `classify()` on the 8 evidence frames listed above (cv2.imread, convert
   BGR->RGB before calling if the draft expects RGB — check the draft's convention). Expected:
   - `_live_full.png` -> pitch; `_live_full2.png` -> pitch; `hud_0034.jpg` -> pitch;
   - `menu_shot.png`, `menu_after_start.png`, `menu_back.png` -> waiting or menu
     (NOT pitch). Zero pitch-labels on menu/lineup frames = PASS.
   Print a per-frame table with the label. Then also run the OCR path once on
   `_live_full2.png` and print the OCR text + computed features (green_frac, dark, white,
   clock hit) so the decision is auditable.
3. `python agent/overnight_fc.py --once --observe` -> exit 0, appends one row to
   `out/fc/overnight/overnight.jsonl`, no crash, no pad presses (the game may be closed or
   mid-match — either outcome must be handled cleanly).
4. `git status --short` shows ONLY `agent/overnight_fc.py` (plus the pre-existing modified
   files record_pad.py/phase_skip.py/eval_run.py/build_bc_dataset.py/auto_train_install.ps1/
   DECISIONS.md/GATE_STATUS.md and untracked audit_phases.py/.agent_report.md/.serena/ —
   those existed before you; do not modify them further).
5. End your run with a short stdout summary: what changed, the smoke-test table, surprises.
