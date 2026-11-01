# PILOT_RUNBOOK.md — GATE-B human-pilot capture operator manual

Audience: Sếp (the pilot) + whoever launches the capture. One pilot session =
one real FC Online match stretch recorded with real input, radar and video,
gated by a 20 s quality check before the long haul.
**No model ever runs. No pad is ever pressed by software. No menus are
driven.** The holdout (session2) is never touched.

## 0. One-time setup

- FC Online running, a match or arena ready to play.
- Real input: Xbox/XInput controller **or** real keyboard. (Virtual/synthetic
  input is ignored by the game — record_pad D-013; this harness never injects.)
- Repo venv: `E:/NitroGen-main/.venv/Scripts/python.exe` (has cv2/torch; the
  recorder itself needs only cv2/numpy).
- Worktree for these tools: `E:/NitroGen-main-worktrees/T-116`. Run every
  command from that directory. `--out` may point anywhere — prefer
  `E:/NitroGen-main/out/fc/dataset/<name>` so the manifest pipeline sees it.

## 1. Commands — the three contexts

Play a normal match stretch with an attacking emphasis:

```
E:/NitroGen-main/.venv/Scripts/python.exe -m agent.pilot_recorder \
    --out E:/NitroGen-main/out/fc/dataset/pilot_attack_01 --seconds 600 \
    --context attack --gameplay-version "FC Online gameplay 12th 30/03/2026"
```

Defensive emphasis (pressing, jockeying, LB player-switch demos — S10 needs
real LB presses; the bot presses LB 0 times):

```
E:/NitroGen-main/.venv/Scripts/python.exe -m agent.pilot_recorder \
    --out E:/NitroGen-main/out/fc/dataset/pilot_defense_01 --seconds 600 \
    --context defense --gameplay-version "FC Online gameplay 12th 30/03/2026"
```

Mixed / free play:

```
E:/NitroGen-main/.venv/Scripts/python.exe -m agent.pilot_recorder \
    --out E:/NitroGen-main/out/fc/dataset/pilot_mixed_01 --seconds 900 \
    --context mixed --gameplay-version "FC Online gameplay 12th 30/03/2026"
```

Options that matter:

- `--input-source pad` (default) | `keyboard` — keyboard is record-only
  (digital snap; stick = WASD/arrows, Z/X/C/V = pass/shoot/lob/through,
  Q/E = LB/RB, Shift = sprint).
- `--calibration-seconds 20` — the QA window length. Don't shorten it below
  ~15 s; the gate needs enough frames to see bounce/drop/stuck signatures.
- `--fps 15` (default), `--title "FC ONLINE"` (window title match).
- `--gameplay-version` is free text kept verbatim in meta.json — write the
  actual patch name; April-2026 gameplay update notes go there too.

## 2. The QA gate (what happens at second 20)

After `--calibration-seconds` the harness scores the label stream and writes
`pilot_qa.json`:

- **PASS** → a `[pilot] QA gate PASS` line prints and recording continues to
  `--seconds`. Nothing for you to do.
- **FAIL** → `[pilot] QA gate FAIL -> abort (<reasons>)`, process exits with
  **exit code 4** (exit 4 = QA gate fail), `pilot_qa.json` carries
  `verdict: "FAIL"` + `reasons`.
  The partial dir is kept as evidence; mark it unusable and re-run — the
  point of the gate is *not* to burn an hour on a broken capture.

Metrics (all thresholds are `--qa-*` flags, defaults in parentheses):

| metric | meaning | default limit |
|---|---|---|
| `timestamp_skew_ms_p50/p95` | jitter of inter-frame dt vs 1000/fps | p95 ≤ 30 ms |
| `drop_frame_rate` | expected-vs-observed slot loss | ≤ 0.05 |
| `double_label_count` | duplicate frame indices + sub-frame button bounce | 0 |
| `stuck_button_count` | digital token held ≥ 3 s continuously | 0 |
| `keyboard_vs_pad_mismatch` | rows where the raw input word disagrees with emitted tokens | 0 |
| `radar_coverage` | frames with an ok radar row | ≥ 0.5 |

Exit codes: `0` completed + QA pass · `4` QA gate fail · `2` setup abort
(window not found / no controller / game stack missing).

## 3. While recording — do / don't

DO:

- Keep the FC Online window **focused** the whole time (focus loss pauses
  capture; frames while unfocused are never written).
- Play normally — the goal is real football inputs: LB switches, A passes,
  B shots, sprint, stick movement. Defense context especially needs real
  LB pressing patterns.
- Let the radar HUD stay visible (bottom-centre minimap is the geometry
  source for skill tags).
- Note the gameplay build you were on — it goes in `--gameplay-version`.

DON'T:

- **No Alt-Tab / no other window on top of the game** — the occlusion guard
  drops contaminated frames (D-23); a covered game yields radar_coverage
  failures.
- Don't use the bot/overlay tools in parallel — the live supervisor must not
  share the capture window or the XInput pad.
- Don't hold a button down for minutes "to be safe" — that's exactly the
  stuck-button signature the gate rejects.
- Don't open menus mid-recording expecting them to be skipped — menu frames
  land in the stream (pitch gate keeps them out of training, but radar rows
  go dark).
- No injected/synthetic input, no macro tools — labels must be physical.

Stop cleanly: `Ctrl+C` in the console, or create `<out>/.stop` — both let
video/meta close properly. A hard kill loses video.mp4's moov atom (the JPEG
frames survive either way).

## 4. Where artifacts land

`out/fc/dataset/<name>/`:

| file | content |
|---|---|
| `dataset.jsonl` | per frame: `i, t, t_ns, file, buttons, lx/ly, lt/rt, pitch gates, raw, keys` |
| `radar.jsonl` | per frame: `i, t, ok, n, blobs` (radar blob classes own/opp/marker/other) |
| `frames/NNNNNN.jpg` | 256x256 frames (crash-safe evidence, `i` == file number) |
| `video.mp4` | convenience replay |
| `pilot_qa.json` | the calibration-gate verdict + metrics + thresholds |
| `meta.json` | `episode_type=human_pilot`, `label_source=HUMAN`, `context`, `gameplay_version`, `rights_status=own`, input scheme, argv |

## 5. After the session

- Tag candidates offline (no game needed):

```
E:/NitroGen-main/.venv/Scripts/python.exe -m agent.skill_tagger \
    --sessions E:/NitroGen-main/out/fc/dataset/pilot_mixed_01 \
    --out E:/NitroGen-main/out/fc/skill_tags.jsonl --attack-direction auto
```

  Produces `skill_tags.jsonl` (switch/pass/shot/defense/null candidates) +
  `skill_tags.summary.json` (coverage ledger). Repeat on every VALID dir or
  use `--ledger E:/NitroGen-main/out/fc/ledger.jsonl` for all of them.

- Profile a bot segment (optional, for the 9.6 fps question):

```
python agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt --seconds 90 \
    --record out/fc/seg_profile --radar-log --stage-timing
```

  → `<record>/stage_timings.jsonl` per-frame stage ms (capture/preprocess/
  inference/radar/pad/log/other).
