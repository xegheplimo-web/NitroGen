# FC-P0 Golden Replay Audit — Functional Core / Imperative Shell split

Date: 2026-11-01 · Data: `out/fc/pad_run_s3_dc1` (6404 gated frames / 951 s,
radar+DC on), `out/fc/pad_gate_kb2v1` (6936 f), `out/fc/pad_run_kb2v1_2` (5190 f).
Code: `agent/play_core.py` (core), `agent/play_bc_pad.py` (shell),
`agent/golden_replay.py` (offline replay harness), tests `play_core_test.py` +
`golden_replay_test.py`.

## 1. Core/Shell boundary map

| | Functional Core — `agent/play_core.py` | Imperative Shell — `agent/play_bc_pad.py` |
|---|---|---|
| Owns | sigmoid thresholding (`thresh`/`--thresholds`), min-hold (`--btn-min-hold`), stick EMA + deadzone (`--stick-ema`, `--stick-threshold`), DC overlay wiring (press_hist deque maxlen=200, `decide` call, LB append + hold arm) | window find/focus, DXGI capture, capture guard, pitch gate, frame stacking, torch model, `radar_extract` crop, PhaseSkipper, ViGEm pad (reset/press/update), every file writer (episode/probs/radar/dc_log/hud/frames/mp4/meta/summary), `.stop`, argparse |
| Inputs | `probs` (21 sigmoids), `lx_raw/ly_raw`, `now_s` (injected clock), `radar_state` dict | the world |
| Output | `PadCommand{buttons, held, lt, rt, lx, ly, dc}` — pure data | pad state + logs |
| State | `hold{}`, `ema_lx/ly`, `press_hist` (only when DC on) | `hist` frame deque (model input), skipper/guard/cap objects |
| Reset | `core.reset()` on every pause branch (unfocused / occluded / off-pitch) — same two vars the old code cleared | calls `pad.reset()`+`pad.update()` alongside |

Boundary rule that fell out of the data: **the seam is the gated frame**.
episode/probs/radar/dc_log are all keyed by the same `i` (logged only on
pitch-gated frames), so a per-frame pure function reproduces every stream.

Skipper note: `PhaseSkipper.maybe_advance` presses A **directly** on the pad
between frames (`menu_driver.press` = press+update+release+update); its presses
never enter `pressed`/`press_hist`/episode.jsonl. It therefore stays in the
shell — there is no frame-state for the core to compute. The card's
`skipper_state` input maps to "no observable effect on the frame command".

## 2. Replay methodology

- `replay_dc`: rebuild press_history from episode (`buttons` minus the LB the
  overlay itself appended on `action=="switch"` frames) + radar rows; `now_s` =
  dc_log `t` (the exact clock `decide` saw). Compare `(action, reason, state)`.
- `replay_pad`: feed `probs.jsonl` + radar rows through **PlayCore end-to-end**
  (press history built by the core itself — cascades included); compare pad
  state = button **set** + `lt`/`rt` + `lx`/`ly`. `held` also reported.
- Ball: `pick_ball_for_record` auto-selects the pick version that reproduces
  dc_log's `ball` field. **s3dc1 ran radar.py @bcfa443 (pre-D-31)** — the run
  (14:06) predates the BallPicker commit (8237ca3, 15:57) — so `legacy` is used:
  it reproduces `ball` on **6404/6404** frames. Current `pick_ball` (D-31)
  diverges on 3449 frames (by design — it rejects the static pitch-mark dots
  the old code picked).
- Hidden resets: non-pitch iterations clear hold+EMA but are **not logged**.
  Heuristic: `dt > 0.5 s` between logged frames ⇒ ≥1 skipped iteration
  (a pitch iteration incl. OCR tops out ~0.35 s; 0.5 s = ~6 pitch periods).
- Tolerances: `lx/ly` within 0.002 (inputs logged at 3 decimals, EMA drifts the
  last digit); buttons compared as sets (pad sees a set; order is diagnostic).
  `held` compared strictly — it is part of episode.jsonl.

## 3. Results

| Gate | Dataset | Match | Mismatches |
|---|---|---|---|
| G-DC | s3dc1 `dc_log.jsonl` | **99.766 %** | 15 / 6404 |
| G-Golden | s3dc1 `episode.jsonl` | **99.219 %** | 50 / 6404 (btn 17, held 14, lx 7, ly 23, trig 0; DC-cascade incl.) |
| G-Golden | kb2v1 `pad_gate` | **99.784 %** | 15 / 6936 |
| G-Golden | kb2v1 `run_2` | **99.152 %** | 44 / 5190 (77.6 % pitch → more flickers) |
| perception | s3dc1 `ball` field | **100.000 %** | 0 / 6404 |

Reproduce: `.venv/Scripts/python.exe agent/golden_replay.py out/fc/pad_run_s3_dc1 out/fc/pad_gate_kb2v1 out/fc/pad_run_kb2v1_2` (exit 0 ⇔ all ≥99 %).

## 4. Residual analysis — why not 100 %

All inspected mismatches are **data-precision artifacts, not logic errors**:

1. **`t` rounding (3 decimals) → DC boundary flips** (~15 dec / ~30 pad frames).
   `_observe_presses` prunes `_switches` at `t < now-60`; with logged-rounded
   times a stored edge entry (e.g. held-LB at t=86.603 vs cutoff 86.603) flips
   on float noise — measured live-kept vs replay-pruned at i=1463. Follow-on
   frames cascade (cooldown, held-LB position).
2. **Hidden non-pitch flickers** (<0.5 s holes are indistinguishable from the
   skipper's 1.2 s-period OCR ticks ~0.15–0.35 s). Each missed reset costs a
   held-press and/or a short EMA transient — seen as `held`/`lx` diffs and as
   spurious-extra presses at flicker frames (e.g. kb2v1_2 i=3000, 3130).
3. **Quantization edges**: `probs.p` at 4 decimals (p=0.5000 → unrounded
   0.4999/0.5001 unknowable; i=182), deadzone boundary `|ema|≈0.25` → `lx`
   0-vs-nonzero flips, `lx_raw/ly_raw` at 3 decimals → ±0.001 EMA drift.

## 5. Missing-field proposals for future golden records

To make runs *exactly* replayable, add (cheap, append-only):
1. **`t_ns` or unrounded `t`** in episode/dc_log (float64 or int64 ms) — kills
   residual class 1 entirely.
2. **A per-iteration marker for skipped frames** — either `gate:0` rows in
   episode.jsonl (index continues) or a `resets`/`skipped_i` list in
   summary.json — kills class 2 (the dominant pad-stream residual).
3. **Unrounded `p`, `lx_raw`, `ly_raw`** in probs.jsonl (or float32/float16) —
   kills class 3.
4. **`radar_version` / picker id in meta.json** — the ball pick is part of the
   decision input; recording its version removes the auto-detect guesswork.
5. **`dc_cfg` snapshot in meta.json** — DefenseConfig used (already implied by
   flags; explicit is safer for defaults drift).

## 6. Gates

| Gate | Result |
|---|---|
| G-Test | 58 unittest PASS (`play_core_test` 16, `golden_replay_test` 10, `defense_dc_test`, `radar_test`); `py_compile` rc=0 all touched files |
| G-DC | 99.766 % ≥ 99 % |
| G-Golden | 99.219 % / 99.784 % / 99.152 % ≥ 99 % (three lanes) |
| G-Int | 29 CLI flags byte-identical vs bcfa443 (`--help` verified); shell calls pure `PlayCore.step`; core purity pinned by AST tests (no cv2/torch/vg/win32/time/os/sys/json/file calls) |
