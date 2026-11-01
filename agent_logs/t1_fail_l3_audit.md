# T1 FAIL_L3 — offline audit (job fcp0 / T1-r2)

Evidence: `out/fc/actuator_test_20261101_143504/` (45 trials, live 14:35:04→14:40:57,
verdict FAIL_L3: press 4/30 = 13.3%, control 2/15 = 13.3%, L1/L2 clean).
Method: re-ran `agent/radar.py:extract()` on every saved before/after PNG crop
(box=(0,0,1,1), stdlib port of phase heuristics from `phase_button_stats.py`).

## 0. Caveat discovered first — ball candidate is a static artifact

`pick_ball` (same heuristic live and in this audit) locks onto fixed pitch-mark
blobs, not the real ball: the candidate `(0.4742, 0.1162)` repeats **bit-identical
across 20/45 crops spanning ~4 min** (area 5-7, rgb ~143,160,130 — a grey pitch
mark at top-centre). A second repeated candidate `(0.167-0.175, 0.532)` sits on
the left penalty mark. Consequences:

- `dist(marker, ball)` below is computed against a *suspect* ball — treated as
  weak evidence only.
- `phase` (ATTACK/DEFENSE via ball half) is formally unreliable; corroborated
  independently by the blob-centroid action-zone proxy (robust, no ball needed).
- The live harness's `_valid()` also used this ball candidate — same blindness.

## 1. Classification of the 6 responded records

PNG pairs inspected visually; numbers from `records.jsonl` l3 + PNG re-extract.

| rec | kind | jump | j1 (+1s) | j2 (+2s) | visual verdict | confidence |
|-----|------|------|----------|----------|----------------|------------|
| t06 | control | 0.260 | 0.126 | 0.260 | '+' rebounds onto a different own defender inside the box — real rebind, **late-window** | high (real), looks like game auto-switch in a box scramble |
| t10 | press 200 | 0.303 | 0.175 | 0.303 | '+' near left box → bottom-left defender; **real rebind, late-window** | high (spec already confirmed visually) |
| t33 | control | 0.259 | 0.259 | 0.249 | '+' at clipped bottom-left corner (corner-kick setup) → box defender; real rebind but baseline at radar edge, after1 n=2 sparse | medium — corner-delivery auto-switch pattern |
| t38 | press 300 | 0.268 | 0.268 | 0.212 | same corner-setup baseline → box defender; **only early-window press response** | medium-high — most causal-looking of the 4 presses |
| t40 | press 500 | 0.294 | 0.140 | 0.294 | box scramble, '+' moves across defenders; real rebind, **late-window** | medium |
| t41 | press 200 | 0.309 | 0.030 | 0.309 | scramble; before-marker n=3 (flickery), jump entirely in +2s window | medium-low — weakest causal candidate |

All 6 are **genuine cursor rebinds** (the '+' lands on a different own dot — no
metric false-positives). The discriminator is *who caused* them: a causal LB
rebind lands in the early window (+0.7-1.3 s already covers rebind time);
**3/4 press responses and 1/2 control responses are late-window dominated** —
the same signature the controls show. Read: all 6 are consistent with the
game's own auto-switch during set-piece/scramble transitions; t38 is the only
early-window press response.

## 2. Radar context at t_cmd (all 45 trials, before-PNG ≈ t_cmd−1 s)

- own_goal_side = **left in all 45** (keeper pinned — stable).
- Ball-heuristic phase: **DEFENSE 43/45, UNKNOWN 2/45 (i12, i31), ATTACK 0/45**
  (formal only — artifact caveat §0).
- Ball-independent check: centroid of own+opp dots — **x ≤ 0.52 in all 45
  trials, mean ≈ 0.33**; fraction of dots in own third (x<0.33) 0.4-0.8.
  The whole run was one sustained defensive/set-piece sequence; play never
  reached the attacking half.
- Frozen radar: marker coords **identical to 4 decimals across consecutive
  before-PNGs** at trials 2-4 and 22-28 (≈30 s) — ~10/45 trials (7 presses)
  ran against a static scene = dead-ball/pause/replay-adjacent, not live play.
- dist(marker, action-centroid) split: responded presses 0.19-0.47,
  non-responded 0.05-0.49 — far-marker presses still did not respond
  (e.g. i32 d=0.46, i37 d=0.49, jump≈0.00).

## 3. Hypothesis (a) verdict — REFUTED, with numbers

(a) claims presses fell into ATTACK/menu where LB≠switch.

- Menu/cutscene branch: **refuted** — 43/45 crops are well-formed live radars
  (ok=True, ~15-25 dots); only i12/i31 degraded (partial radar), 0 menus.
- ATTACK branch: **refuted by absence** — 0/45 trials in attack context by
  either ball-half (caveated) or centroid proxy (robust). Presses were already
  defense-conditioned; they still returned 4/29 evaluable (13.8%) vs control
  2/14 (14.3%) — statistically identical to background auto-switch.
- Residual context problem (smaller than (a) claims): ~10 trials in frozen
  dead-ball scenes where no button produces a visible switch.

So phase-blindness does **not** explain FAIL_L3: the presses were in the right
context and still matched the control rate. What the numbers *do* support:

- All observed "responses" (press AND control) are consistent with **game
  auto-switch** at set-piece/scramble transitions — late-window dominated, both
  controls land exactly there. In sustained defense the game's auto-switch
  already owns the ball-nearest defender, so even a working LB yields no
  *visible* cursor delta → press ≈ control is expected even if LB is wired.
  **This is precisely what the T1-r2 `dist(marker,ball)>0.15` gate targets**:
  only press when the cursor is visibly off the ball so a switch must teleport.
- (b) keyboard contamination: user was present, unmeasured in this run —
  T1-r2 adds the kb monitor; cannot be excluded retroactively.
- (d) LB+stick: plausible, unresolved — T1-r2 defense gate is the prerequisite
  to see any LB effect at all; stick variant is a later test.
- (e) shoulder-specific device issue: unlikely (L2 clean 30/30, ViGEm accepted)
  but directly testable via `--alt-button RB` in the same run.

Recommendation for Hermes live run: `--condition defense --alt-button RB`
+ kb monitor ON, user hands off keyboard for the whole run.
