# T-122 — Rule-overlay arbiter: DefenseController + SetPieceController → live play path

Base: main `17a5485`, worktree `T-122`, branch `task/T-122`. One cohesive change:
a per-tick, fail-closed arbiter between three command sources, wired into
`PlayCore.step()` and exposed as `--rule-overlay {off,shadow,active}`.

## 1. Arbiter rules actually implemented (`agent/rule_overlay.py`)

| Rule | Implementation | Constant |
|---|---|---|
| Source priority | `SetPieceController` > `DefenseController` > BC policy | `ENGAGED_STATES = ("DETECT","PLAN","EXECUTE")` — setpiece owns a tick only in these FSM states (VERIFY/COOLDOWN/IN_MATCH fall through); engaged with empty `buttons` still owns the tick (pad neutral) |
| One source per tick | When overlay wins, `PlayCore` REPLACES the whole command (buttons+triggers+stick); no merge with BC | `odec["applied"]` → `pressed=list(buttons); held=[]; lt=rt=0; lx=ly=0.0` |
| Held-button guard | Defense LB suppressed when `LEFT_SHOULDER ∈ bc_buttons ∪ bc_held` → `reason="lb_held"`; set-piece EXECUTE buttons are FSM-required and always allowed | — |
| Staleness fail-closed | `radar_state` None or `ok=False` → `radar_missing`; `age_ms` None/<0/>max → `radar_stale`; controllers still observe the tick with sanitized input (ok=False / empty blobs) | `radar_max_age_ms = 250.0` |
| Global rate cap | ≤ `max_actions` overlay actuations inside sliding `action_window_s`; an action exactly `window_s` old still counts | `max_actions = 2`, `action_window_s = 1.0` |
| LB tap cap | ≥ `lb_min_gap_s` between two LB taps; an LB tap also consumes a global slot | `lb_min_gap_s = 0.6` |
| Shadow parity | `mode="shadow"` computes identical decisions and consumes rate budget identically; `applied` is always `False` → BC pad output passes through untouched | `OverlayConfig.mode` |
| Observability | One row per gated tick appended to `radar.jsonl` | `{"type":"overlay","t_ms","mode","src","action","reason","buttons","hold_ms","applied","stale","age_ms","bc":{"buttons","held"},"suppressed","defense","setpiece"}`; `src ∈ {"bc","overlay:defense","overlay:setpiece"}` |

`--defense-controller` compat: `resolve_overlay_mode("off", True) → ("active", setpiece_disabled)`
— the flag keeps working, now routed through the arbiter (defense only).
Semantic delta vs the pre-T-122 merge path: an applied LB tick now yields a
single-source tick (LB only) instead of LB merged into the policy output —
that is the card's "no interleaving" rule, ~83 ms at 12 fps. `dc_log.jsonl`
is still written under `--defense-controller` from the embedded defense
decision. `PlayCore(dc=...)` itself is untouched and still used by
`golden_replay.py` for pre-T-122 records.

## 2. Tests

New file `agent/rule_overlay_test.py` — **35 tests, all green**:

- `TestPriorityMatrix` (5): setpiece EXECUTE beats defense+BC; engaged-empty-buttons
  still owns the tick; defense beats BC when setpiece idle; VERIFY falls through
  to defense; all-idle → BC.
- `TestStaleness` (7): missing/`ok=False` → `radar_missing`; age>250 → `radar_stale`;
  boundary 250 ms allowed; `age_ms=None` stale; setpiece sees sanitized `ok=False`;
  no overlay action on stale data.
- `TestRateCaps` (4): 600 ms LB gap; ≤2 actuations/1 s sliding window (strict
  boundary); suppressed intent recorded in `row["suppressed"]`; LB consumes a
  global slot.
- `TestSingleSource` (5): overlay tick replaces BC output (no merge, neutral
  stick/triggers); empty-button ownership neutralises the pad; BC tick untouched
  when idle; LB not re-issued while policy holds it (incl. min-hold).
- `TestShadowMode` (3): never actuates; pad output identical to BC; same cap
  accounting as active.
- `TestCompatMapping` (5): `--defense-controller` → active+defense-only; explicit
  flag wins; off stays off.
- `TestEventSchema` (1): full row keys + JSON-serialisable for radar.jsonl.
- `TestRealControllers` (6): real DefenseController far-ball LB tap; real
  SetPieceController driven IN_MATCH→EXECUTE fires `short_pass`; all-idle no-op;
  press-history sees current BC frame and is rewritten to the applied output;
  overlay button armed into next tick's min-hold (~166 ms ≥ tap 120 ms).

Full suite `python -m unittest discover -s agent -p "*test*.py"`:

| | baseline `17a5485` | this branch |
|---|---|---|
| tests | 417 | **452** |
| errors | 32 (all `ModuleNotFoundError`: torch×17, cv2×11, yaml×4, av×3, pyarrow×1 — missing deps in this env, unrelated) | 32 (identical set) |
| skipped | 7 | 7 |

Zero new failures; the 32 errors are pre-existing environment gaps (this env has
no torch/cv2/yaml/av/pyarrow). `play_core_test`, `defense_dc_test`,
`setpiece_controller_test`, `golden_replay_test` all still pass.

## 3. A/B harness — `scripts/ab_rule_overlay.py`

`python scripts/ab_rule_overlay.py --help`:

```
usage: ab_rule_overlay.py [-h] [--policy POLICY] [--seconds SECONDS]
                          [--record RECORD] [--title TITLE]
                          [--analyze RECORD_DIR] [--extra ...]
  --policy   policy checkpoint (default out/fc/bc/policy_s3.pt)
  --seconds  length of the shadow round to launch (default 60)
  --record   record dir for the launched run (default out/fc/ab_overlay_<ts>)
  --title    game window title (default "FC ONLINE")
  --analyze  skip the launch; analyse an existing record dir
  --extra    extra args passed through to play_bc_pad.py
```

Smoke run — 3 s synthetic feed (36 ticks @12 fps through the real
`PlayCore`+`RuleOverlay` in shadow mode → `out/fc/ab_smoke/radar.jsonl`):

```
decision_ticks: 36   src_counts: {bc:31, overlay:defense:1, overlay:setpiece:4}
overlay_would_own_ticks: 5        disagreement_rate: 0.1389
pad_change_ticks: 2               pad_change_rate: 0.0556
overlay_actions: {defense:switch:1, setpiece:none:3, setpiece:short_pass:1}
suppressed: {}  applied_ticks: 0  mode: "shadow"  age_ms_max: 1.0
```

The launch path needs the live FC ONLINE window (play_bc_pad aborts rc=2
without it) — `requires live match`. The `--analyze` path works offline on any
record dir, demonstrated above.

## 4. Exact commands for the two live A/B rounds (Hermes)

```bat
:: round 1 — SHADOW: identical pad behaviour to today, decisions logged
python agent\play_bc_pad.py --policy out\fc\bc\policy_s3.pt --seconds 90 ^
    --record out\fc\ab_t122_shadow --rule-overlay shadow --radar-log

python scripts\ab_rule_overlay.py --analyze out\fc\ab_t122_shadow
:: or one-shot: python scripts\ab_rule_overlay.py --policy out\fc\bc\policy_s3.pt --seconds 90

:: round 2 — ACTIVE: only if shadow disagreement/action mix looks sane
python agent\play_bc_pad.py --policy out\fc\bc\policy_s3.pt --seconds 90 ^
    --record out\fc\ab_t122_active --rule-overlay active --radar-log

:: legacy compat check (same arbiter, defense only):
python agent\play_bc_pad.py --policy out\fc\bc\policy_s3.pt --seconds 90 ^
    --record out\fc\ab_t122_dc --defense-controller --radar-log
```

What to look at: `radar.jsonl` `src_counts`/`disagreement_rate`,
`overlay_actions`, `suppressed` (caps firing), and `summary.json`
`overlay_applied_ticks` (must be 0 in shadow, >0 in active when the overlay
engages). `--no-phase-skip` untouched.

## 5. UNKNOWN / not verified

- **Live behaviour unverified** — no FC ONLINE window / no torch/cv2/vgamepad in
  this env: the wiring was verified by unit tests + a synthetic PlayCore feed,
  not a real match. The shadow round above is the required gate before active.
- **`attack_dir` is always 0 live** (no direction detector exists): the
  set-piece FSM then plans `short_pass` for every corner incl. defensive ones,
  and never takes a direct FK shot. Acceptable for v1; needs an attack-dir
  signal (or per-half flag) to unlock verified corners/FKs.
- **`ui` cues always `{}` live** — no UI detector wired; detection relies on
  radar signals alone (min_signals=2 → touchline+stationary etc.).
- **Other radar.jsonl consumers** (`round_evaluator`, `skill_tagger`,
  `score_events`, `phase_button_stats`, `defense_shadow`, `replay_pickball`)
  were NOT patched: arbitration rows (`"type":"overlay"`, no `"ok"` key) may
  need a `row.get("type") == "overlay"` filter when run on overlay-era records.
  `golden_replay.py` WAS patched (filters to `"ok" in r`).
- **`hold_ms` from set-piece plans is logged but not timed against the pad** —
  actuation uses the existing `btn_min_hold` mechanism (~166 ms @12 fps ≥ the
  120 ms tap); no per-plan hold duration mapping yet (EXECUTE holds >2 s are
  blocked upstream by the FSM's own `hold_approve_ms` gate anyway).
- **`--defense-controller` no longer runs the old merge path**: if
  `rule_overlay.py` cannot be imported the flag degrades to off (printed), not
  to the legacy merge. The legacy `PlayCore(dc=...)` path is still tested and
  used by `golden_replay.py`.
