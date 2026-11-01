# Agent Report — T-108: No-Match Auto-Park (GPT GO verdict)

## Status: DONE — implemented + unit-verified (281 tests run: 266 baseline + 15 new, all green; 1 pre-existing env error `radar_test` needs cv2, 7 pre-existing skips)

Authority: `docs/gpt_consult_upgrade_loop_20261101.md` §4 — *"No-Match Auto-Park
GO: n rounds không match → PARKED_NO_MATCH, notify 1 lần"*. PARKED semantics are
**reused, not duplicated**: the `PARKED` state constant is imported from
`agent/matchmaker_fsm.py` (T-105), and in-match evidence is computed by
`agent/round_evaluator.py` (T-107, read-only import — the same FSM-parity
radar-marker segmentation). `n = MAX_NO_MATCH_ROUNDS = 2`, a module constant,
overridable per call / via `--max-no-match`.

Scope honoured strictly: **one new module + one new test file + a minimal
launcher-loop patch + this report**. No edits to `play_bc_pad.py`,
`play_core.py`, `radar.py`, pattern/jump thresholds, champion,
`matchmaker_fsm.py` (import only), `round_evaluator.py` (import only). No
commits, no installs. The launcher script outside the repo
(`E:/hermes-orchestrator/scripts/...`) was NOT touched — see §5 for the
adoption snippet.

## Files

- `agent/auto_park.py` (new) — the watcher: `check_round()`, `is_parked()`,
  `reset()`, `status()`, CLI `python -m agent.auto_park`. Pure stdlib.
- `agent/auto_park_test.py` (new, 15 tests, all synthetic).
- `agent/overnight_fc.py` (patched, minimal) — `--no-match-auto-park` flag,
  default OFF.
- `agent_report.md` (this file).

`git status`: ` M agent/overnight_fc.py`, ` M agent_report.md`,
`?? agent/auto_park.py`, `?? agent/auto_park_test.py` — nothing else.

## 1. Parked semantics

| Disposition | Meaning | Exit code | Marker `state` | Notify |
|---|---|---|---|---|
| `WATCHING` | streak below threshold | 0 | file not created (or stays `CLEARED`) | none |
| `PARKED` | `>= MAX_NO_MATCH_ROUNDS` **consecutive** no-match rounds | **3** (`auto_park.EXIT_PARKED`) | `PARKED` + `reason=PARKED_NO_MATCH` | exactly **one** `PARKED_NO_MATCH reason=...` per park episode |
| `CLEARED` | parked, then a finished round with `in_match_seconds >= MIN_IN_MATCH_S` (10.0 s, evaluator's own bar) **or** owner `--reset` | 0 | `CLEARED` + `reason=match_resumed`/`owner_reset` | exactly one `PARK_CLEARED reason=...` |
| `IN_PROGRESS` | round dir has no `summary.json` AND an artefact mtime fresher than `IN_PROGRESS_GRACE_S` (30 s) | 0 | untouched | none — never counted |

Rules that hold across the table:

- **No-match evidence** (fail-closed): `in_match_seconds < MIN_IN_MATCH_S`,
  evaluated from `radar.jsonl` marker rows via `round_evaluator.evaluate_round`
  — the pitch gate alone cannot prove IN_MATCH (menu greens leak,
  `play_bc_pad.py:362`). Missing `radar.jsonl` → `0.0 s` → no-match; missing
  `episode.jsonl`/round dir → no-match (`evidence` field says which).
- **Crashed round counts**: no `summary.json` + cold artefacts = finished, and
  it produced no match → counted. Only a *live* writer is skipped.
- **Marker is a phoenix file**: `out/fc/autonomous_park_ready.json` is written
  `tmp + os.replace` (same-dir atomic) and is *rewritten* on every disposition
  change — never hard-deleted. Consumers must read `state`, not just existence.
- **Counters** live in `out/fc/autonomous_park_state.json` (also atomic):
  `consecutive_no_match_rounds`, `notified` (per-episode dedup),
  `recovery_attempts`, `last_in_match_at`, `last_valid_radar_at`, `history`
  (last 20 round verdicts).
- **Streak resets on any real match**; a re-park after a clear notifies again
  (notify is per park *episode*, not per process lifetime).
- GPT §4 park-record fields at round level: `reason`, `last_in_match_at`,
  `last_valid_radar_at`, `consecutive_no_match_rounds`, `pad_owner_count`,
  `recovery_attempts`, `episode_paths`, `history`. Frame-level fields
  (`phase_history`, `phase_confidence`, `last_ui_cues`, `focus_status`,
  `last_action`) belong to the in-round FSM park in `matchmaker_fsm.py` and are
  deliberately not duplicated.

## 2. Notify path

1. stdout line: `PARKED_NO_MATCH reason=no_match_rounds>=2 consecutive=N round=<name> in_match_seconds=<s> evidence=<src>`
   (or `PARK_CLEARED reason=match_resumed|owner_reset ...`).
2. One appended line to `out/fc/notify.log` when a notify path is supplied
   (CLI default `<state-dir>/notify.log`, `'none'` disables; library default:
   no file). No UI popups — tail the file or pipe stdout.
3. Process exit code **3** whenever the resulting disposition is PARKED —
   including `--status` while parked, so scripts can branch on `$?`.

## 3. Supervisor integration — exact diff (`agent/overnight_fc.py`)

```diff
 try:
     from phase_skip import (ADVANCE_PROMPTS, FUSED_PROMPTS, _CLOCK_RE,
                             _looks_live, _norm, _phrase_hit, _tok_eq)
+
+try:  # T-108 no-match auto-park watcher (pure stdlib — safe next to cv2 imports)
+    from agent import auto_park  # noqa: E402
+except ImportError:  # pragma: no cover
+    import auto_park  # noqa: E402
```

```diff
-def run_segment(policy: str, seconds: float, record_dir: Path) -> int:
-    """One segment = one play_bc_pad subprocess ..."""
+def run_segment(policy: str, seconds: float, record_dir: Path,
+                radar_log: bool = False) -> int:
+    """... radar_log=True adds --radar-log so the watcher gets radar.jsonl."""
     cmd = [str(PY), str(REPO / "agent" / "play_bc_pad.py"), "--policy", policy,
            "--seconds", str(seconds), "--record", str(record_dir),
            "--episode-type", "bot_eval", "--hud-every", "10", "--allow-non-pitch"]
+    if radar_log:
+        cmd.append("--radar-log")
```

```diff
+    ap.add_argument("--no-match-auto-park", dest="no_match_auto_park",
+                    action="store_true",
+                    help="T-108: after each segment evaluate in-match evidence; park the "
+                         "loop + exit 3 after auto_park.MAX_NO_MATCH_ROUNDS consecutive "
+                         "no-match rounds (adds --radar-log to segments so radar.jsonl exists)")
```

```diff
-                code = run_segment(args.policy, args.segment_seconds, seg)
+                code = run_segment(args.policy, args.segment_seconds, seg,
+                                   radar_log=args.no_match_auto_park)
                 log({"action": "segment_done", "exit": code, "dir": seg.name})
                 if code == 0 and (seg / "summary.json").exists():
                     matches_done += 1
+                if args.no_match_auto_park:
+                    verdict = auto_park.check_round(
+                        seg, state_dir=REPO / "out" / "fc",
+                        notify_log=REPO / "out" / "fc" / auto_park.NOTIFY_NAME)
+                    log({"event": "auto_park", "state": verdict["state"],
+                         "consecutive": verdict["consecutive_no_match_rounds"],
+                         "in_match_seconds": verdict.get("in_match_seconds"),
+                         "evidence": verdict.get("evidence")})
+                    if verdict["state"] == auto_park.PARKED:
+                        log({"event": "stop", "reason": auto_park.PARK_REASON,
+                             "marker": verdict.get("marker")})
+                        run_log.close()
+                        return auto_park.EXIT_PARKED
```

Notes on the patch:

- **Default OFF** — without the flag the supervisor behaves exactly as before
  (no check, no `--radar-log`, no early exit).
- The flag *implies* `--radar-log` on segments: without it the runner writes no
  `radar.jsonl` (and no `meta.json` — both are gated on `--radar-log` in
  `play_bc_pad.py:236-262`), which the watcher correctly reads as no-match.
- The supervisor **never exits silently**: an `auto_park` log row is written
  every segment, and a `stop` row with the marker path precedes `return 3`.

## 4. CLI contract (documented exit codes)

```
python -m agent.auto_park --round <dir> [--state-dir out/fc] [--notify-log p|'none']
                          [--max-no-match 2] [--min-in-match-s 10] [--json]
python -m agent.auto_park --status [--state-dir out/fc] [--json]
python -m agent.auto_park --reset  [--state-dir out/fc]
```

- `0` — keep going (`WATCHING` / `CLEARED` / `IN_PROGRESS` / not parked)
- `3` — parked (`check_round` result, or `--status` while parked)
- `2` — argparse usage error

`--status` prints `state=... consecutive_no_match_rounds=... last_in_match_at=...`;
`--reset` is the owner-resume lane (*"lệnh owner"*) — rewrites the marker to
`CLEARED`/`owner_reset` and zeroes the streak.

## 5. Recommendation — supervisor v6 programmatic usage (external launcher)

The real launcher (`E:/hermes-orchestrator/scripts/...`) wraps this repo's
runner. Two adoption paths:

**A. Preferred — in-loop** (next relaunch): add the flag to the overnight
supervisor invocation; it owns park/exit-3 itself:

```
python agent/overnight_fc.py --matches 30 --no-match-auto-park
# exit 3 -> park hit; marker at out/fc/autonomous_park_ready.json
```

**B. External watcher** (no relaunch needed — works around the existing
loop): after each finished round dir, call the module and branch on exit code:

```python
import subprocess, sys
from agent import auto_park                       # repo on sys.path

def after_round(round_dir) -> bool:
    """True = keep looping; False = parked, stop launching."""
    code = subprocess.call([sys.executable, "-m", "agent.auto_park",
                            "--round", str(round_dir)], cwd=REPO)
    return code != auto_park.EXIT_PARKED          # 3 -> park

# pre-launch guard (optional): skip new rounds while parked
if auto_park.is_parked("out/fc"):                  # reads the marker
    ...                                            # wait for owner / a match

# owner resume from an admin console:
subprocess.call([sys.executable, "-m", "agent.auto_park", "--reset"], cwd=REPO)
```

Both paths share the same state dir (`out/fc`), notify log
(`out/fc/notify.log`), and marker — they compose safely; notify dedup is
enforced by the state file, not the caller.

## 6. Verification

| Check | Result |
|---|---|
| `python -m unittest agent.auto_park_test -v` | 15/15 OK |
| `python -m unittest discover -s agent -p "*_test.py"` | 281 run; 1 pre-existing error (`radar_test`: `cv2` absent in this venv — baseline-inherited, not a regression), 7 pre-existing skips |
| `py_compile agent/auto_park.py agent/overnight_fc.py` | clean |
| CLI end-to-end (synthetic rounds, real `python -m agent.auto_park`) | round1 → `WATCHING` rc 0; round2 → `PARKED_NO_MATCH` + rc 3; `--status` → rc 3; `notify.log` exactly 1 park line; `--reset` → marker `CLEARED`/`owner_reset` rc 0 |

Required-test coverage map: happy park (`test_two_consecutive_no_match_rounds_park`),
boundary (`test_one_no_match_round_does_not_park`), recovery
(`test_parked_then_match_clears`, `test_match_resets_streak`,
`test_owner_reset_clears_park`), notify-once (`test_notify_exactly_once_while_parked`),
atomic marker (`test_marker_write_is_atomic` + phoenix check inside
`test_parked_then_match_clears`), supervisor flag (`test_supervisor_flag_wired`),
exit code (`test_cli_exit_code_3_when_parked`), missing radar
(`test_missing_radar_jsonl_is_no_match`), in-progress guard
(`test_round_in_progress_is_skipped`, `test_stale_unfinished_round_counts`),
plus `test_match_round_does_not_count`, `test_missing_round_dir_is_no_match`,
`test_min_in_match_boundary`.

## 7. Caveats

- **Threshold semantics**: a "match" means `in_match_seconds >= 10 s` of
  radar-marker-verified IN_MATCH across the *whole* segment — a round that
  reached matchmaking but never got in still counts as no-match (the intent).
- **Without `--radar-log`** the runner records no marker evidence, so flag-on
  segments must carry it — wired automatically; if `agent/radar.py` fails to
  import inside the runner, rounds degrade to no-match (fail-closed by spec).
- **`--status` exits 3 while parked** — deliberate (scriptable); parse `--json`
  if a probe is needed without the exit semantics.
- cv2-less environments cannot import `overnight_fc` at all; the wiring test
  is therefore a source-level check, which is all that can run in this venv.
