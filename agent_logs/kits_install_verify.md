# T-KITS-INSTALL — kits install & verify report

- **Machine:** Windows (MSYS/git-bash), user `atton`
- **Date:** 2026-11-01 (~08:28–08:33 local)
- **Scope:** run-and-verify only — no repo source changes, no git mutations, no installs outside `%LOCALAPPDATA%\hermes\lib\bhkit`.
- **Repos:** `E:/hermes-orchestrator` (installation.md §7 checks 1–9), `E:/hermes-browser-kit` (checks 10–11)
- **Note:** pre-existing report files (written 08:18 today by an earlier run of this task) were overwritten with this run's fresh evidence.

## Summary

| # | Check | Command | Verdict |
|---|---|---|---|
| 1 | Devin CLI present | `devin --version` | PASS |
| 2 | Devin health | `devin doctor` | PASS |
| 3 | Hook registered | `hermes hooks doctor` | PASS |
| 4 | Hook behavior | `bash E:/hermes-orchestrator/scripts/agent-hooks/test-guard.sh` | PASS |
| 5 | Kit scripts | `bash E:/hermes-orchestrator/scripts/smoke-test.sh` | PASS |
| 6 | Launch dry-run (devin) | `bash E:/hermes-orchestrator/scripts/launch-agent.sh devin <work> <prompt> --dry-run` | PASS |
| 7 | Launch rejects cline | `bash E:/hermes-orchestrator/scripts/launch-agent.sh cline <work> <prompt> --dry-run` | PASS |
| 8 | Launch rejects opencode | `bash E:/hermes-orchestrator/scripts/launch-agent.sh opencode <work> <prompt> --dry-run` | PASS |
| 9 | One-command re-check | `bash E:/hermes-orchestrator/scripts/preflight.sh` | PASS |
| 10 | bhkit install + hash compare | `powershell ... install-bhkit.ps1` + `sha256sum` diff | PASS |
| 11 | bhkit hello vs Chrome 127.0.0.1:9222 | `bash E:/hermes-browser-kit/scripts/bhkit-run.sh <hello.py> bhkit` | PASS |

**Result: 11 passed / 0 failed / 0 skipped.**

---

## Check 1 — Devin CLI present

**Command:** `devin --version`
**Expected:** `devin 3000.11.x`
**Exit code:** 0
**Output:**

```
devin 3000.11.3 (9c803229faa4)
```

**Verdict: PASS** — version matches 3000.11.x and the §9 inventory entry (3000.11.3 `9c803229faa4`).

## Check 2 — Devin health

**Command:** `devin doctor`
**Expected:** `2 check(s): 2 passed, 0 warning(s), 0 failure(s)`
**Exit code:** 0
**Output:**

```
pass  custom subagent profiles   none configured
pass  otel exporter environment  no unsupported OTEL_EXPORTER_OTLP_* variables set

2 check(s): 2 passed, 0 warning(s), 0 failure(s)
```

**Verdict: PASS**

## Check 3 — Hook registered

**Command:** `hermes hooks doctor`
**Expected:** all checks green
**Exit code:** 0
**Output:**

```
Checking 1 configured shell hook(s)...

  [pre_tool_call] C:/Users/atton/AppData/Local/hermes/agent-hooks/block-dangerous.sh
      ✓ script exists and is executable
      ✓ allowlisted (approved 2026-10-07T10:01:10.311090Z)
      ✓ script unchanged since approval
      ✓ ran clean with empty stdout (exit=0, 0.329s) — hook is observer-only

All shell hooks look healthy.
```

**Verdict: PASS** — `hermes` is on PATH (`/c/Users/atton/AppData/Local/hermes/hermes-agent/.hermes/bin/hermes`); hook exists, is allowlisted, unchanged since approval, and runs clean.

## Check 4 — Hook behavior

**Command:** `bash E:/hermes-orchestrator/scripts/agent-hooks/test-guard.sh`
**Expected:** `19 pass / 0 fail`
**Exit code:** 0
**Output:**

```
PASS [block] force-push --force
PASS [block] force-push -f
PASS [allow] normal push
PASS [allow] force-with-lease
PASS [allow] push && rm -f unrelated
PASS [block] rm -rf main repo root
PASS [block] rm -rf hermes home root
PASS [allow] rm -rf worktrees subpath
PASS [allow] rm -rf scratch subpath
PASS [allow] rm -f single file
PASS [block] Stop-Process -Name Devin
PASS [block] taskkill cline-app
PASS [allow] Stop-Process by PID
PASS [allow] kill by exact path
PASS [allow] Get-Process Devin read-only
PASS [block] Get-Process Devin piped kill
PASS [block] Get-Process -Name Devin piped
PASS [allow] benign echo
PASS [allow] git status
== 19 pass, 0 fail ==
```

**Verdict: PASS**

## Check 5 — Kit scripts

**Command:** `bash E:/hermes-orchestrator/scripts/smoke-test.sh`
**Expected:** `SMOKE: ALL GREEN — 84 passed, 0 failed`
**Exit code:** 0
**Output:**

```
== 1. bash -n (syntax) ==
  PASS  syntax OK: bootstrap-project.sh
  PASS  syntax OK: launch-agent.sh
  PASS  syntax OK: new-task-worktree.sh
  PASS  syntax OK: preflight.sh
  PASS  syntax OK: smoke-test.sh
  PASS  syntax OK: test-doc-stats.sh
  PASS  syntax OK: test-guard.sh
== 2. bootstrap-project.sh in a throwaway dir ==
  PASS  bootstrap exits 0
  PASS  control plane: PROJECT_STATE.md
  PASS  control plane: TASKS.json
  PASS  control plane: AGENT_RULES.md
  PASS  control plane: VERIFICATION.md
  PASS  control plane: DECISIONS.md
  PASS  control plane: INTERFACES.md
  PASS  placeholders rendered (no {{ left)
  PASS  worktrees _prompts dir
  PASS  worktrees _logs dir
  PASS  agent_logs dir
  PASS  .gitignore has agent_logs/
  PASS  git repo initialized
  PASS  rendered name in PROJECT_STATE
  PASS  TASKS.json is valid JSON
== 3. new-task-worktree.sh ==
  PASS  seed commit for worktree test
  PASS  worktree creation exits 0
  PASS  worktree dir exists
  PASS  worktree has seed file
  PASS  branch task/T-101-smoke-task exists
== 4. launch-agent.sh dry-run (devin only, D-015) ==
  PASS  dry-run devin exits 0
  PASS  dry-run devin shows canonical form
  PASS  dry-run created no log
  PASS  cline rejected (exit 2)
  PASS  cline rejection mentions D-015
  PASS  opencode rejected (exit 2)
  PASS  opencode rejection mentions D-015
== 5. doc-stats.py self-test ==
  PASS  doc-stats self-test (10 checks)
== 6. bootstrap idempotent (RUNS.jsonl) ==
  PASS  bootstrap #1 exits 0
  PASS  RUNS has 1 line before 2nd bootstrap
  PASS  bootstrap #2 exits 0
  PASS  RUNS still 1 line after 2nd bootstrap
  PASS  RUNS fake line retained
  PASS  .gitignore has RUNS entry
  PASS  RUNS ignored by git
== 7. record-run.py ==
  PASS  record-run valid exits 0
  PASS  valid record parseable + schema
  PASS  record-run missing field exits non-zero
  PASS  missing field leaves file unchanged
  PASS  record-run duplicate exits non-zero
  PASS  duplicate leaves line count unchanged
  PASS  record-run retry exits 0
  PASS  retry yields 2 lines
  PASS  retry yields 2 distinct run_ids
  PASS  record-run failed run exits 0
  PASS  failed run record keeps exit_code
  PASS  record-run bad agent exits non-zero
  PASS  bad agent leaves line count unchanged
  PASS  negative duration rejected
  PASS  negative retry_index rejected
  PASS  negative values leave file unchanged
  PASS  corrupt JSONL line blocks append
  PASS  corrupt file left untouched
== 8. log retention ==
  PASS  dry-run log path in _logs
  PASS  dry-run log not in worktree
  PASS  two dry-runs produce distinct output
== 9. verify-doc-refs correctness ==
  PASS  verify-doc-refs: (a) fake flag only in doc -> FAIL
  PASS  verify-doc-refs: (a) reports MISSING --fake-flag-987
  PASS  verify-doc-refs: (g) source contains flag -> PASS
  PASS  verify-doc-refs: (d) existing path -> PASS
  PASS  verify-doc-refs: (e) missing path -> FAIL
  PASS  verify-doc-refs: (e) reports MISSING
  PASS  verify-doc-refs: URL doc -> exit 0
  PASS  verify-doc-refs: URL not reported MISSING
  PASS  verify-doc-refs: env-existing doc -> exit 0
  PASS  verify-doc-refs: env path not MISSING
  PASS  verify-doc-refs: unresolved env -> ENV_UNRESOLVED
  PASS  verify-doc-refs: unresolved env not MISSING

SMOKE: ALL GREEN — 84 passed, 0 failed
```

**Verdict: PASS** — the throwaway project lived in a `mktemp -d` dir and was self-cleaned on the all-green path (script removes `$SMOKE` only when FAIL=0).

## Check 6 — Launch dry-run (devin)

**Command:** `bash E:/hermes-orchestrator/scripts/launch-agent.sh devin /tmp/kits-verify-tk/la/T-101 /tmp/kits-verify-tk/la/_prompts/T-101.md --dry-run`
**Expected:** prints canonical devin command, no side effects
**Exit code:** 0
**Output:**

```
DRY-RUN (devin)
  cd /tmp/kits-verify-tk/la/T-101
  timeout 2400 devin --respect-workspace-trust=false --permission-mode dangerous --model swe-2-max -p --prompt-file C:/Users/atton/AppData/Local/Temp/kits-verify-tk/la/_prompts/T-101.md > /tmp/kits-verify-tk/la/_logs/T-101-20261101-082855-771056100.log 2>&1
  # then: echo "EXIT=$?" >> /tmp/kits-verify-tk/la/_logs/T-101-20261101-082855-771056100.log
```

**Verdict: PASS** — canonical form printed (`timeout 2400 devin --respect-workspace-trust=false --permission-mode dangerous --model swe-2-max -p --prompt-file <windows-path>`); `--prompt-file` path correctly converted via `cygpath -m`. Side-effect check: the workdir and `_logs/` were both empty afterward (dry-run writes nothing).

## Check 7 — Launch rejects cline

**Command:** `bash E:/hermes-orchestrator/scripts/launch-agent.sh cline /tmp/kits-verify-tk/la/T-101 /tmp/kits-verify-tk/la/_prompts/T-101.md --dry-run`
**Expected:** exit 2, mentions D-015
**Exit code:** 2
**Output:**

```
ERROR: 'cline' is no longer a coding lane (D-015 Devin-only).
       Devin CLI is the sole coding agent.  Cline/OpenCode remain
       installed on disk for non-coding CLI tasks but are removed
       from the coding roster, routing, retry, and fallback.
```

**Verdict: PASS**

## Check 8 — Launch rejects opencode

**Command:** `bash E:/hermes-orchestrator/scripts/launch-agent.sh opencode /tmp/kits-verify-tk/la/T-101 /tmp/kits-verify-tk/la/_prompts/T-101.md --dry-run`
**Expected:** exit 2, mentions D-015
**Exit code:** 2
**Output:**

```
ERROR: 'opencode' is no longer a coding lane (D-015 Devin-only).
       Devin CLI is the sole coding agent.  Cline/OpenCode remain
       installed on disk for non-coding CLI tasks but are removed
       from the coding roster, routing, retry, and fallback.
```

**Verdict: PASS**

## Check 9 — One-command re-check

**Command:** `bash E:/hermes-orchestrator/scripts/preflight.sh`
**Expected:** `PREFLIGHT: NN passed, 0 failed`
**Exit code:** 0
**Output:**

```
== 1. agent CLIs on PATH (informational — Devin required) ==
  cline: 3.0.73
  opencode: 1.18.35
  devin: devin 3000.11.3 (9c803229faa4)
== 2. launch-agent.sh dry-runs match §9 ==
  PASS  devin dry-run matches §9
== 3. key flags still exist in live CLIs ==
  PASS  devin help: --permission-mode
  PASS  devin help: --respect-workspace-trust
  PASS  devin help: --prompt-file
  PASS  devin help: --model
== 3b. Devin CLI health ==
  PASS  devin doctor clean — 2 check(s): 2 passed, 0 warning(s), 0 failure(s)
== 3c. banned-token drift scan (retired Devin lanes must stay gone) ==
  PASS  no banned tokens in kit + agent skills
== 4. reminders ==
  - after any CLI upgrade: sync version rows in docs/installation.md (§2 · §7 · §9)
  - live smoke: devin is quota-billed -> devin doctor + dry-run instead of SMOKE_OK
  - Cline/OpenCode retained on disk for non-coding CLI tasks; removed from coding roster (D-015)

PREFLIGHT: 7 passed, 0 failed
```

**Verdict: PASS** — NN=7. Preflight is read-only aside from its `mktemp -d` trap dir (auto-removed on exit).

## Check 10 — bhkit install + hash compare

**Command:** `powershell -NoProfile -ExecutionPolicy Bypass -File E:/hermes-browser-kit/scripts/install-bhkit.ps1 -WorkDir "C:/Users/atton/AppData/Local/Temp/bhkit-verify"`
(`"$TMPDIR/bhkit-verify"` converted to a Windows path via `cygpath -m` — MSYS `TMPDIR=/tmp`; `-GlobalHelpers` deliberately not passed since it writes outside the whitelist.)
**Expected:** `bhkit` installed at `%LOCALAPPDATA%\hermes\lib\bhkit` (`copied <file>` per file); then file-by-file hash compare vs `E:/hermes-browser-kit/kit/bhkit/` → all identical (ignore `__pycache__`)
**Exit code:** 0
**Output:**

```
copied core.py
copied intercept.py
copied observe.py
copied ops.py
copied runtime.py
copied selftest.py
copied session.py
copied __init__.py
installed 8 file(s) to C:\Users\atton\AppData\Local\hermes\lib\bhkit
wrote C:\Users\atton\AppData\Local\Temp\bhkit-verify\agent_helpers.py
```

**Hash compare** — `( cd <dir> && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum )`, then `diff`:

```
# E:/hermes-browser-kit/kit/bhkit
d74b99a9b081bcb37b31e7ba5294623cee54943332e55cc003bb08c9ca0348b8 *./__init__.py
ae73a4f3bd422ed4387487db2eea6668bda5bc303bd308680ca6ce26c3ffa720 *./core.py
53521b6ec17d9b74f19ac8d25cd84e86c873f30d23d526119fb0b42933fff3b6 *./intercept.py
ec1ec6284711e056dce1d3cddc9d672e9eba565c78f9153c6c0828cdf9b8619d *./observe.py
db4f3860090297fb67f2d398d818afffed3c08bf59edf385a2a5aa075f698a24 *./ops.py
dd69dec033045c0a9ecde855e2e76a9b901daa2d66ccbdc40a90414abdd6e90c *./runtime.py
69cd1f95be3082c090680177b56a7376a322b0302d4234594bf9e216d02fafa7 *./selftest.py
602d0c5a78daa613d690d5a8a536065c9c56cf6479c1336b002df0131c596fd2 *./session.py

# C:/Users/atton/AppData/Local/hermes/lib/bhkit
d74b99a9b081bcb37b31e7ba5294623cee54943332e55cc003bb08c9ca0348b8 *./__init__.py
ae73a4f3bd422ed4387487db2eea6668bda5bc303bd308680ca6ce26c3ffa720 *./core.py
53521b6ec17d9b74f19ac8d25cd84e86c873f30d23d526119fb0b42933fff3b6 *./intercept.py
ec1ec6284711e056dce1d3cddc9d672e9eba565c78f9153c6c0828cdf9b8619d *./observe.py
db4f3860090297fb67f2d398d818afffed3c08bf59edf385a2a5aa075f698a24 *./ops.py
dd69dec033045c0a9ecde855e2e76a9b901daa2d66ccbdc40a90414abdd6e90c *./runtime.py
69cd1f95be3082c090680177b56a7376a322b0302d4234594bf9e216d02fafa7 *./selftest.py
602d0c5a78daa613d690d5a8a536065c9c56cf6479c1336b002df0131c596fd2 *./session.py
```

`diff` exit 0 — **all 8 files identical, no extra non-`__pycache__` files in the installed lib.**

**Verdict: PASS** — the previously installed lib (dated 2026-10-12/13) was refreshed to repo HEAD (2026-10-30); hashes confirm the update landed.

## Check 11 — bhkit hello vs Chrome debug 127.0.0.1:9222

`snippets/` does not exist in the repo (confirmed: `ls: cannot access 'E:/hermes-browser-kit/snippets'`), so a minimal hello snippet was authored to the temp workdir. It is the installer-generated bootstrap (`agent_helpers.py`, written by check 10's `-WorkDir`) plus the hello/import lines:

```
"""bhkit bootstrap — generated by hermes-browser-kit. Regenerate via scripts/install-bhkit.ps1."""
import os, sys
try:
    _lib = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "hermes", "lib")
    if _lib not in sys.path:
        sys.path.insert(0, _lib)
    import bhkit  # noqa: F401  (bind module name so `bhkit.<fn>` works too)
    from bhkit import *  # noqa: F401,F403
    print("bhkit ready", getattr(__import__("bhkit"), "__version__", "?"))
except Exception as _e:  # never break a browser_exec call
    print("bhkit bootstrap skipped:", _e)
print("bhkit hello")
import bhkit
print("bhkit imported:", bhkit.__file__)
```

**Command:** `bash E:/hermes-browser-kit/scripts/bhkit-run.sh /tmp/bhkit-verify/hello.py bhkit` (workdir `E:/hermes-browser-kit`)
**Expected:** snippet completes with no traceback against Chrome debug `127.0.0.1:9222`
**Exit code:** 0
**Output:**

```
bhkit ready 0.5.0
bhkit ready 0.5.0
bhkit hello
bhkit imported: C:\Users\atton\AppData\Local\hermes\lib\bhkit\__init__.py
```

**Verdict: PASS** — no traceback, `bhkit` 0.5.0 imported from the freshly installed lib. First `bhkit ready` line is the harness auto-exec'ing the pre-seeded `E:/hermes-browser-kit/.bh-workspace/agent_helpers.py` (byte-identical to the repo template); the second is the bootstrap embedded in `hello.py`. The run genuinely attached to the debug Chrome: `browser_harness.run` calls `ensure_daemon()` for snippets (run.py:399-400) with `BU_CDP_URL=http://127.0.0.1:9222` — a RuntimeError there exits 1 before `exec`, so exit 0 means the daemon came up against Chrome. `bhkit-actions.jsonl` was not appended (no bhkit actions invoked).

---

## Deviations / notes

1. **Pinned venv gone, fallback used (check 11).** `bhkit-run.sh` pins `.../environments/c8665f59091846f3a5576e2fe8255c49/venv`, which no longer exists. The script's built-in fallback selected `.../installs/6e6d900815cdde0a/environments/6ee54b03076449f79bdbe13872f7f058/venv/Scripts/python.exe` (verified: `browser_harness 0.1.13` installed — the pinned version). Ran clean; no repo change needed.
2. **`snippets/` absent (check 11).** README references `snippets/hello.py`; the repo ships no `snippets/` dir. Per the task card a hello snippet was authored into the temp workdir.
3. **Pre-existing deliverables overwritten.** `kits_install_verify.md` / `kits_install_result.json` already existed (08:18 today, an earlier run of this same task — also 11/11 PASS). They were replaced with this run's fresh evidence per the pinned deliverable paths.
4. **Native-path handling (check 10).** MSYS `TMPDIR=/tmp` was converted via `cygpath -m` before being passed to PowerShell (documented §8 pitfall).
5. **Untracked entries in hermes-orchestrator are pre-existing.** `git status --porcelain` before and after the run shows identical `??` lines only (`.orchestrator/autonomous/`, `.orchestrator/discussions/`, `autonomous-pilot-001/`, `business/`, `cards/`, `scripts/autonomous_*.py`, `scripts/test_p0*.py`). Zero tracked-file changes. `E:/hermes-browser-kit` is clean both before and after (`.bh-workspace/` is gitignored).
6. **Known evidence not re-derived.** Devin auth status and the live-vs-kit guard-hook md5 equality were pre-verified by Hermes (2026-11-01 08:00); check 3's live `hermes hooks doctor` independently re-confirmed registered + allowlisted + unchanged.
7. **Session toolchain-setup hook not actioned.** The task whitelist forbids writes to `E:/NitroGen-main` outside the two report files.
8. **Writes made (all whitelisted).** `%LOCALAPPDATA%\hermes\lib\bhkit\*` (installer, 8 files); `C:\Users\atton\AppData\Local\Temp\bhkit-verify\` (bootstrap + hello snippet); `/tmp/kits-verify-tk/` (captured outputs + dry-run workdir); smoke/preflight `mktemp` dirs self-cleaned. The two temp dirs were deleted after this report was written. `E:/hermes-browser-kit/.bh-workspace/` was NOT written by this run (pre-seeded earlier; harness only read it — `mkdir -p` was a no-op).
9. **No git operations, no kills, no credential steps, no package installs.** No check required login.

## Repo cleanliness (post-run)

```
$ git -C E:/hermes-browser-kit status --porcelain
(empty — clean)

$ git -C E:/hermes-orchestrator status --porcelain
?? .orchestrator/autonomous/
?? .orchestrator/discussions/
?? autonomous-pilot-001/
?? business/
?? cards/
?? scripts/autonomous-verifier.py
?? scripts/autonomous_negative_regression.py
?? scripts/autonomous_supervisor.py
?? scripts/autonomous_watchdog.py
?? scripts/autonomous_worker_loop.py
?? scripts/test_p03_adapter.py
?? scripts/test_p04_panel.py
(untracked ?? only — identical to the pre-run baseline; no tracked-file changes)
```

## Fixes needed

None — all checks passed. Optional repo hygiene (NOT done, outside read-only scope): repoint `bhkit-run.sh`'s pinned `VP` at an existing venv, and add `snippets/hello.py` so the README quickstart works verbatim.
