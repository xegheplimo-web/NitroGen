"""Watch out/fc/ledger.jsonl and run the existing learning loop when a new VALID human
session appears and it is safe to train.

    python -m agent.auto_train --once            # one gate check (Scheduled Task tick)
    python -m agent.auto_train --poll 600        # resident watcher, check every N seconds
    python -m agent.auto_train --once --dry-run  # evaluate the gates, launch nothing

This only automates WHEN agent/learning_loop.py is invoked. The training semantics are
untouched: the call is exactly the verified command line and --promote is never passed,
so the champion pointer is never swapped by this watcher:

    python -m agent.learning_loop --session <dir> --tag <id> --epochs 3

Trigger gates (ALL must hold):
  1. >=2 VALID human sessions in the ledger — the D-018 holdout gate. bot_eval rows can
     never satisfy it (bot actions are not labels); human_correction counts only when it
     is VALID and usable_for contains "train" — its correction weighting stays inside
     replay_buffer.py, which already handles it.
  2. a VALID human session id not yet in the state file's `trained` list;
  3. that session has actions.frames >= --min-new-frames (don't burn a run on a fragment);
  4. no play_bc_pad process — detection is IMPORTED from agent.bot_ui._scan_external so
     the proven CIM query is not duplicated here (coupling: bot_ui must stay importable).
     --allow-bot-concurrent bypasses ONLY this gate and instead requires >=
     --min-vram-mib free GPU memory (nvidia-smi), so training can share the card with a
     playing bot without starving it;
  5. no recorder process (record_takeover | record_pad | record_fc);
  6. no train_bc / learning_loop process (no double-training; the learning_loop pattern
     also covers the finalize/replay window before train_bc spawns).

Spawned python children always run with PYTHONPATH/PYTHONHOME stripped (see _child_env):
an inherited kernel PYTHONPATH shadows the venv numpy with a broken pyd and kills every
watcher-fired train at `import numpy` (kb3 postmortem).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "out" / "fc"
LEDGER = OUT / "ledger.jsonl"
BC = OUT / "bc"
RUNS = OUT / "auto_train_runs.jsonl"
DEFAULT_STATE = OUT / "auto_train_state.json"
DEFAULT_LOG = OUT / "auto_train.log"

RECORDER_MATCH = r"record_takeover|record_pad|record_fc"
TRAIN_MATCH = r"train_bc|learning_loop"

# Same detection pattern as bot_ui, imported rather than copied so there is only one
# implementation of the "no wmic on this box" CIM+JSON scan. bot_ui is import-safe
# (work happens in main(), guarded), and _child stays None here so nothing is filtered.
try:
    from agent.bot_ui import _scan_external  # python -m agent.auto_train (cwd = repo root)
except ImportError:  # python agent/auto_train.py (script dir on sys.path instead)
    from bot_ui import _scan_external


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO / q


# ---------------------------------------------------------------- ledger / state

def read_ledger(path: Path = LEDGER) -> list[dict]:
    """Latest row per session id from the jsonl ledger (episode_finalize rewrites rows
    on re-finalize, so last occurrence wins)."""
    rows: dict[str, dict] = {}
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("id"):
            rows[r["id"]] = r
    return list(rows.values())


def human_train_sessions(rows: list[dict]) -> list[dict]:
    """VALID sessions whose actions may be used as labels. bot_eval is excluded by
    episode_type; a human_correction must additionally carry "train" in usable_for."""
    out = []
    for r in rows:
        if r.get("state") != "VALID":
            continue
        etype = r.get("episode_type")
        if etype == "human_demo" or (etype == "human_correction" and "train" in (r.get("usable_for") or [])):
            out.append(r)
    return out


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(st.get("trained"), list):
                return st
        except Exception:
            print(f"[auto-train] warn: unreadable state {path} — starting fresh")
    return {"trained": [], "last_run": None}


def save_state(path: Path, state: dict) -> None:
    # tmp+replace so a Stop-Process mid-write can never leave a torn state file.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- process gates

def _scan_cmdline(match: str) -> list[dict]:
    """python.exe processes whose command line -matches `match`. Same CIM+JSON technique
    as bot_ui._scan_external() (wmic is absent on this Windows box); only the pattern
    differs. One launch can appear twice (venv shim + uv worker) — for a boolean gate the
    duplicate is harmless, first pid is reported."""
    ps = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
          f"Where-Object {{ $_.CommandLine -match '{match}' }} | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        cp = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                            capture_output=True, text=True, timeout=25,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads((cp.stdout or "").strip() or "[]")
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    return [{"pid": int(r["ProcessId"]), "cmdline": (r.get("CommandLine") or "")[:180]}
            for r in data if r.get("ProcessId")]


def _frames(s: dict) -> int:
    return (s.get("actions") or {}).get("frames", 0)


def _vram_free_mib() -> int | None:
    """Free VRAM (MiB) on the fullest GPU via nvidia-smi; None when it cannot be read —
    an unreadable probe is treated as 'enough' since --allow-bot-concurrent already
    accepts sharing the card."""
    try:
        cp = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=15,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if cp.returncode == 0:
            vals = [int(x) for x in cp.stdout.split() if x.strip().isdigit()]
            if vals:
                return min(vals)
    except Exception:
        pass
    return None


def evaluate(sessions: list[dict], trained: set[str], min_frames: int,
             skip_process_checks: bool = False, allow_bot_concurrent: bool = False,
             min_vram_mib: int = 8000) -> tuple[dict | None, str | None]:
    """Return (session_to_train, None) when every gate holds, else (None, skip_reason)."""
    if len(sessions) < 2:
        return None, f"only {len(sessions)} VALID human sessions (need >=2)"
    new = sorted((s for s in sessions if s["id"] not in trained),
                 key=lambda s: s.get("checked") or "", reverse=True)
    if not new:
        return None, f"{len(sessions)} VALID human sessions, none new"
    cand = next((s for s in new if _frames(s) >= min_frames), None)
    if cand is None:
        return None, f"new session {new[0]['id']} too short ({_frames(new[0])}f < {min_frames}f)"
    if skip_process_checks:
        return cand, None
    if allow_bot_concurrent:
        # gate 4 only: the bot may keep playing, but the card must keep head-room
        free = _vram_free_mib()
        if free is not None and free < min_vram_mib:
            return None, f"VRAM free < {min_vram_mib} MiB (bot đang chơi)"
    else:
        bots = _scan_external()
        if bots:
            return None, f"bot running (pid {bots[0]['pid']})"
    for label, pat in (("recorder", RECORDER_MATCH), ("training", TRAIN_MATCH)):
        hits = _scan_cmdline(pat)
        if hits:
            return None, f"{label} running (pid {hits[0]['pid']})"
    return cand, None


# ---------------------------------------------------------------- run

def _champion_path() -> str:
    # Same pointer/bootstrap logic as learning_loop._champion() — read, not duplicated.
    ptr = BC / "champion.json"
    if ptr.exists():
        try:
            p = json.loads(ptr.read_text(encoding="utf-8")).get("path")
            if p:
                return p
        except Exception:
            pass
    return "out/fc/bc/policy_s3.pt"


def _child_env() -> dict:
    """Env for spawned python children: PYTHONPATH/PYTHONHOME dropped so an inherited
    parent env (e.g. the Hermes kernel terminal) can never shadow the venv's packages —
    kernel numpy 2.4.3 has a broken pyd that killed every watcher-fired learning_loop at
    `import numpy` (kb3 postmortem)."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def run_loop(session: dict, log_path: Path) -> dict:
    """Invoke learning_loop unmodified, stdout/stderr appended to the watcher log."""
    tag = session["id"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"session": tag, "started": _now(), "finished": None,
           "exit_code": None, "verdict": None, "delta_macro_f1": None, "champion": None}
    cmd = [sys.executable, "-m", "agent.learning_loop",
           "--session", str(session["dir"]), "--tag", tag, "--epochs", "3"]
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {_now()} auto-train -> {' '.join(cmd)}\n")
        try:
            r = subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT,
                               env=_child_env())
            rec["exit_code"] = r.returncode
        except Exception as exc:
            fh.write(f"[auto-train] launch failed: {exc}\n")
            rec["exit_code"] = -1
    rec["finished"] = _now()
    rep = BC / f"eval_{tag}.json"
    if rep.exists():
        try:
            ev = json.loads(rep.read_text(encoding="utf-8"))
            rec["verdict"] = ev.get("verdict")
            rec["delta_macro_f1"] = ev.get("delta_macro_f1")
        except Exception:
            pass
    rec["champion"] = _champion_path()
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def tick(args, say) -> None:
    sessions = human_train_sessions(read_ledger())
    state = load_state(_resolve(args.state))
    cand, why = evaluate(sessions, set(state.get("trained") or []),
                         args.min_new_frames, args.ignore_process_checks,
                         args.allow_bot_concurrent, args.min_vram_mib)
    if cand is None:
        say(f"[auto-train] skip: {why}")
        if not args.dry_run and not _resolve(args.state).exists():
            save_state(_resolve(args.state), state)  # create-once so the file exists
        return

    frames = _frames(cand)
    cmd = (f"{sys.executable} -m agent.learning_loop --session {cand['dir']} "
           f"--tag {cand['id']} --epochs 3")
    if args.dry_run:
        say(f"[auto-train] {len(sessions)} VALID human sessions; new: {cand['id']} "
            f"({frames}f) -> would run: {cmd}")
        return

    say(f"[auto-train] {len(sessions)} VALID human sessions; new: {cand['id']} "
        f"({frames}f) -> running: {cmd}")
    rec = run_loop(cand, _resolve(args.log))
    state.setdefault("trained", []).append(cand["id"])
    state["last_run"] = rec["finished"]
    save_state(_resolve(args.state), state)
    say(f"[auto-train] {cand['id']} exit={rec['exit_code']} verdict={rec['verdict']} "
        f"Δmacro_f1={rec['delta_macro_f1']} champion={rec['champion']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--once", action="store_true", help="single gate check then exit (Scheduled Task)")
    ap.add_argument("--poll", type=float, default=None, metavar="SECONDS",
                    help="loop forever, checking every SECONDS")
    ap.add_argument("--min-new-frames", type=int, default=1000)
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--dry-run", action="store_true",
                    help="evaluate and print what WOULD happen; writes nothing")
    ap.add_argument("--ignore-process-checks", action="store_true",
                    help="diagnostic: skip the bot/recorder/train process gates "
                         "(never used by the scheduled action)")
    ap.add_argument("--allow-bot-concurrent", action="store_true",
                    help="bypass ONLY the bot gate (4): a new session may train while "
                         "play_bc_pad is running, provided nvidia-smi reports >= "
                         "--min-vram-mib free. Recorder (5) and train (6) gates still "
                         "apply, so double-training stays impossible.")
    ap.add_argument("--min-vram-mib", type=int, default=8000,
                    help="min free GPU memory in MiB required by --allow-bot-concurrent")
    args = ap.parse_args()

    def say(msg: str) -> None:
        print(msg, flush=True)
        if not args.dry_run:  # dry-run writes nothing, including the log
            lp = _resolve(args.log)
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("a", encoding="utf-8") as fh:
                fh.write(f"[{_now()}] {msg}\n")

    if args.poll is None or args.once:  # --once (or no mode flag) = single tick
        tick(args, say)
        return 0
    while True:
        try:
            tick(args, say)
        except Exception as exc:
            say(f"[auto-train] tick error: {exc}")
        try:
            time.sleep(args.poll)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
