"""One command to go live: GRU policy + press gaps + defense + attack assist + focus guard.

Wraps the exact configuration agreed in D-63 so a live round is one invocation and
the post-round numbers come from the artifacts on disk, never from memory:

    python out/fc/kbd_trial/go_live.py --seconds 180
    python out/fc/kbd_trial/go_live.py --seconds 600 --record out/fc/live_20261103_f2

Preflight (hard): FC ONLINE must exist and be foreground; Hermes/other windows are
re-focused away automatically by the guard while the run lasts.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("E:/NitroGen-main")
PY = str(ROOT / ".venv/Scripts/python.exe")
GRU = "out/fc/bc/gru_kbd30_s42"
ENCODER = "out/fc/bc/policy_s3.pt"
THR = "out/fc/bc/button_thresholds.json"
# D-65: press rates must be time-based. At 13.4 fps the model's 5% EAST rate becomes
# 44 presses/min with a 0.4 s gap (measured 03/11) — the gap, not the policy, sets spam.
GAP = "SOUTH=0.9,EAST=1.0"


def fg_title() -> str:
    import ctypes
    u = ctypes.windll.user32
    h = u.GetForegroundWindow()
    n = u.GetWindowTextLengthW(h)
    buf = ctypes.create_unicode_buffer(n + 2)
    u.GetWindowTextW(h, buf, n + 2)
    return buf.value


def game_pid() -> int:
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "(Get-Process fczf -EA SilentlyContinue | Select-Object -First 1).Id"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


def force_focus(pid: int, tries: int = 3) -> bool:
    """Bring the game to the foreground: a bare SetForegroundWindow is ignored by
    Windows when the caller is not the active app, so tap Alt first (proven
    pattern) and retry a few times."""
    import ctypes
    u = ctypes.windll.user32
    for _ in range(tries):
        u.keybd_event(0x12, 0, 0, 0)
        u.keybd_event(0x12, 0, 2, 0)
        hwnd = 0
        for h in range(1, 4000):
            hh = u.GetWindowThreadProcessId
            w = u.GetWindowTextLengthW(h)
            if not w:
                continue
            buf = ctypes.create_unicode_buffer(w + 2)
            u.GetWindowTextW(h, buf, w + 2)
            if "FC ONLINE" in buf.value.upper():
                hwnd = h
                break
        if hwnd:
            u.SetForegroundWindow(hwnd)
        time.sleep(0.45)
        if "FC ONLINE" in fg_title().upper():
            return True
    return False


def summarise(rec: Path) -> dict:
    s = {}
    sp = rec / "summary.json"
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf-8"))
    buttons, mv = Counter(), Counter()
    ep = rec / "episode.jsonl"
    if ep.exists():
        for line in ep.read_text(encoding="utf-8").splitlines():
            if line.strip():
                for t in (json.loads(line).get("buttons") or []):
                    buttons[t] += 1
    rp = rec / "radar.jsonl"
    if rp.exists():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                m = r.get("movement")
                if isinstance(m, dict):
                    mv[(m.get("mode"), m.get("reason"))] += 1
    return {"seconds": s.get("seconds"), "frames": s.get("frames"), "fps": s.get("fps"),
            "pitch_pct": s.get("pitch_pct"), "stick_on_pct": s.get("stick_on_pct"),
            "buttons_per_frame": s.get("mean_buttons_per_frame"),
            "button_counts": dict(buttons.most_common(8)),
            # keys are (mode, reason) tuples -> json needs strings
            "movement": {f"{k[0]}/{k[1]}": v for k, v in mv.most_common(6)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--record", default="")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--no-assist", action="store_true")
    ap.add_argument("--no-guard", action="store_true",
                    help="do not steal focus back (use while you watch the match; "
                         "the bot pauses whenever the game loses foreground)")
    args = ap.parse_args()

    if not game_pid():
        print("[go] FC ONLINE is not running — start the game first")
        return 2
    if "FC ONLINE" not in fg_title().upper():
        print("[go] pulling FC ONLINE to the foreground...", flush=True)
        if not force_focus(game_pid()):
            print("[go] could not bring FC ONLINE forward — click it once, then rerun")
            return 2
        print("[go] foreground =", fg_title(), flush=True)

    rec = Path(args.record or time.strftime("out/fc/live_%Y%m%d_%H%M%S"))
    rec.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "agent/play_bc_pad.py",
           "--policy", GRU, "--policy-kind", "gru", "--gru-window", "32",
           "--encoder", ENCODER,
           "--button-thresholds", THR, "--button-gap", GAP,
           "--defense-controller", "--dc-cooldown", "2.0", "--dc-max-per-min", "12",
           "--movement", "active", "--fps", str(args.fps), "--sprint-assist",
           "--radar-log", "--stage-timing", "--radar-dump", "12",
           "--seconds", str(args.seconds), "--record", str(rec)]
    if not args.no_assist:
        cmd += ["--attack-assist"]
    log = rec / "stdout.log"
    print("[go] $", " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        play = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    guard = None
    if not args.no_guard:
        guard = subprocess.Popen([PY, "out/fc/kbd_trial/focus_guard.py",
                                  "--pid", str(play.pid),
                                  "--seconds", str(args.seconds + 20)],
                                 cwd=ROOT, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
    rc = play.wait()
    if guard is not None:
        guard.terminate()
    print("[go] play exit", rc, "| record:", rec, flush=True)
    print(json.dumps(summarise(rec), indent=1, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
