"""Overnight supervisor v2 for FC Online: a segment-launch loop on audited heuristics.

play_bc_pad.py plays ONE segment: the policy drives the pad on pitch, and its audited
PhaseSkipper advances in-match waiting screens. This supervisor only decides WHEN to
launch a segment — it grabs the game frame once per loop, classifies the screen, and
either launches a segment subprocess or waits:

    pitch     pixel gate passes AND live-match HUD text -> launch a segment
              (bot + skipper own the match for --segment-seconds)
    waiting   greenish or prompt-bearing screen WITHOUT a live clock -> launch a
              segment. Lineup confirm / post-match boards / standalone halftime
              stats: the runner's PhaseSkipper presses the audited prompt
              ("xac nhan", "tiep tuc", "nhan nut", ...); --allow-non-pitch keeps
              the segment alive until the pitch gate flips on.
    menu      club main UI (bottom-tab tokens, no live clock) -> v1 does NOT launch
              or navigate from here; log + save the frame for later calibration.
    loading   dark / no-text frame -> wait, never act.
    no_window game window not found -> wait.
    unknown   text that matches nothing (incl. live HUD on a non-green frame, e.g.
              a replay close-up) -> wait and re-classify.

The supervisor NEVER presses a pad/keyboard key itself — vgamepad is deliberately
not imported here. All game input goes through the segment subprocess, whose key
presses are the audited ones in play_bc_pad.py / phase_skip.py.

Scope: Practice/Kick-off vs AI offline ONLY (EA anti-cheat constraint) — nothing
here touches Ultimate Team or any online mode.

    python agent/overnight_fc.py --observe           # classify + log only (calibrate)
    python agent/overnight_fc.py --matches 30        # overnight loop (default policy)
    python agent/overnight_fc.py --once --observe    # one classification + one action
    python agent/overnight_fc.py --matches 30 --no-match-auto-park
        # T-108: park + exit 3 after 2 consecutive no-match rounds (see agent/auto_park.py)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from nitrogen.fc_env import DxgiCapture, find_window  # noqa: E402

try:  # Windows winsdk OCR wrapper; importable as script (bare names) or module (agent.*)
    from agent.menu_driver import _ocr  # noqa: E402
except ImportError:  # pragma: no cover
    from menu_driver import _ocr  # noqa: E402

try:  # audited waiting-screen heuristics (P0b audit): normalization, live-HUD sets,
    # the clock regex and the prompt groups + matchers are reused verbatim —
    # do not re-invent tokens here.
    from agent.phase_skip import (ADVANCE_PROMPTS, FUSED_PROMPTS, _CLOCK_RE,  # noqa: E402
                                  _looks_live, _norm, _phrase_hit, _tok_eq)
except ImportError:  # pragma: no cover
    from phase_skip import (ADVANCE_PROMPTS, FUSED_PROMPTS, _CLOCK_RE,
                            _looks_live, _norm, _phrase_hit, _tok_eq)

try:  # T-108 no-match auto-park watcher (pure stdlib — safe next to cv2 imports)
    from agent import auto_park  # noqa: E402
except ImportError:  # pragma: no cover
    import auto_park  # noqa: E402

OUT = REPO / "out" / "fc" / "overnight"
STOP_FILE = OUT / "STOP"
PY = Path(sys.executable)

# ---------------------------------------------------------------- screen classes
# Pixel gate: EXACT port of play_bc_pad.py gate v3 (meta.json "gate" line). Frames are
# RGB (dxcam output_color="RGB"). The gate alone CANNOT separate a live match from a
# green-dominant lineup board — that is what the live-HUD check below is for.
GATE_GREEN_MIN = 0.45
GATE_DARK_MAX = 0.12
GATE_WHITE_MAX = 0.05
# Looser "greenish" bar for waiting screens: lineup/post-match boards are green-dominant
# but may carry brighter panels than a clean pitch frame, so they can miss the full gate.
GREENISH_MIN = 0.30

# Club/main-UI furniture, as token groups for the audited fuzzy matcher (Windows OCR
# mangles these screens badly: measured "Quan ly CT" -> "quan iy ct"). Bottom tab bar
# plus the "Phim tat" shortcut legend and the squad-management title, both of which
# only render in club UI — measured on menu_back.png / menu_after_start.png.
MENU_TABS = (("quan", "ly", "ct"), ("quan", "ly", "cau", "thu"), ("phim", "tat"),
             ("trung", "tam", "nhiem", "vu"), ("ttcn",), ("theo", "doi"),
             ("vi", "pham"), ("shop",), ("clb",), ("su", "kien"))


def _menu_hit(text: str) -> str | None:
    """Club-UI tab/legend phrase present (ordered-adjacent, fuzzy per token)."""
    toks = text.split()
    flat = text.replace(" ", "")
    for group in MENU_TABS:
        if len(group) == 1:
            if any(_tok_eq(group[0], t) for t in toks):
                return group[0]
        elif _phrase_hit(group, toks, flat):
            return " ".join(group)
    return None


def _prompt_hit(text: str) -> str | None:
    """Advance-prompt phrase present — the audited ADVANCE_PROMPTS/FUSED_PROMPTS groups
    and matchers, WITHOUT the live/settings context guards. Those guards exist for
    press safety (PhaseSkipper must not fire 'xac nhan' on a live HUD hint); this
    classifier never presses anything, so a lineup phrase on a stat-noisy screen is
    still honest 'waiting' evidence."""
    toks = text.split()
    tok_set = set(toks)
    flat = text.replace(" ", "")
    for group in ADVANCE_PROMPTS:
        label = " ".join(group)
        if len(group) == 1:
            if any(_tok_eq(group[0], t) for t in tok_set):
                return label
        elif _phrase_hit(group, toks, flat):
            return label
    for fused, label in FUSED_PROMPTS:
        if fused in flat:
            return label
    return None


def pitch_gate(frame) -> dict:
    """Exact port of the play_bc_pad.py v3 pixel gate (RGB frame). Returns the features
    so every classify decision is auditable from the log row alone."""
    small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
    r = small[:, :, 2].astype(np.float32)
    g = small[:, :, 1].astype(np.float32)
    b = small[:, :, 0].astype(np.float32)
    green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
    dark = float((small.mean(axis=2) < 40).mean())
    white = float((small.mean(axis=2) > 200).mean())
    return {"green_frac": round(green_frac, 3), "dark": round(dark, 3),
            "white": round(white, 3),
            "on_pitch": green_frac >= GATE_GREEN_MIN and dark <= GATE_DARK_MAX
            and white <= GATE_WHITE_MAX}


def _ocr_lines(frame) -> list:
    """Full-res winsdk OCR via menu_driver's wrapper (~0.1-0.3 s — fine once per loop)."""
    tmp = OUT / "_screen.png"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tmp), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return asyncio.run(_ocr(tmp.resolve()))


def analyze(frame, _lines=None) -> tuple[str, dict]:
    """classify + evidence. _lines: test hook — inject OCR output [(text, y, x)]."""
    if frame is None:
        return "no_window", {}
    gate = pitch_gate(frame)
    lines = _ocr_lines(frame) if _lines is None else _lines
    text = _norm(" ".join(t for t, _y, _x in lines))
    toks = set(text.split())
    live = _looks_live(toks, text)  # audited: HUD core tokens or HUD word + match clock
    clock = bool(_CLOCK_RE.search(text))  # audited match-clock pair "49 53" (':' -> ' ')
    tab = _menu_hit(text)
    prompt = _prompt_hit(text)
    info = {**gate, "live": live, "clock": clock, "tab": tab, "prompt": prompt,
            "lines": len(lines), "head": text[:160]}
    if not text:
        return "loading", info  # dark / transition frame with no OCR text: wait
    if tab:
        return "menu", info  # club main UI furniture: v1 never launches from here
    if gate["on_pitch"] and (live or clock):
        # The pixel gate alone cannot separate a live match from a green-dominant
        # lineup board — and on stat-noisy menu text _looks_live alone fires falsely
        # (position label "1st" + stat pair = fake HUD+clock). Only the CONJUNCTION
        # is trustworthy: green pitch AND (audited live HUD or a match-clock pair).
        # The clock is enough as live evidence here because the gate already passed;
        # _looks_live's HUD-word corroboration guards the skipper's UNFILTERED
        # frames, and a false clock on a real pitch frame only costs a label —
        # pitch and waiting take the same action (launch a segment).
        return "pitch", info
    if gate["green_frac"] >= GREENISH_MIN or prompt:
        # Green-dominant or prompt-bearing screen with no confident live pitch:
        # lineup confirm, post-match board, standalone halftime stats, replay
        # overlay — safe to launch; the segment's PhaseSkipper presses the prompt.
        return "waiting", info
    return "unknown", info  # live HUD on a non-green frame, or unrecognized text


def classify(frame, _lines=None) -> str:
    """pitch | waiting | menu | loading | no_window | unknown."""
    return analyze(frame, _lines)[0]


def _grab(title: str = "FC ONLINE"):
    hwnd = find_window(title)
    if not hwnd:
        return None
    cap = DxgiCapture(hwnd)
    frame = cap.grab()
    cap.close()
    return frame


def run_segment(policy: str, seconds: float, record_dir: Path,
                radar_log: bool = False) -> int:
    """One segment = one play_bc_pad subprocess (its PhaseSkipper owns all presses).
    radar_log=True adds --radar-log so the T-108 auto-park watcher gets its only
    trusted IN_MATCH evidence (radar.jsonl marker rows)."""
    cmd = [str(PY), str(REPO / "agent" / "play_bc_pad.py"), "--policy", policy,
           "--seconds", str(seconds), "--record", str(record_dir),
           "--episode-type", "bot_eval", "--hud-every", "10", "--allow-non-pitch"]
    if radar_log:
        cmd.append("--radar-log")
    print(f"[seg] $ {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="out/fc/bc/policy_s3.pt")
    ap.add_argument("--segment-seconds", type=float, default=660.0)
    ap.add_argument("--matches", type=int, default=0, help="0 = run until max-hours/stop file")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--observe", action="store_true",
                    help="never launch segments — just classify + log every screen (calibration)")
    ap.add_argument("--once", action="store_true", help="one classify + one action, then exit")
    ap.add_argument("--no-match-auto-park", dest="no_match_auto_park",
                    action="store_true",
                    help="T-108: after each segment evaluate in-match evidence; park the "
                         "loop + exit 3 after auto_park.MAX_NO_MATCH_ROUNDS consecutive "
                         "no-match rounds (adds --radar-log to segments so radar.jsonl exists)")
    ap.add_argument("--title", default="FC ONLINE")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    run_log = (OUT / "overnight.jsonl").open("a", encoding="utf-8")

    def log(row: dict) -> None:
        row["t"] = time.strftime("%H:%M:%S")
        run_log.write(json.dumps(row, ensure_ascii=False) + "\n")
        run_log.flush()
        print("    " + json.dumps(row, ensure_ascii=False)[:220], flush=True)

    t0 = time.time()
    matches_done = 0
    iteration = 0
    last_menu_text = ""
    log({"event": "start", "policy": args.policy, "observe": args.observe,
         "matches_target": args.matches, "max_hours": args.max_hours})

    while True:
        iteration += 1
        if (STOP_FILE.exists()
                or (args.matches and matches_done >= args.matches)
                or time.time() - t0 > args.max_hours * 3600):
            log({"event": "stop", "reason": ("stop_file" if STOP_FILE.exists() else
                                             ("matches_done" if matches_done >= args.matches
                                              else "max_hours")),
                 "matches_done": matches_done, "iterations": iteration})
            break

        frame = _grab(args.title)
        state, info = analyze(frame)
        log({"event": "classify", "state": state, "iter": iteration, **info})

        if state in ("pitch", "waiting"):
            if args.observe:
                log({"action": f"observe_{state}"})
                if not args.once:
                    time.sleep(8)  # observe cadence: ~1 sample/8s, not per-OCR-tick
            else:
                seg = OUT / f"seg_{time.strftime('%m%d_%H%M%S')}"
                code = run_segment(args.policy, args.segment_seconds, seg,
                                   radar_log=args.no_match_auto_park)
                log({"action": "segment_done", "exit": code, "dir": seg.name})
                if code == 0 and (seg / "summary.json").exists():
                    matches_done += 1
                if args.no_match_auto_park:
                    verdict = auto_park.check_round(
                        seg, state_dir=REPO / "out" / "fc",
                        notify_log=REPO / "out" / "fc" / auto_park.NOTIFY_NAME)
                    log({"event": "auto_park", "state": verdict["state"],
                         "consecutive": verdict["consecutive_no_match_rounds"],
                         "in_match_seconds": verdict.get("in_match_seconds"),
                         "evidence": verdict.get("evidence")})
                    if verdict["state"] == auto_park.PARKED:
                        log({"event": "stop", "reason": auto_park.PARK_REASON,
                             "marker": verdict.get("marker")})
                        run_log.close()
                        return auto_park.EXIT_PARKED
        elif state == "menu":
            # v1: never launch or navigate from the club UI — bank the frame for
            # calibration instead. Timestamped copy only when the screen changed.
            if frame is not None:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(OUT / "menu_last.png"), bgr)
                if info.get("head") != last_menu_text:
                    cv2.imwrite(str(OUT / f"menu_{time.strftime('%m%d_%H%M%S')}.png"), bgr)
                    last_menu_text = info.get("head", "")
            log({"action": "menu_saved"})
            if not args.once:
                time.sleep(8)
        else:
            # loading / unknown / no_window: wait, never act on an unread frame.
            log({"action": "idle", "state": state})
            if not args.once:
                time.sleep(8)

        if args.once:
            break

    run_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
