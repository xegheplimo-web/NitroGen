"""Offline smoke replay of the rule stack over a recorded live round.

Purpose: catch integration crashes (TypeError/NameError in the play loop wiring)
WITHOUT needing the game, and print how often each rule would actually fire.
It replays the recorded radar blobs + policy probabilities through the same
PlayCore + RuleOverlay objects the live loop uses.

    python scripts/replay_overlay_smoke.py out/fc/live_20261103_gru2

Not a metric of skill: the probabilities are from the old run, so assisted shots
reflect today's rules applied to yesterday's policy output.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nitrogen"))
sys.path.insert(0, str(ROOT / "agent"))

import play_core as pc                      # noqa: E402
from defense_controller import DefenseConfig, DefenseController   # noqa: E402
from movement_controller import MovementConfig, MovementController  # noqa: E402
from radar import BallPicker               # noqa: E402
from rule_overlay import OverlayConfig, RuleOverlay              # noqa: E402


def rows(p: Path, want_ok: bool | None = None):
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if want_ok is None or r.get("ok") is want_ok:
            out.append(r)
    return out


def main() -> int:
    rec = Path(sys.argv[1] if len(sys.argv) > 1 else "out/fc/live_20261103_gru2")
    blobs = [r for r in rows(rec / "radar.jsonl") if "blobs" in r]
    probs_rows = rows(rec / "probs.jsonl")
    if not blobs or not probs_rows:
        print(f"[smoke] {rec}: need radar blobs + probs.jsonl")
        return 2

    cfg = pc.CoreConfig(
        press_gap={"SOUTH": 1.2, "EAST": 0.4},
        attack_assist=True, sprint_assist=True,
        shot_dist=0.10, shot_gap_s=1.5, shot_zone=0.66,
    )
    overlay = RuleOverlay(
        defense=DefenseController(DefenseConfig(gain_margin=0.10)),
        movement=MovementController(MovementConfig()),
        cfg=OverlayConfig(mode="active", movement_mode="active"),
    )
    core = pc.PlayCore(cfg, overlay=overlay)
    picker = BallPicker()

    modes, reasons, presses = Counter(), Counter(), Counter()
    prev = set()
    shots = 0
    for k, bl in enumerate(blobs):
        p = probs_rows[min(k, len(probs_rows) - 1)]["p"]
        pr = np.asarray(p, dtype="float32")
        state = {"ok": True, "n": len(bl["blobs"]), "blobs": bl["blobs"],
                 "ball": picker.pick(bl["blobs"], t=k * 0.16)}
        cmd = core.step(pr, 0.0, 0.0, now_s=k * 0.16, radar_state=state,
                        radar_age_ms=50.0)
        cur = set(cmd.buttons)
        for t in cur - prev:
            presses[t] += 1
        prev = cur
        if "EAST" in cur and (cmd.overlay or {}).get("movement"):
            shots += 1
        mv = (cmd.overlay or {}).get("movement") or {}
        modes[mv.get("mode")] += 1
        reasons[mv.get("reason")] += 1

    frames = len(blobs)
    print(f"[smoke] {rec.name}: {frames} ticks, no exception")
    print(f"[smoke] mode   {modes.most_common()}")
    print(f"[smoke] reason {reasons.most_common(6)}")
    print(f"[smoke] presses {presses.most_common(6)}")
    print(f"[smoke] east-rising {presses.get('EAST', 0)} | rt held on "
          f"{sum(1 for _ in ())} (see below)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
