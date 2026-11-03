"""Rule-based LB player-switch + anti-stuck overlay for FC Online defence (job kb5).

Why this exists: the human demos never pressed LEFT_SHOULDER, so the BC policy's LB head
is dead (prob ~0) and the bot never changes the controlled player -- it chases the ball
with whoever was selected at kickoff and orbits the pitch. The radar (agent/radar.py)
already tells us where the yellow '+' cursor (the player we control, cls=="marker") and
the ball sit, so a tiny deterministic rule layer can cover the missing action.

Pure stdlib on purpose: this module must stay importable and testable without
torch/cv2/numpy, and it must NOT import agent/radar.py -- the caller runs the radar and
passes blobs + the ball candidate in.

decide(blobs, press_history, now_s, gate_on_pitch, ball=None) -> dict:
  IDLE   gate off / no marker / no ball / already near the ball -> action "none".
  DEFEND marker->ball distance > cfg.dist_switch                -> want one LB tap
         (reason "far_from_ball").
  STUCK  no button press inside cfg.stuck_silent_s AND distance still > cfg.stuck_dist
         -> anti run-in-circles escape (reason "stuck"); wins over DEFEND when both hold.

A wanted switch only fires if it also passes (a) cfg.cooldown_s since the last LB press
-- ours or one observed inside press_history -- and (b) cfg.max_switch_per_min over a
sliding cfg.window_s window. Otherwise the decision is action "none" with reason
"cooldown" or "rate_limit". The controller never touches the pad itself; the caller
maps action "switch" to a LEFT_SHOULDER press.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

SWITCH_BUTTON = "LEFT_SHOULDER"


@dataclass
class DefenseConfig:
    dist_switch: float = 0.28
    gain_margin: float = 0.10       # only switch when a TEAMMATE is this much
                                    # closer to the ball than the controlled man       # radar-fraction marker->ball distance asking for a switch
    cooldown_s: float = 1.2         # min seconds between two LB presses (ours or observed)
    max_switch_per_min: int = 25    # rate cap over the sliding window
    window_s: float = 60.0          # rate window length in seconds
    stuck_silent_s: float = 6.0     # no buttons for this long -> suspect running in circles
    stuck_dist: float = 0.15        # still this far from the ball while silent -> escape


class DefenseController:
    """Stateless-per-frame rules on top of a small amount of timing state."""

    def __init__(self, cfg: DefenseConfig | None = None):
        self.cfg = cfg or DefenseConfig()
        self.state = "IDLE"
        self._switches: deque[float] = deque()  # LB press times inside the rate window
        self._seen: set[float] = set()          # every switch time folded in (dedupe)
        self._last_switch_s = float("-inf")

    def decide(self, blobs, press_history, now_s: float, gate_on_pitch: bool,
               ball: dict | None = None) -> dict:
        """One radar frame -> one decision. See module docstring for the rule table."""
        self._observe_presses(press_history, now_s)
        markers = [b for b in (blobs or []) if b.get("cls") == "marker"]

        def out(action: str, reason: str, state: str, marker=None, dist=None) -> dict:
            self.state = state
            return {"action": action, "reason": reason, "state": state,
                    "ball": ({"x": ball["x"], "y": ball["y"]} if ball else None),
                    "marker": ({"x": marker["x"], "y": marker["y"]} if marker else None),
                    "dist": dist}

        if not gate_on_pitch:
            return out("none", "gate_off", "IDLE")
        if not markers:
            return out("none", "no_marker", "IDLE")
        if ball is None:
            return out("none", "no_ball", "IDLE", marker=markers[0])

        # Multiple '+' cursors happen when the marker glyph splits; the real one tracks
        # the controlled player, so keep the candidate nearest the ball.
        bx, by = float(ball["x"]), float(ball["y"])
        marker = min(markers, key=lambda m: (float(m["x"]) - bx) ** 2 + (float(m["y"]) - by) ** 2)
        dist = math.hypot(float(marker["x"]) - bx, float(marker["y"]) - by)

        stuck = self._silent(press_history, now_s) and dist > self.cfg.stuck_dist
        defend = dist > self.cfg.dist_switch
        if not (stuck or defend):
            return out("none", "close", "IDLE", marker, dist)
        # Blind distance switching parks a defender out of shape: if no team-mate is
        # meaningfully closer to the ball than the man we already control, switching
        # would only hand control to a worse-placed player. Measured on 142 s of live
        # radar (20261103): 50% of ticks sit above dist_switch, so the old rule asked
        # for ~20 switches/min -- i.e. permanent LB spam.
        teammates = [b for b in (blobs or []) if b.get("cls") == "own"]
        if teammates:
            best = min(math.hypot(float(b["x"]) - bx, float(b["y"]) - by)
                       for b in teammates)
            if best + self.cfg.gain_margin >= dist:
                # nobody meaningfully closer -> keep the man we control
                return out("none", "no_better_option", "DEFEND", marker, dist)

        state = "STUCK" if stuck else "DEFEND"
        if now_s - self._last_switch_s < self.cfg.cooldown_s:
            return out("none", "cooldown", state, marker, dist)
        if len(self._switches) >= self.cfg.max_switch_per_min:
            return out("none", "rate_limit", state, marker, dist)

        self._record_switch(now_s)
        return out("switch", "stuck" if stuck else "far_from_ball", state, marker, dist)

    # -- internals ---------------------------------------------------------

    def _silent(self, press_history, now_s: float) -> bool:
        """No non-empty button set inside the last cfg.stuck_silent_s seconds.

        An empty history (or a history of empty frozensets) counts as silent: the caller
        appends one entry per frame, so "frames are flowing but nothing is pressed" is
        exactly the run-in-circles signature this guard exists for.
        """
        cutoff = now_s - self.cfg.stuck_silent_s
        for t, btns in press_history or []:
            if t > cutoff and btns:
                return False
        return True

    def _observe_presses(self, press_history, now_s: float) -> None:
        """Fold LB presses seen in press_history into the cooldown/rate bookkeeping.

        The policy (or a human co-pilot) tapping LB must count against both limits,
        otherwise the overlay would happily double-switch right after them.
        """
        for t, btns in press_history or []:
            if SWITCH_BUTTON in (btns or ()) and t not in self._seen:
                self._seen.add(t)
                self._switches.append(t)
        self._switches = deque(sorted(self._switches))
        # Strict < cutoff: a switch exactly window_s old still counts against the cap,
        # which guarantees <= max_switch_per_min inside ANY closed 60 s window.
        cutoff = now_s - self.cfg.window_s
        while self._switches and self._switches[0] < cutoff:
            self._switches.popleft()
        self._last_switch_s = self._switches[-1] if self._switches else float("-inf")

    def _record_switch(self, now_s: float) -> None:
        self._seen.add(now_s)
        self._switches.append(now_s)
        self._last_switch_s = now_s
