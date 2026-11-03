"""Radar-driven left-stick controller (task T-125) — the hybrid movement lane.

Why this exists: the BC stick head is verified blind (DECISIONS.md D-57/D-58 —
in-domain corr 0.19/0.04, cross-session 0.06; delta features do not transfer),
so movement cannot come from the pixels->GRU path. The radar (agent/radar.py)
already yields ball + own/opp/marker blobs in pitch coordinates, so a tiny
deterministic controller steers the left stick while the BC policy keeps the
buttons — setpiece > defense > movement > bc, arbitrated by rule_overlay.py.

LSTICK CONVENTION (mirrored exactly from the pad layer):
  * agent/record_pad.py:208-209  lx = sThumbLX / 32767, ly = sThumbLY / 32767
    (XInput)  -> lx in [-1,1], +1 = RIGHT on screen; ly in [-1,1], +1 = UP.
  * agent/record_pad.py:74-79    keyboard lane: W/Up -> ly=+1, S/Down -> -1,
    D/Right -> lx=+1, A/Left -> -1  (same sign convention).
  * agent/menu_driver.py:156-157 hold:UP maps to (dx, dy) = (0.0, +1.0).
  * agent/play_bc_pad.py:463     pad.left_joystick_float(x=lx, y=ly) — vgamepad
    takes the same [-1,1] float range.
  So: emit (lx, ly) with +ly = up-screen.

RADAR -> STICK MAPPING: radar coordinates (agent/radar.py:9-11) are x=0 left
goal, x=1 right goal, y=0 top edge of the minimap, y=1 bottom edge. Minimap +y
is DOWN-screen, so a radar offset (dx, dy) maps to stick (dx, -dy): steering
toward higher radar y pushes the stick down (ly < 0).

decide(ball, own, opp, marker, age_ms, gate_on_pitch) ->
    {"lstick": (lx, ly), "reason": str, "mode": "attack"|"defend"|"idle", ...}

  idle    fail-closed (gate off / stale / no marker / no ball / no own side /
          ball behind our own goal line) -> the caller falls back to the BC
          stick ("bc_stick_fallback"), i.e. exactly today's behaviour.
  attack  ball on the half we attack -> steer toward the ball (clamped inside
          the pitch); ball behind the OWN goal line -> idle instead of
          steering backwards into the net.
  defend  ball on our own half -> steer to a goal-side intercept point between
          ball and own goal; if reaching it would move TOWARD our own goal we
          hold in place (defend + zero stick, "holding_goal_side") — never
          goalwards.

Hysteresis: direction changes below cfg.hysteresis_deg keep the previously
emitted direction (cheap committed-action smoothing); the memory is dropped on
idle and on mode flips. Magnitude ramps linearly with distance
(gain * dist), floored at min_stick so the game's own stick deadzone cannot
swallow small commands, capped at max_stick.

Own-goal side is inferred per tick from the own blobs (keeper heuristic,
agent/phase_button_stats.py:70-76: the goal mouth nearest an own dot is the
defended goal); cfg.attack_dir pins it explicitly (+1 attacks x=1, -1 attacks
x=0, 0 = infer — same convention as setpiece_controller.SetPieceConfig).

Pure stdlib on purpose (same contract as defense_controller/rule_overlay): no
cv2/numpy/torch, no clock, no file I/O — importable and testable anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MovementConfig:
    """Every tunable the controller owns. Defaults are the T-125 card's
    constants; distances are radar-fraction units (pitch diagonal ~1.1)."""
    deadzone: float = 0.03          # dist < this -> hold ("on_target")
    max_stick: float = 1.0          # emitted magnitude cap (pad range [-1,1])
    min_stick: float = 0.35         # floor for nonzero commands (over game deadzone)
    gain: float = 4.0               # mag = min(max_stick, gain*dist) -> max at 0.25
    hysteresis_deg: float = 12.0    # direction changes below this keep old dir
    stale_ms: float = 250.0         # radar age above this -> idle (fail-closed)
    pitch_margin: float = 0.02      # steer targets clamped inside the pitch
    behind_goal_margin: float = 0.05  # ball.x past the own-goal line -> idle
    defend_depth: float = 0.30      # intercept = ball + (goal-ball)*depth
    attack_dir: int = 0             # +1 attacks x=1, -1 attacks x=0, 0 = infer
    attack_flip_ticks: int = 8      # consecutive contrary votes needed to flip the inferred dir
    attack_commit_ticks: int = 0    # T-141c: agreeing votes needed BEFORE the first
                                    # commit (0 = commit on first vote, module
                                    # default for unit tests). The live shell
                                    # passes 24: committing on the very first vote let
                                    # a cutscene's fake keeper pin the direction —
                                    # live_234838 then spent 240 s steered toward
                                    # the wrong goal (Sếp reported live).
    attack_window: int = 20         # vote window for the inferred attack direction
    press_radius: float = 0.18      # defending: press the ball when it is this close


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _infer_attack_dir(own) -> int:
    """Keeper heuristic (phase_button_stats.own_goal_side): the goal mouth
    nearest an own blob is the defended one. +1 = attack x=1, -1 = x=0, 0 = ?"""
    cands = [b for b in (own or []) if b.get("x") is not None]
    if not cands:
        return 0
    d_left = min(math.hypot(float(b["x"]) - 0.0, float(b["y"]) - 0.5)
                 for b in cands)
    d_right = min(math.hypot(float(b["x"]) - 1.0, float(b["y"]) - 0.5)
                  for b in cands)
    return +1 if d_left <= d_right else -1


class MovementController:
    """Per-tick lstick decision from radar geometry.

    Stateful only for hysteresis: _dir keeps the last emitted unit stick
    vector so a sub-hysteresis wobble does not flip the stick. reset() drops
    it (call on input pauses, mirroring PlayCore.reset semantics upstream).
    """

    def __init__(self, cfg: MovementConfig | None = None):
        self.cfg = cfg or MovementConfig()
        self._dir: tuple | None = None      # last emitted unit stick vector
        self._mode: str | None = None       # mode that vector was emitted in
        self._cos_hyst = math.cos(math.radians(self.cfg.hysteresis_deg))
        # inferred attack direction is STABLE by design: per-tick keeper-heuristic
        # output is noisy (measured ~25% tick-to-tick flips on real radar rounds),
        # so the controller votes and only flips on sustained contrary evidence.
        self._adir = int(self.cfg.attack_dir) or 0
        self._votes: list[int] = []
        self._disagree = 0

    def reset(self) -> None:
        self._dir = None
        self._mode = None
        if not self.cfg.attack_dir:
            self._adir = 0
        self._votes = []
        self._disagree = 0

    def _resolve_attack_dir(self, own) -> int:
        cfg = self.cfg
        if cfg.attack_dir:
            return int(cfg.attack_dir)
        cur = _infer_attack_dir(own)
        if cur == 0:
            return self._adir
        self._votes.append(cur)
        if len(self._votes) > cfg.attack_window:
            self._votes.pop(0)
        if self._adir == 0:
            # T-141c: commit only on a FULL vote window with a strong majority.
            # (>= attack_commit_ticks can never fire while the window cap is
            # attack_window — the first cut of the gate deadlocked at adir 0
            # forever.) The commit window also only ticks with a marker on
            # pitch, so cutscene/menu frames never contaminate the vote.
            if (len(self._votes) >= min(cfg.attack_commit_ticks, cfg.attack_window)
                    and cfg.attack_window >= 4
                    and self._votes.count(cur) * 5 >= 4 * len(self._votes)):
                self._adir = cur
                self._disagree = 0
            return self._adir
        if cur != self._adir:
            self._disagree += 1
            if (self._disagree >= cfg.attack_flip_ticks
                    and self._votes.count(cur) * 2 > len(self._votes)):
                self._adir = cur
                self._disagree = 0
                self._votes = [cur]
        else:
            self._disagree = 0
        return self._adir

    # ---------------------------------------------------------------- decide

    def decide(self, ball=None, own=(), opp=(), marker=(), age_ms=None,
               gate_on_pitch: bool = True) -> dict:
        """One radar frame -> one lstick decision (see module docstring)."""
        cfg = self.cfg
        markers = ([m for m in marker] if isinstance(marker, (list, tuple))
                   else ([marker] if marker else []))
        ball_xy = ({"x": float(ball["x"]), "y": float(ball["y"])}
                   if ball else None)
        adir = 0

        def out(mode, stick, reason, target=None, dist=None, mk=None):
            # pure row builder — mode/hysteresis bookkeeping lives in _enter.
            return {"lstick": (round(float(stick[0]), 4),
                               round(float(stick[1]), 4)),
                    "reason": reason, "mode": mode,
                    "target": target, "dist": dist,
                    "attack_dir": adir,
                    "marker": ({"x": round(float(mk["x"]), 4),
                                "y": round(float(mk["y"]), 4)}
                               if mk else None),
                    "ball": ball_xy,
                    "n_opp": len(opp or ())}

        def idle(reason):
            # fail-outs always drop the direction memory: a stale direction
            # must not drag the next steer after a blackout.
            self._dir = None
            self._mode = "idle"
            return out("idle", (0.0, 0.0), reason)

        # ------------------------------------------------ fail-closed gates
        if not gate_on_pitch:
            return idle("gate_off")
        if age_ms is None or not (0.0 <= float(age_ms) <= cfg.stale_ms):
            return idle("radar_stale")
        if not markers:
            return idle("no_marker")
        if ball_xy is None:
            return idle("no_ball")

        adir = self._resolve_attack_dir(own)
        if adir == 0:
            return idle("no_own_side")
        goal_x = 0.0 if adir > 0 else 1.0   # defended goal mouth x

        bx, by = ball_xy["x"], ball_xy["y"]
        if ((adir > 0 and bx < cfg.behind_goal_margin)
                or (adir < 0 and bx > 1.0 - cfg.behind_goal_margin)):
            # ball behind OUR line: steering to it walks the player backwards
            # into the net. Hold; the BC fallback applies per spec.
            return idle("behind_own_goal")

        # the '+' cursor can split into several blobs; the real one tracks the
        # controlled player, so keep the candidate nearest the ball (same rule
        # as DefenseController).
        mk = min(markers, key=lambda m: (float(m["x"]) - bx) ** 2
                 + (float(m["y"]) - by) ** 2)
        mx, my = float(mk["x"]), float(mk["y"])
        m = cfg.pitch_margin

        attacking_half = bx > 0.5 if adir > 0 else bx < 0.5
        if attacking_half:
            tx = _clamp(bx, m, 1.0 - m)
            ty = _clamp(by, m, 1.0 - m)
            return self._steer("attack", tx, ty, mx, my, "chase_ball", out, mk)

        # defend: press when the ball is very close, else take a goal-side
        # intercept. The hold rule is the ORIGINAL vector test (moving to the
        # intercept must not project positively onto the goal direction) —
        # "covered" is not the same as "already tighter": a marker parked
        # between the ball and the goal still has to step OUT to close down.
        gx, gy = goal_x, 0.5
        dist_ball = math.hypot(bx - mx, by - my)
        if dist_ball <= cfg.press_radius:
            return self._steer("defend", bx, by, mx, my, "press_ball", out, mk)
        ix = bx + (gx - bx) * cfg.defend_depth
        iy = by + (gy - by) * cfg.defend_depth
        ix = _clamp(ix, m, 1.0 - m)
        iy = _clamp(iy, m, 1.0 - m)
        to_int = (ix - mx, iy - my)
        to_goal = (gx - mx, gy - my)
        if (to_int[0] * to_goal[0] + to_int[1] * to_goal[1]) > 0:
            self._enter("defend")
            return out("defend", (0.0, 0.0), "holding_goal_side",
                       target=(round(ix, 4), round(iy, 4)),
                       dist=round(math.hypot(*to_int), 4), mk=mk)
        return self._steer("defend", ix, iy, mx, my, "goal_side_intercept",
                           out, mk)

    # ----------------------------------------------------------------- steer

    def _steer(self, mode, tx, ty, mx, my, reason, out, mk):
        """Shared attack/defend steer: deadzone, magnitude ramp, hysteresis,
        radar->stick y flip. Returns the decision dict."""
        cfg = self.cfg
        self._enter(mode)   # mode flips drop the direction memory
        dx, dy = tx - mx, ty - my
        dist = math.hypot(dx, dy)
        tgt = (round(tx, 4), round(ty, 4))
        if dist < cfg.deadzone:
            return out(mode, (0.0, 0.0), "on_target", target=tgt,
                       dist=round(dist, 4), mk=mk)

        ux, uy = dx / dist, dy / dist
        # radar +y is down-screen, stick +ly is up -> flip the y component.
        sx, sy = ux, -uy
        if (self._dir is not None
                and sx * self._dir[0] + sy * self._dir[1] >= self._cos_hyst):
            sx, sy = self._dir                    # < hysteresis: keep direction

        mag = min(cfg.max_stick, cfg.gain * dist)
        mag = max(mag, cfg.min_stick)             # floor: above game deadzone
        self._dir = (sx, sy)
        return out(mode, (sx * mag, sy * mag), reason, target=tgt,
                   dist=round(dist, 4), mk=mk)

    def _enter(self, mode: str) -> None:
        """Hysteresis memory is per-mode: an attack->defend (or back) flip
        must not drag the next steer toward the previous mode's direction."""
        if mode != self._mode:
            self._dir = None
        self._mode = mode
