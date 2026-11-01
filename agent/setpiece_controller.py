"""Set-piece controller + attacking planner — deterministic rule layer (task T-113).

GPT consult `docs/gpt_consult_setpiece_20261102.md` verdict: CONDITIONAL GO —
rule layer first, no training-weight changes. Sếp directive: throw-ins / corners /
free kicks must be taken by the bot instead of idling until the game auto-takes
them, and open-play attacking needs pass/run/cross coordination + calibrated
shooting.

Scope and safety (read before touching):
- Open Soccer / local play only. FC Online stays observation-only: this module
  never sends input, never navigates menus, never touches START. It only decides;
  the caller owns the pad.
- Pure stdlib, like defense_controller: no cv2/numpy/torch imports. The caller
  feeds ONE radar observation dict per frame and a clock (now_s); the module
  replies with ONE decision dict. That is the whole interface — the FSM, the
  radar-signal derivation, the per-phase policies, and the safety gates all live
  inside, so it replays cleanly over recorded radar.jsonl.
- Fail-closed everywhere: phase UNKNOWN -> no buttons; radar lost -> park;
  >verify_timeout_s after the action and the piece still sits there -> one
  OWNER_NOTIFICATION flag, never an infinite retry; any requested hold >
  hold_approve_ms (2 s default) -> blocked + OWNER_APPROVAL flag; no blind
  backup action.

Button mapping (verified, agent/record_pad.py l60-67 + agent/play_core.py):
  SOUTH = A  pass          EAST  = B  shoot
  WEST  = X  lob/cross     NORTH = Y  through ball

FSM: IN_MATCH -> DETECT -> PLAN -> EXECUTE -> VERIFY -> COOLDOWN -> IN_MATCH.
Detection needs >= min_signals independent signals AND the same candidate for
stable_frames consecutive frames. Radar-derived signals (computed HERE, not in
radar.py — the ticket forbids touching it): ball_on_touchline, ball_near_corner,
ball_stationary, open_field, pitch_geometry_confidence, phase_duration_ms.
UI cues (throw-in/corner/free-kick overlays) are counted as independent signals;
camera_sweep is supporting evidence only and never counted. radar.jsonl rows
carry no ball column, so when the caller supplies ball=None the module derives
its own stateless pick from the blobs (BallPicker's static rejection would drop
exactly the parked set-piece ball — see radar.py BALL_STATIC_FRAMES note).

Per-frame observation dict:
  {"ok": bool, "blobs": [{x,y,area,cls,...}], "ball": {"x","y"}|None,
   "ui": {"throw_in":bool,"corner":bool,"free_kick":bool,"camera_sweep":bool},
   "attack_dir": +1|-1|0, "pitch_gate": bool, "ours": bool|None}

Decision dict (always the full schema):
  state, phase, action, buttons, hold_ms, aim, reason,
  phase_confidence, phase_source, phase_timeout, action_already_fired,
  flags{owner_notification, owner_approval_required, radar_lost,
        uncalibrated_shot}, detail{signals, candidate, plan}

    .venv/Scripts/python.exe -m agent.setpiece_controller --demo   # synthetic dry-run
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass

# -- verified mapping (agent/record_pad.py BUTTON_MASK_TO_TOKEN) ----------------
BTN_PASS = "SOUTH"      # A  -> pass / throw-in
BTN_SHOOT = "EAST"      # B  -> shoot
BTN_CROSS = "WEST"      # X  -> lob / cross
BTN_THROUGH = "NORTH"   # Y  -> through ball (UNUSED for 2 weeks per Sếp/GPT)

PHASES = ("IN_MATCH", "THROW_IN", "CORNER", "FREE_KICK", "UNKNOWN_SET_PIECE")
STATES = ("IN_MATCH", "DETECT", "PLAN", "EXECUTE", "VERIFY", "COOLDOWN")

# mini-DAgger event schema (GPT point 12): HUMAN rows are ground truth;
# bot-generated rows are diagnostic_only, never labels.
DEMO_EVENT_FIELDS = ("pre_state", "human_action", "duration_ms", "outcome",
                     "phase_label", "phase_confidence", "session_id")
DEMO_TARGET_RANGE = (30, 50)   # human events per set-piece type (initial budget)

# internal ball pick (stateless port of radar.pick_ball bands — see module docstring)
_BALL_MIN_AREA, _BALL_TINY_RGB = 8, 175
_BALL_MIN_RGB, _BALL_BRIGHT_RGB = 95, 165


@dataclass
class SetPieceConfig:
    # detection
    stable_frames: int = 3        # same candidate this many frames before PLAN
    min_signals: int = 2          # >=2 independent signals required (GPT point 6)
    touchline_eps: float = 0.06   # ball y within this of 0/1 -> on the line
    corner_x_eps: float = 0.08    # touchline + x within this of a goal line -> corner
    centre_eps: float = 0.08      # dist to (0.5,0.5) below -> kickoff, not a free kick
    goalbox_eps: float = 0.16     # x near a goal line + central y -> goal kick, not FK
    stationary_frames: int = 3    # ball history depth for the stationary signal
    stationary_eps: float = 0.01  # max positional spread that still counts as parked
    # FSM timing
    cooldown_s: float = 4.0       # refractory after VERIFY resolves/aborts
    verify_timeout_s: float = 3.0 # >3 s post-action still in piece -> notify (GPT)
    resolve_frames: int = 2       # candidate-free frames in VERIFY -> resolved
    radar_lost_notify_s: float = 2.0  # sustained loss during an episode -> notify
    unknown_dwell_s: float = 2.5  # weak/ambiguous evidence dwell -> UNKNOWN+notify
    # policy
    fk_shoot_dist: float = 0.22   # ~22 m heuristic — EXPERIMENTAL, not tuned (GPT p4)
    fk_min_geo: float = 0.8       # pitch_geometry_confidence floor for direct FK
    fk_max_angle_deg: float = 40.0  # shot cone half-angle around the goal centre
    pass_max_dist: float = 0.55   # radar-fraction max short-pass range
    box_x0: float = 0.83          # attacking-box x start (attack_dir = +1)
    box_guard_eps: float = 0.06   # opp must be further than this for a cross lane
    cross_mapping_verified: bool = False  # cross only after x-debug verification
    # safety
    hold_approve_ms: int = 2000   # holds longer than this need OWNER_APPROVAL
    tap_ms: int = 120             # default tap for pass/cross
    attack_dir: int = 0           # +1 attacks x=1 goal, -1 attacks x=0, 0 unknown


# --------------------------------------------------------------------- helpers

def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _dist(a, b):
    return math.hypot(float(a["x"]) - float(b["x"]),
                      float(a["y"]) - float(b["y"]))


def _seg_dist(p, a, b):
    """Point-to-segment distance in radar coordinates."""
    px, py = float(p["x"]), float(p["y"])
    ax, ay = float(a["x"]), float(a["y"])
    bx, by = float(b["x"]), float(b["y"])
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else _clamp(((px - ax) * dx + (py - ay) * dy) / denom, 0.0, 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _unit(dx, dy):
    n = math.hypot(dx, dy)
    return (0.0, 0.0) if n == 0 else (dx / n, dy / n)


def _in_box(b, attack_dir: int, cfg: SetPieceConfig) -> bool:
    """Blob inside the ATTACKING box region (needs a known attack direction)."""
    if attack_dir == 0:
        return False
    x, y = float(b["x"]), float(b["y"])
    in_x = x >= cfg.box_x0 if attack_dir > 0 else x <= 1.0 - cfg.box_x0
    return in_x and 0.25 <= y <= 0.75


# ----------------------------------------------------------- ShootingController

class ShootingController:
    """hold_ms -> shot_power calibration for EAST=B shots (GPT point 10).

    `calibration` maps hold milliseconds to measured power, e.g.
    {200: 0.2, 600: 0.5, 1200: 0.8, 1800: 1.0} — produced by controlled Open
    Soccer runs, NOT by the old hard-coded 0.8-1.2 s guess. Without >=2 points
    the controller is uncalibrated and refuses to pick a hold; callers must
    fall back to a pass. hold_for(dist, angle) inverts the table for the power
    the geometry demands.
    """

    def __init__(self, calibration: dict | None = None):
        pts = sorted((int(h), float(p)) for h, p in (calibration or {}).items())
        self.points = pts                       # [(hold_ms, power)] ascending
        self.calibrated = len(pts) >= 2

    def power_for(self, hold_ms: float) -> float | None:
        if not self.calibrated:
            return None
        pts = self.points
        if hold_ms <= pts[0][0]:
            return pts[0][1]
        if hold_ms >= pts[-1][0]:
            return pts[-1][1]
        for (h0, p0), (h1, p1) in zip(pts, pts[1:]):
            if h0 <= hold_ms <= h1:
                t = (hold_ms - h0) / (h1 - h0)
                return p0 + t * (p1 - p0)
        return pts[-1][1]  # pragma: no cover - bounds handled above

    def hold_for_power(self, power: float) -> int | None:
        if not self.calibrated:
            return None
        pts = self.points
        power = _clamp(power, pts[0][1], pts[-1][1])
        for (h0, p0), (h1, p1) in zip(pts, pts[1:]):
            if p0 <= power <= p1:
                t = 0.0 if p1 == p0 else (power - p0) / (p1 - p0)
                return int(round(h0 + t * (h1 - h0)))
        return pts[-1][0]

    @staticmethod
    def required_power(dist_frac: float, angle_deg: float) -> float:
        """Placeholder demand curve until Open Soccer calibration replaces it:
        further + wider needs more power. All callers go through the table."""
        return _clamp(0.30 + 1.8 * dist_frac + 0.004 * abs(angle_deg), 0.0, 1.0)

    def hold_for(self, dist_frac: float, angle_deg: float) -> int | None:
        return self.hold_for_power(self.required_power(dist_frac, angle_deg))


# ------------------------------------------------------------ AttackingPlanner

class AttackingPlanner:
    """Open-play attacking helper (P1, same module; GPT points 8-9).

    Zones along the attack direction: BUILD_UP -> MIDFIELD -> FINAL_THIRD ->
    BOX. Pass selection never sends the ball through an opponent just because
    the lane is short: a candidate is rejected when any opp blob stands within
    lane_eps of the ball->receiver segment. Wing play is only SUGGESTED as the
    PASS -> RUN -> CROSS sequence when a receiver + space + a verified cross
    mapping all hold; possession must be re-confirmed between actions by the
    caller before chaining.
    """

    ZONES = ("BUILD_UP", "MIDFIELD", "FINAL_THIRD", "BOX")
    _CUTS = (0.33, 0.66, 0.88)
    lane_eps = 0.05

    def __init__(self, cfg: SetPieceConfig | None = None,
                 shooter: ShootingController | None = None):
        self.cfg = cfg or SetPieceConfig()
        self.shooter = shooter or ShootingController()

    def _progress(self, x: float, attack_dir: int) -> float:
        return float(x) if attack_dir >= 0 else 1.0 - float(x)

    def _zone(self, progress: float) -> str:
        for cut, zone in zip(self._CUTS, self.ZONES):
            if progress < cut:
                return zone
        return self.ZONES[-1]

    def plan(self, obs: dict) -> dict:
        """One radar observation -> one attacking suggestion (advisory, no pad)."""
        ball = obs.get("ball")
        blobs = obs.get("blobs") or []
        attack_dir = int(obs.get("attack_dir", self.cfg.attack_dir))
        out = {"zone": "UNKNOWN", "action": "hold", "target": None, "aim": None,
               "lane_risk": None, "sequence": None, "hold_ms": None,
               "reason": "no_ball"}
        if not ball:
            return out
        progress = self._progress(ball["x"], attack_dir)
        zone = self._zone(progress)
        out["zone"] = zone
        own = [b for b in blobs if b.get("cls") == "own"]
        opp = [b for b in blobs if b.get("cls") == "opp"]

        best, best_score, best_risk = None, -1e9, None
        for t in own:
            gain = self._progress(t["x"], attack_dir) - progress
            if gain <= 0.02 or _dist(ball, t) > self.cfg.pass_max_dist:
                continue
            risk = min((_seg_dist(o, ball, t) for o in opp), default=9.9)
            if risk < self.lane_eps:
                continue  # lane runs through an opponent — never taken for shortness
            score = gain + 0.5 * min(risk / 0.15, 1.0) - 0.3 * _dist(ball, t)
            if score > best_score:
                best, best_score, best_risk = t, score, risk
        if best is not None:
            out.update(action="pass", target={"x": best["x"], "y": best["y"]},
                       aim=_unit(best["x"] - ball["x"], best["y"] - ball["y"]),
                       lane_risk=round(best_risk, 4), reason="safe_lane")
        else:
            out["reason"] = "no_safe_lane"

        # BOX zone: suggest a shot only when the calibration exists — never a guess.
        if zone == "BOX" and self.shooter.calibrated:
            gx = 1.0 if attack_dir >= 0 else 0.0
            d = math.hypot(gx - ball["x"], 0.5 - ball["y"])
            ang = math.degrees(math.atan2(abs(ball["y"] - 0.5), abs(gx - ball["x"]) + 1e-9))
            out.update(action="shoot", hold_ms=self.shooter.hold_for(d, ang),
                       reason="box_shot")

        # wing play: advisory sequence only, gated on verified mapping + receiver.
        wide = abs(ball["y"] - 0.5) > 0.35
        box_receiver = any(_in_box(b, attack_dir, self.cfg) for b in own)
        if wide and box_receiver and self.cfg.cross_mapping_verified:
            out["sequence"] = ["PASS", "RUN", "CROSS"]
        return out


# ------------------------------------------------------------ SetPieceController

class SetPieceController:
    """FSM DETECT -> PLAN -> EXECUTE -> VERIFY -> COOLDOWN over radar+UI evidence.

    step(obs, now_s) -> decision dict. Everything the caller must honour lives
    in that dict: buttons/hold_ms/aim for the pad, plus the exported safety
    fields phase_confidence, phase_source, phase_timeout, action_already_fired
    and the flags block. The controller owns NO side effects: a caller that
    ignores flags and presses anyway is violating the contract.
    """

    def __init__(self, cfg: SetPieceConfig | None = None,
                 shooter: ShootingController | None = None):
        self.cfg = cfg or SetPieceConfig()
        self.shooter = shooter or ShootingController()
        self.reset()

    def reset(self) -> None:
        self.state = "IN_MATCH"
        self._ball_hist = deque(maxlen=self.cfg.stationary_frames)
        self._cand = None            # phase candidate being stabilised
        self._cand_n = 0             # consecutive frames for _cand
        self._cand_src = []
        self._cand_conf = 0.0
        self._ambig_since = None     # first frame with >=2 accepted candidates
        self._weak_since = None      # first frame with exactly-1-signal evidence
        self._plan = None            # armed action waiting in EXECUTE
        self._fired = False          # action_already_fired export
        self._fired_t = None
        self._timeout = False        # phase_timeout export
        self._notified = False       # an owner notification was emitted
        self._resolved_n = 0
        self._loss_since = None      # radar loss started (during an episode)
        self._cooldown_end = -1e9
        self._phase_t0 = None        # phase_duration_ms clock
        self._unknown = False        # UNKNOWN_SET_PIECE latched until evidence clears

    # ------------------------------------------------------------------ step

    def step(self, obs: dict, now_s: float) -> dict:
        """One gated frame -> one decision. `state` reports the FSM state that
        handled THIS frame (transitions apply to the next call)."""
        obs = obs or {}
        ok = bool(obs.get("ok")) and obs.get("pitch_gate", True)
        ui = obs.get("ui") or {}
        attack_dir = int(obs.get("attack_dir", self.cfg.attack_dir) or 0)
        sig = self._signals(obs) if ok else None

        handler = {"IN_MATCH": self._st_in_match, "DETECT": self._st_detect,
                   "PLAN": self._st_plan, "EXECUTE": self._st_execute,
                   "VERIFY": self._st_verify, "COOLDOWN": self._st_cooldown}[self.state]
        return handler(sig, ui, attack_dir, ok, now_s)

    # ------------------------------------------------------------- state body

    def _st_in_match(self, sig, ui, adir, ok, now_s):
        if not ok:
            return self._dec("none", "radar_lost", now_s, radar_lost=True)
        cand, src, conf, ambig, weak = self._evaluate(sig, ui)
        self._watch_unknown(ambig, weak, now_s)
        if cand:
            self._arm_candidate(cand, src, conf, now_s)
            dec = self._dec("none", "candidate", now_s, phase=cand,
                            phase_conf=conf, phase_source=src)
            self.state = "DETECT"
            return dec
        return self._dec("none", "in_play", now_s)

    def _st_detect(self, sig, ui, adir, ok, now_s):
        if not ok:
            self._loss_since = self._loss_since or now_s
            return self._dec("none", "radar_lost", now_s, radar_lost=True)
        self._loss_since = None
        cand, src, conf, ambig, weak = self._evaluate(sig, ui)
        self._watch_unknown(ambig, weak, now_s)
        if ambig:
            self._cand, self._cand_n = None, 0      # conflicting evidence: restart
        elif cand is not None and cand == self._cand:
            self._cand_n += 1
        elif cand is not None:
            self._arm_candidate(cand, src, conf, now_s)
        else:
            self._cand, self._cand_n = None, 0
        if self._cand is not None and self._cand_n >= self.cfg.stable_frames:
            dec = self._dec("none", "phase_confirmed", now_s, phase=self._cand)
            self.state = "PLAN"
            return dec
        ph = self._cand or ("UNKNOWN_SET_PIECE" if self._unknown else "IN_MATCH")
        return self._dec("none", "stabilising" if self._cand else "watching",
                         now_s, phase=ph)

    def _st_plan(self, sig, ui, adir, ok, now_s):
        if not ok:
            self._loss_since = self._loss_since or now_s
            return self._dec("none", "radar_lost", now_s, phase=self._cand,
                             radar_lost=True)
        self._loss_since = None
        self._plan = self._plan_phase(sig, ui, adir)
        dec = self._dec("none", f"armed:{self._plan['action']}", now_s,
                        phase=self._cand, plan=self._plan)
        self.state = "EXECUTE"
        return dec

    def _st_execute(self, sig, ui, adir, ok, now_s):
        if not ok:
            self._loss_since = self._loss_since or now_s
            dec = self._dec("park", "radar_lost", now_s, phase=self._cand,
                            radar_lost=True)
            self.state = "VERIFY"                    # park; verify handles the loss
            return dec
        self._loss_since = None
        plan = self._plan or {"action": "park", "buttons": [], "hold_ms": 0,
                              "aim": None, "reason": "no_plan"}
        if plan["hold_ms"] > self.cfg.hold_approve_ms:
            # >2 s holds are gated on first-time OWNER_APPROVAL — never pressed.
            dec = self._dec("none", "hold_needs_approval", now_s, phase=self._cand,
                            approval=True, plan=plan)
            self._to_cooldown(now_s)
            return dec
        flags = {"uncalibrated_shot": bool(plan.get("uncalibrated_shot"))}
        dec = self._dec(plan["action"], plan.get("reason", "planned"), now_s,
                        buttons=plan["buttons"], hold_ms=plan["hold_ms"],
                        aim=plan["aim"], phase=self._cand, plan=plan,
                        extra_flags=flags)
        self._fired, self._fired_t = True, now_s
        self.state = "VERIFY"
        return dec

    def _st_verify(self, sig, ui, adir, ok, now_s):
        if not ok:
            self._loss_since = self._loss_since or now_s
            if now_s - self._loss_since > self.cfg.radar_lost_notify_s:
                self._notified = True               # sustained loss mid-episode
            if (self._fired_t is not None
                    and now_s - self._fired_t > self.cfg.verify_timeout_s):
                self._timeout = True
                self._notified = True
                dec = self._dec("park", "radar_lost", now_s, phase=self._cand,
                                radar_lost=True)
                self._to_cooldown(now_s)
                return dec
            return self._dec("park", "radar_lost", now_s, phase=self._cand,
                             radar_lost=True)
        self._loss_since = None
        cand, _s, _c, ambig, _w = self._evaluate(sig, ui)
        self._resolved_n = 0 if (cand or ambig) else self._resolved_n + 1
        if self._resolved_n >= self.cfg.resolve_frames:
            dec = self._dec("none", "resolved", now_s, phase=self._cand)
            self._to_cooldown(now_s)
            return dec
        if self._fired_t is not None and now_s - self._fired_t > self.cfg.verify_timeout_s:
            self._timeout = True
            self._notified = True                   # >3 s, piece still set: notify once
            dec = self._dec("none", "phase_timeout", now_s, phase=self._cand)
            self._to_cooldown(now_s)
            return dec
        return self._dec("none", "verifying", now_s, phase=self._cand)

    def _st_cooldown(self, sig, ui, adir, ok, now_s):
        if now_s >= self._cooldown_end:
            dec = self._dec("none", "cooldown_done", now_s)
            keep = self._ball_hist                       # evidence, not FSM state
            self.reset()
            self._ball_hist = keep
            return dec
        return self._dec("none", "cooldown", now_s,
                         phase=self._cand or "IN_MATCH")

    def _to_cooldown(self, now_s):
        self.state = "COOLDOWN"
        self._cooldown_end = now_s + self.cfg.cooldown_s
        self._resolved_n = 0

    # -------------------------------------------------------------- detection

    def _signals(self, obs: dict) -> dict:
        """Radar-derived signals — the extension the ticket scopes to THIS module."""
        blobs = obs.get("blobs") or []
        ball = obs.get("ball") or self._derive_ball(blobs)
        own = [b for b in blobs if b.get("cls") == "own"]
        opp = [b for b in blobs if b.get("cls") == "opp"]
        if ball is not None:
            self._ball_hist.append((float(ball["x"]), float(ball["y"])))
        stationary = (ball is not None and len(self._ball_hist) >= self.cfg.stationary_frames
                      and self._spread() <= self.cfg.stationary_eps)
        geo = (0.5 + 0.2 * (len(own) >= 5) + 0.15 * (len(opp) >= 3)
               + 0.15 * (ball is not None))
        sig = {"ball": ball, "own": own, "opp": opp, "geo": round(geo, 3),
               "stationary": stationary, "touchline": False, "near_corner": False,
               "open_field": False}
        if ball is None:
            return sig
        x, y = float(ball["x"]), float(ball["y"])
        edge = y <= self.cfg.touchline_eps or y >= 1.0 - self.cfg.touchline_eps
        corner_x = x <= self.cfg.corner_x_eps or x >= 1.0 - self.cfg.corner_x_eps
        sig["near_corner"] = edge and corner_x
        sig["touchline"] = edge and not corner_x    # corner zone outranks throw-in
        central = abs(y - 0.5) <= 0.2
        in_box = (x <= self.cfg.goalbox_eps or x >= 1.0 - self.cfg.goalbox_eps) and central
        at_spot = math.hypot(x - 0.5, y - 0.5) <= self.cfg.centre_eps
        sig["open_field"] = not edge and not in_box and not at_spot
        return sig

    def _spread(self) -> float:
        pts = list(self._ball_hist)
        if len(pts) < 2:
            return 0.0
        x0, y0 = pts[0]
        return max(math.hypot(x - x0, y - y0) for x, y in pts[1:])

    def _derive_ball(self, blobs):
        """Stateless ball pick for callers without one (radar.jsonl has none).

        Deliberately NOT radar.BallPicker: that tracker rejects positions frozen
        >=3 frames — exactly what a parked set-piece ball looks like. This port
        keeps only the per-frame bands: own-class blobs, area>=8 or saturated
        white, then bright tier first + smallest area.
        """
        light = [b for b in blobs if b.get("cls") == "own"]
        pool = [b for b in light
                if min(b.get("r", 0), b.get("g", 0), b.get("b", 0)) >= _BALL_MIN_RGB
                and (b.get("area", 0) >= _BALL_MIN_AREA
                     or min(b.get("r", 0), b.get("g", 0), b.get("b", 0)) >= _BALL_TINY_RGB)]
        if len(light) < 4 or not pool:
            return None
        bright = [b for b in pool
                  if min(b["r"], b["g"], b["b"]) >= _BALL_BRIGHT_RGB]
        tier = bright or pool
        pick = min(tier, key=lambda b: (b.get("area", 99), b["x"], b["y"]))
        return {"x": pick["x"], "y": pick["y"]}

    def _evaluate(self, sig, ui):
        """-> (candidate, sources, confidence, ambiguous, weak_evidence).

        Each phase needs >= cfg.min_signals independent signals. radar signals
        and UI cues are independent families; camera_sweep is supporting only.
        >1 accepted candidate = ambiguous -> fail closed to UNKNOWN.
        """
        votes = {
            "THROW_IN": [("radar:touchline", sig["touchline"]),
                         ("radar:stationary", sig["stationary"]),
                         ("ui:throw_in", bool(ui.get("throw_in")))],
            "CORNER": [("radar:near_corner", sig["near_corner"]),
                       ("radar:stationary", sig["stationary"]),
                       ("ui:corner", bool(ui.get("corner")))],
            "FREE_KICK": [("radar:stationary", sig["stationary"]),
                          ("radar:open_field", sig["open_field"]),
                          ("ui:free_kick", bool(ui.get("free_kick")))],
        }
        hits = {p: [n for n, on in v if on] for p, v in votes.items()}
        accepted = {p: s for p, s in hits.items() if len(s) >= self.cfg.min_signals}
        weak = bool(not accepted and any(len(s) == 1 for s in hits.values()))
        if len(accepted) > 1:
            return None, [], 0.0, True, weak          # contradictory evidence
        if accepted:
            p, s = next(iter(accepted.items()))
            return p, s, round(len(s) / 3.0, 2), False, weak
        return None, [], 0.0, False, weak

    def _arm_candidate(self, cand, src, conf, now_s):
        if cand != self._cand:
            self._cand, self._cand_n = cand, 1
            self._phase_t0 = now_s
        else:
            self._cand_n += 1
        self._cand_src, self._cand_conf = list(src), conf

    def _watch_unknown(self, ambig, weak, now_s):
        """Weak single-signal or ambiguous evidence that dwells -> UNKNOWN_SET_PIECE
        + one owner notification. Clears when the evidence clears."""
        if ambig:
            self._ambig_since = self._ambig_since or now_s
        else:
            self._ambig_since = None
        if weak and not ambig:
            self._weak_since = self._weak_since or now_s
        elif not weak:
            self._weak_since = None
        dwell = [t for t in (self._ambig_since, self._weak_since) if t is not None]
        if dwell and now_s - min(dwell) > self.cfg.unknown_dwell_s:
            self._unknown = True
            self._notified = True
        if not weak and not ambig:
            self._unknown = False
            if not self._fired:
                self._notified = False

    # ----------------------------------------------------------------- policy

    def _plan_phase(self, sig, ui, adir) -> dict:
        ball = sig["ball"] or {"x": 0.5, "y": 0.5}
        if self._cand == "THROW_IN":
            return self._plan_throw_in(sig, ball)
        if self._cand == "CORNER":
            return self._plan_corner(sig, ball, adir)
        if self._cand == "FREE_KICK":
            return self._plan_free_kick(sig, ball, adir)
        return {"action": "park", "buttons": [], "hold_ms": 0, "aim": None,
                "reason": "unknown_phase"}

    def _pick_teammate(self, sig, ball, inward_w, clear_w, dist_w):
        """Score own blobs: inwardness + opponent clearance - pass distance."""
        best, best_score = None, -1e9
        for t in sig["own"]:
            d = _dist(ball, t)
            if d < 0.02 or d > self.cfg.pass_max_dist:
                continue  # the thrower/kicker itself, or out of short-pass range
            oppd = min((_dist(o, t) for o in sig["opp"]), default=9.9)
            inward = 1.0 - abs(float(t["y"]) - 0.5) * 2.0
            score = (inward_w * inward + clear_w * min(oppd / 0.15, 1.0)
                     - dist_w * d)
            if score > best_score:
                best, best_score = t, score
        return best

    def _short_pass(self, sig, ball, reason, inward_w=0.5, clear_w=0.4, dist_w=0.3):
        tgt = self._pick_teammate(sig, ball, inward_w, clear_w, dist_w)
        if tgt is None:
            return {"action": "park", "buttons": [], "hold_ms": 0, "aim": None,
                    "reason": "no_receiver"}
        return {"action": "short_pass", "buttons": [BTN_PASS],
                "hold_ms": self.cfg.tap_ms,
                "aim": _unit(tgt["x"] - ball["x"], tgt["y"] - ball["y"]),
                "target": {"x": tgt["x"], "y": tgt["y"]}, "reason": reason}

    def _plan_throw_in(self, sig, ball):
        # GPT p2: teammate toward the centre, short distance, least pressing.
        # SOUTH only — no hard-coded long throw (NORTH hold) for the first 2 weeks.
        return self._short_pass(sig, ball, "throw_in_short")

    def _plan_corner(self, sig, ball, adir):
        # GPT p3: default short corner. Cross into the box ONLY with a receiver,
        # space, and a verified cross mapping. No fixed 2-4 s trigger, ever.
        if adir != 0:
            attacking = ball["x"] >= 0.5 if adir > 0 else ball["x"] < 0.5
            if not attacking:
                return {"action": "park", "buttons": [], "hold_ms": 0, "aim": None,
                        "reason": "defensive_corner_not_ours"}
        if self.cfg.cross_mapping_verified and adir != 0:
            for t in sig["own"]:
                if not _in_box(t, adir, self.cfg):
                    continue
                guard = min((_dist(o, t) for o in sig["opp"]), default=9.9)
                if guard >= self.cfg.box_guard_eps:
                    return {"action": "cross", "buttons": [BTN_CROSS],
                            "hold_ms": self.cfg.tap_ms,
                            "aim": _unit(t["x"] - ball["x"], t["y"] - ball["y"]),
                            "target": {"x": t["x"], "y": t["y"]},
                            "reason": "corner_cross_verified"}
        return self._short_pass(sig, ball, "corner_short",
                                inward_w=0.1, clear_w=0.5, dist_w=0.4)

    def _plan_free_kick(self, sig, ball, adir):
        # GPT p4: <22 m -> direct shot ONLY when goal + angle + ball are all
        # verified (attack direction known, geometry confidence high, calibrated
        # shooter). Otherwise short pass. 22 m is a heuristic, not tuned.
        if adir == 0 or sig["ball"] is None:
            return self._short_pass(sig, ball, "fk_short_no_direction")
        gx = 1.0 if adir > 0 else 0.0
        d = math.hypot(gx - float(ball["x"]), 0.5 - float(ball["y"]))
        ang = math.degrees(math.atan2(abs(ball["y"] - 0.5), abs(gx - ball["x"]) + 1e-9))
        verified = (d <= self.cfg.fk_shoot_dist
                    and sig["geo"] >= self.cfg.fk_min_geo
                    and ang <= self.cfg.fk_max_angle_deg)
        if verified and self.shooter.calibrated:
            return {"action": "shoot", "buttons": [BTN_SHOOT],
                    "hold_ms": self.shooter.hold_for(d, ang),
                    "aim": _unit(gx - ball["x"], 0.5 - ball["y"]),
                    "reason": "fk_direct", "dist": round(d, 3), "angle": round(ang, 1)}
        plan = self._short_pass(sig, ball, "fk_short_unverified")
        plan["uncalibrated_shot"] = verified and not self.shooter.calibrated
        return plan

    # ---------------------------------------------------------------- decision

    def _dec(self, action, reason, now_s, buttons=(), hold_ms=0, aim=None,
             phase=None, phase_conf=None, phase_source=None, approval=False,
             radar_lost=False, plan=None, extra_flags=None):
        """Build the exported decision dict from live FSM attributes.

        `state` = the state that handled this frame; handlers mutate self.state
        AFTER calling this so transitions apply to the next call.
        """
        ph = phase if phase is not None else (
            "UNKNOWN_SET_PIECE" if self._unknown else "IN_MATCH")
        conf = phase_conf if phase_conf is not None else (
            self._cand_conf if self._cand else 0.0)
        src = (list(phase_source) if phase_source is not None
               else (list(self._cand_src) if self._cand else []))
        dur_ms = (int(round((now_s - self._phase_t0) * 1000))
                  if self._phase_t0 is not None else 0)
        flags = {"owner_notification": bool(self._notified),
                 "owner_approval_required": bool(approval),
                 "radar_lost": bool(radar_lost),
                 "uncalibrated_shot": False}
        flags.update(extra_flags or {})
        return {"state": self.state, "phase": ph, "action": action,
                "buttons": list(buttons), "hold_ms": int(hold_ms), "aim": aim,
                "reason": reason, "phase_confidence": conf, "phase_source": src,
                "phase_timeout": bool(self._timeout),
                "action_already_fired": bool(self._fired),
                "flags": flags,
                "detail": {"candidate": self._cand, "plan": plan,
                           "phase_duration_ms": dur_ms}}


# ------------------------------------------------------------ mini-DAgger rows

def demo_event_row(pre_state, human_action, duration_ms, outcome, phase_label,
                   phase_confidence, session_id, source="human"):
    """One human demonstration / correction event (GPT point 12).

    Human rows are ground truth; rows with source="bot" are diagnostic_only and
    must never enter BC/DAgger labels. Target budget: 30-50 human events per
    set-piece type, successes AND failures.
    """
    if phase_label not in PHASES:
        raise ValueError(f"phase_label must be one of {PHASES}")
    if duration_ms < 0:
        raise ValueError("duration_ms must be >= 0")
    human = source == "human"
    return {"schema_version": 1, "source": source,
            "ground_truth": human, "diagnostic_only": not human,
            "pre_state": pre_state, "human_action": list(human_action),
            "duration_ms": int(duration_ms), "outcome": outcome,
            "phase_label": phase_label, "phase_confidence": float(phase_confidence),
            "session_id": session_id}


# ------------------------------------------------------------- synthetic demo

def _demo_blobs():
    return [{"cls": "own", "x": .45, "y": .40, "area": 12, "r": 150, "g": 160, "b": 140},
            {"cls": "own", "x": .52, "y": .10, "area": 12, "r": 150, "g": 160, "b": 140},
            {"cls": "own", "x": .20, "y": .30, "area": 12, "r": 150, "g": 160, "b": 140},
            {"cls": "own", "x": .20, "y": .50, "area": 12, "r": 150, "g": 160, "b": 140},
            {"cls": "own", "x": .20, "y": .70, "area": 12, "r": 150, "g": 160, "b": 140},
            {"cls": "opp", "x": .30, "y": .50, "area": 12, "r": 165, "g": 17, "b": 28},
            {"cls": "opp", "x": .65, "y": .40, "area": 12, "r": 165, "g": 17, "b": 28},
            {"cls": "opp", "x": .70, "y": .60, "area": 12, "r": 165, "g": 17, "b": 28}]


def run_demo() -> list[str]:
    """Scripted synthetic walk-through — dry-run only, no pad, no game."""
    lines = []
    scenes = [
        ("THROW_IN", {"ok": True, "blobs": _demo_blobs(), "ball": {"x": .5, "y": .02},
                      "ui": {"throw_in": True}, "attack_dir": 1}, 8),
        ("CORNER(short)", {"ok": True, "blobs": _demo_blobs() + [
            {"cls": "own", "x": .90, "y": .10, "area": 12, "r": 150, "g": 160, "b": 140}],
            "ball": {"x": .97, "y": .03}, "ui": {"corner": True}, "attack_dir": 1}, 8),
        ("FREE_KICK(<22m,verified)", {
            "ok": True, "blobs": _demo_blobs(), "ball": {"x": .82, "y": .45},
            "ui": {"free_kick": True}, "attack_dir": 1}, 8),
        ("AMBIGUOUS(ui conflict)", {
            "ok": True, "blobs": _demo_blobs(), "ball": {"x": .97, "y": .03},
            "ui": {"corner": True, "throw_in": True}, "attack_dir": 1}, 30),
    ]
    shooter = ShootingController({200: 0.2, 600: 0.5, 1200: 0.8, 1800: 1.0})
    for name, o, n in scenes:
        ctl = SetPieceController(shooter=shooter)
        lines.append(f"=== {name} ===")
        for i in range(n):
            d = ctl.step(o, i * 0.1)
            extra = (f" buttons={d['buttons']} hold={d['hold_ms']}"
                     f" aim={d['aim']}" if d["buttons"] else "")
            flag = (" flags=" + ",".join(k for k, v in d["flags"].items() if v)
                    if any(d["flags"].values()) else "")
            lines.append(f" t={i * 0.1:4.1f} {d['state']:8s} phase={d['phase']:17s} "
                         f"action={d['action']:10s} reason={d['reason']}{extra}{flag}")
        lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="T-113 set-piece rule layer (synthetic dry-run only)")
    ap.add_argument("--demo", action="store_true",
                    help="walk scripted radar/UI scenarios through the FSM; no real input")
    args = ap.parse_args()
    for line in run_demo():
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
