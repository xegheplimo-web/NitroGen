"""Rule-overlay arbiter (tasks T-122 + T-125) — one command source per gated tick.

Four command sources, fail-closed. Buttons channel: setpiece > defense > bc.
lstick channel (T-125 hybrid): setpiece > defense > movement > bc — the two
channels are arbitrated together so the pad can take BC buttons and the
movement stick in the SAME tick (the hybrid contract):

  1. SetPieceController  (highest — but ONLY while its FSM reports a state in
     ENGAGED_STATES: DETECT / PLAN / EXECUTE. IN_MATCH / VERIFY / COOLDOWN fall
     through. An engaged FSM owns the tick even when its decision carries no
     buttons — during our set piece the policy must not mash through the
     detection/planning frames.)
  2. DefenseController   (LB player-switch + anti-stuck escape when the radar
     marker sits far from the ball.)
  3. MovementController  (T-125: radar-driven lstick. Never produces buttons;
     only owns the lstick channel when no overlay source owns the tick.)
  4. BC policy           (fallback — buttons always, and the stick whenever
     movement returns idle: "bc_stick_fallback".)

Hard rules (all per-tick, all data-explicit in the emitted row):
  - exactly ONE button source per tick; when the overlay wins, the pad gets
    the overlay's buttons and nothing else — buttons, triggers and stick are
    all neutral except what the overlay asked.
  - exactly ONE lstick owner per tick ("lstick_src"): an overlay-owned tick
    drives the stick neutral; otherwise a non-idle movement decision owns it;
    otherwise BC's own stick is used verbatim ("bc_stick_fallback"; without a
    movement controller, "movement_off").
  - the overlay never issues a button the policy is currently holding, unless
    its own FSM requires it: a set-piece EXECUTE plan's buttons are required
    (pressing an already-held button is a physical no-op); a defense LB tap
    while the policy holds LB is suppressed instead ("lb_held").
  - no overlay action when radar/extractor data is missing (no state / ok=False)
    or stale (age unknown or > radar_max_age_ms = 250 ms) -> BC only. The
    controllers still observe the tick — sanitized as ok=False — so their
    radar-loss logic stays honest, but their output is discarded.
  - rate caps: <= max_actions (2) overlay actuations inside any action_window_s
    (1 s) sliding window — an action exactly window_s old still counts — and
    <= 1 LB tap per lb_min_gap_s (0.6 s). Caps bind identically in shadow mode:
    logged would-be decisions see the same budget active mode would see.
  - every tick's arbitration is returned as a plain dict the caller appends to
    radar.jsonl: {"type":"overlay","t_ms","src","reason","action","lstick",
    "lstick_src","lstick_reason","lstick_applied","movement",...} — see
    RuleOverlay.step for the full schema.

Pure stdlib on purpose (same contract as defense_controller / setpiece_controller):
no cv2/numpy/torch, no clock, no file I/O — the caller feeds wall-clock seconds,
the BC button set, the radar row and its age. That keeps the arbiter unit-testable
and golden-replayable.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

SRC_BC = "bc"
SRC_DEFENSE = "overlay:defense"
SRC_SETPIECE = "overlay:setpiece"
SRC_MOVEMENT = "overlay:movement"

SWITCH_BUTTON = "LEFT_SHOULDER"
ENGAGED_STATES = ("DETECT", "PLAN", "EXECUTE")


@dataclass
class OverlayConfig:
    """Every tunable the arbiter itself owns (controller internals stay in their
    own configs). Defaults are the T-122 card's constants."""
    mode: str = "active"                    # "active" drives the pad; "shadow" logs only
    movement_mode: str = "off"              # "off"|"shadow"|"active" — lstick lane (T-125)
    radar_max_age_ms: float = 250.0         # older / unknown -> BC only (fail-closed)
    max_actions: int = 2                    # overlay actuations allowed per window
    action_window_s: float = 1.0            # sliding window for max_actions
    lb_min_gap_s: float = 0.6               # min spacing between two LB taps
    engaged_states: tuple = ENGAGED_STATES  # set-piece states that may own a tick


def resolve_overlay_mode(rule_overlay: str, defense_controller: bool):
    """CLI mapping for play_bc_pad flags -> (mode, setpiece_enabled).

    --defense-controller alone keeps working by mapping to active mode with the
    defense controller only — the legacy single-overlay behaviour, now routed
    through the arbiter. An explicit --rule-overlay value always wins.
    """
    if rule_overlay == "off" and defense_controller:
        return "active", False
    return rule_overlay, rule_overlay != "off"


class RuleOverlay:
    """Per-tick arbiter. Controllers are injected (either may be None); the only
    state the arbiter keeps is the actuation bookkeeping for the two rate caps.
    """

    def __init__(self, defense=None, setpiece=None, movement=None,
                 cfg: OverlayConfig | None = None):
        self.defense = defense
        self.setpiece = setpiece
        self.movement = movement
        self.cfg = cfg or OverlayConfig()
        self._actions: deque = deque()   # actuation times inside the sliding window
        self._last_lb = float("-inf")    # last LB tap (ours) for the 600 ms gap

    # ------------------------------------------------------------------ step

    def step(self, now_s, *, bc_buttons=(), bc_held=(), bc_lstick=(0.0, 0.0),
             radar_state=None, radar_age_ms=None, press_history=(), ui=None,
             attack_dir=0, pitch_gate=True, ours=None) -> dict:
        """Arbitrate one gated frame.

        now_s          wall-clock seconds for this tick (injected — never read)
        bc_buttons     button tokens the BC policy wants this tick (incl. held)
        bc_held        subset of bc_buttons that is on only via min-hold
        bc_lstick      (lx, ly) the BC policy wants this tick — the explicit
                       "bc_stick_fallback" value when movement idles
        radar_state    radar.extract() dict (or a replayed equivalent); None = missing
        radar_age_ms   age of that radar state; None = unknown = stale
        press_history  [(t, frozenset(buttons))] actually sent, incl. this tick's
        ui/attack_dir/pitch_gate/ours  forwarded into the set-piece observation

        Returns the arbitration row (see module docstring) — the caller decides
        whether to also actuate it (PlayCore reads "applied" + "buttons" +
        "lstick"/"lstick_applied").
        """
        cfg = self.cfg
        ok = bool(radar_state and radar_state.get("ok"))
        age = radar_age_ms
        stale = (not ok) or age is None or not (0.0 <= age <= cfg.radar_max_age_ms)
        blobs = list(radar_state.get("blobs") or []) if ok and not stale else []
        ball = radar_state.get("ball") if ok and not stale else None
        own = list(radar_state.get("own") or []) if ok and not stale else []
        opp = list(radar_state.get("opp") or []) if ok and not stale else []

        # Feed every controller each tick. Stale/missing radar is sanitized to
        # "no data" — the set-piece FSM sees ok=False (its radar-loss path) and
        # the defense/movement controllers see an empty pitch, never stale
        # geometry. age is forwarded verbatim: the movement controller keeps
        # its own stale_ms gate so a stale tick still idles honestly.
        sp_dec = df_dec = mv_dec = None
        if self.setpiece is not None:
            obs = {"ok": ok and not stale, "blobs": blobs, "ball": ball,
                   "ui": dict(ui or {}), "attack_dir": int(attack_dir or 0),
                   "pitch_gate": bool(pitch_gate), "ours": ours}
            sp_dec = self.setpiece.step(obs, now_s)
        if self.defense is not None:
            df_dec = self.defense.decide(blobs, press_history, now_s,
                                         bool(pitch_gate), ball=ball)
        if self.movement is not None:
            markers = [b for b in blobs if b.get("cls") == "marker"]
            mv_dec = self.movement.decide(ball=ball, own=own, opp=opp,
                                          marker=markers, age_ms=age,
                                          gate_on_pitch=bool(pitch_gate))

        def out(src, action, reason, buttons=(), hold_ms=0, applied=False,
                suppressed=None):
            # lstick channel (T-125): exactly one owner per tick. An overlay-
            # owned tick drives the stick neutral; a non-idle movement decision
            # owns it next; otherwise BC's own stick (explicit fallback).
            if src in (SRC_SETPIECE, SRC_DEFENSE):
                ls, lsrc, lreason = (0.0, 0.0), src, "owned_tick"
            elif mv_dec is not None and mv_dec.get("mode") != "idle":
                ls = tuple(mv_dec.get("lstick") or (0.0, 0.0))
                lsrc, lreason = SRC_MOVEMENT, mv_dec.get("reason", "steer")
            else:
                ls, lsrc = tuple(bc_lstick or (0.0, 0.0)), SRC_BC
                lreason = ("bc_stick_fallback" if self.movement is not None
                           else "movement_off")
            l_applied = bool(applied) or (lsrc == SRC_MOVEMENT
                                        and cfg.movement_mode == "active")
            return {"type": "overlay", "t_ms": int(round(now_s * 1000)),
                    "mode": cfg.mode, "src": src, "action": action,
                    "reason": reason, "buttons": list(buttons),
                    "hold_ms": int(hold_ms), "applied": bool(applied),
                    "stale": bool(stale), "age_ms": age,
                    "bc": {"buttons": list(bc_buttons), "held": list(bc_held)},
                    "suppressed": suppressed,
                    "lstick": [round(float(ls[0]), 4), round(float(ls[1]), 4)],
                    "lstick_src": lsrc, "lstick_reason": lreason,
                    "lstick_applied": bool(l_applied), "movement": mv_dec,
                    "defense": df_dec, "setpiece": sp_dec}

        active = cfg.mode == "active"

        if stale:
            return out(SRC_BC, "bc", "radar_missing" if not ok else "radar_stale")

        engaged = sp_dec is not None and sp_dec.get("state") in cfg.engaged_states
        if engaged:
            btns = list(sp_dec.get("buttons") or [])
            if not btns:
                # FSM engaged but asks for no buttons this tick — it still owns
                # the tick (park/stabilising); the policy stays off the ball.
                return out(SRC_SETPIECE, sp_dec.get("action", "none"),
                           sp_dec.get("reason", "engaged"), applied=active)
            cap = self._cap_check(now_s, SWITCH_BUTTON in btns)
            if cap is None:
                self._record(now_s, btns)
                return out(SRC_SETPIECE, sp_dec.get("action", "none"),
                           sp_dec.get("reason", "planned"), buttons=btns,
                           hold_ms=sp_dec.get("hold_ms", 0), applied=active)
            return out(SRC_BC, "bc", cap,
                       suppressed={"src": SRC_SETPIECE,
                                   "action": sp_dec.get("action", "none"),
                                   "buttons": btns,
                                   "reason": sp_dec.get("reason", "planned")})

        if df_dec is not None and df_dec.get("action") == "switch":
            bc_set = set(bc_buttons) | set(bc_held)
            if SWITCH_BUTTON in bc_set:
                # policy already holds LB — re-tapping is a no-op; keep BC's tick.
                return out(SRC_BC, "bc", "lb_held",
                           suppressed={"src": SRC_DEFENSE, "action": "switch",
                                       "buttons": [SWITCH_BUTTON],
                                       "reason": df_dec.get("reason", "switch")})
            cap = self._cap_check(now_s, True)
            if cap is not None:
                return out(SRC_BC, "bc", cap,
                           suppressed={"src": SRC_DEFENSE, "action": "switch",
                                       "buttons": [SWITCH_BUTTON],
                                       "reason": df_dec.get("reason", "switch")})
            self._record(now_s, [SWITCH_BUTTON])
            return out(SRC_DEFENSE, "switch", df_dec.get("reason", "switch"),
                       buttons=[SWITCH_BUTTON], applied=active)

        return out(SRC_BC, "bc", "idle")

    # ------------------------------------------------------------- rate caps

    def _cap_check(self, now_s: float, has_lb: bool) -> str | None:
        """None = allowed; else the reason the actuation is suppressed."""
        cfg = self.cfg
        cutoff = now_s - cfg.action_window_s
        while self._actions and self._actions[0] < cutoff:
            self._actions.popleft()
        if len(self._actions) >= cfg.max_actions:
            return "rate_cap"
        if has_lb and now_s - self._last_lb < cfg.lb_min_gap_s:
            return "lb_gap"
        return None

    def _record(self, now_s: float, buttons) -> None:
        """Consume rate budget — in shadow mode too, so logged decisions match
        what active mode would have decided on the same stream."""
        self._actions.append(now_s)
        if SWITCH_BUTTON in buttons:
            self._last_lb = now_s
