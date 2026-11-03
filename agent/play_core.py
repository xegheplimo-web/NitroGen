"""Functional core of play_bc_pad — pure state -> pad-command decision logic (FC-P0).

The shell (agent/play_bc_pad.py) owns every side effect: DXGI capture, the policy
network, the ViGEm pad object, the phase skipper and all log files. This module
owns everything between "model outputs + radar state" and "pad command" — the
code that used to live inline in main():

  probs + thresholds -> raw_on          (independent per-action sigmoid cuts)
  raw_on + hold state -> pressed/held   (--btn-min-hold: a fired button keeps its
                                        slot for N frames; BCE cannot express
                                        "hold A for ~150 ms")
  raw stick + EMA + deadzone -> lx, ly  (--stick-ema, --stick-threshold)
  pressed + radar + timing -> DC overlay (DefenseController may append
                                        LEFT_SHOULDER and arm its hold)

Purity rules (enforced by agent/play_core_test.py): no I/O imports — no cv2,
torch, vgamepad, win32, dxcam, os/sys, time or file access. The wall clock is an
argument (now_s); the DefenseController is injected; the radar row is a plain
dict. That is what makes the whole pipeline golden-replayable from a record
directory (agent/golden_replay.py).

Per-frame interface:

    core = PlayCore(CoreConfig(thresh=..., btn_min_hold=2, ...), dc=dc_or_None)
    cmd = core.step(probs, lx_raw, ly_raw, now_s, radar_state=rr_or_None)
    core.reset()          # input paused (unfocused / occluded / off-pitch)

`radar_state` is the dict radar.extract() returns; ok=False rows (or None) feed
empty blobs/ball to the controller exactly like the live loop did.

Button source (T-130): `probs` is source-agnostic — the per-frame jit policy
and the windowed GRU both emit a (21,) sigmoid vector + 2 stick axes, so the
decision path is byte-identical either way. The one difference a sequence
source adds is a temporal window with the same lifecycle as hold/EMA, so
PlayCore holds an optional `button_source` handle purely to propagate reset():
`button_source=None` (per-frame) keeps the path byte-identical; a source like
agent/gru_live.GruLivePolicy gets its reset() invoked from every core.reset()
call — a pause drops the GRU's row window exactly like it drops the EMA.
"""

from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass, field

from nitrogen.shared import BUTTON_ACTION_TOKENS  # pure: a list of token names

# The six tokens the pad can take (TOKEN_TO_BUTTON in play_bc_pad maps these to
# vgamepad enums — the enums live in the shell, the names live here). START,
# BACK, GUIDE, dpad and thumb clicks stay unmapped on purpose: a stray START
# opens the pause menu mid-match.
PAD_TOKENS = ("SOUTH", "EAST", "WEST", "NORTH", "LEFT_SHOULDER", "RIGHT_SHOULDER")
TRIGGER_TOKENS = ("LEFT_TRIGGER", "RIGHT_TRIGGER")
SWITCH_BUTTON = "LEFT_SHOULDER"

# (probs index, token) pairs in BUTTON_ACTION_TOKENS order — this ordering is
# observable: it defines iteration order of raw_on and therefore the order of
# names inside `pressed`/`held` in episode.jsonl.
ACTIVE_IDS = [(i, name) for i, name in enumerate(BUTTON_ACTION_TOKENS)
              if name in PAD_TOKENS or name in TRIGGER_TOKENS]
LT_ID = BUTTON_ACTION_TOKENS.index("LEFT_TRIGGER")
RT_ID = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")


@dataclass
class CoreConfig:
    """Every tunable the pure decision path uses; mirrors the live CLI flags."""
    thresh: dict = field(default_factory=dict)   # token -> sigmoid cut (--thresholds
                                                 # / --button-thresholds, T-128)
    button_threshold: float = 0.5                # fallback cut (--button-threshold)
    stick_threshold: float = 0.25                # deadzone on the smoothed stick
    stick_ema: float = 0.4                       # EMA factor; 0 = raw model output
    btn_min_hold: int = 2                        # frames a fired button stays on
    press_gap: dict = field(default_factory=dict)  # token -> min seconds between
                                                 # rising edges (T-131; {} = off)
    attack_assist: bool = False                  # T-133: fire the shot button
                                                 # ourselves when we hold the ball
    shot_dist: float = 0.10                      # marker->ball distance = "on the ball"
    shot_gap_s: float = 1.5                      # cooldown between assisted shots
    shot_button: str = "EAST"                    # shoot (Sếp's D on the keyboard lane)
    sprint_assist: bool = False                  # T-134: hold RT while chasing (the
                                                 # policy never presses it: mean 0.000)
    sprint_button: str = "RIGHT_TRIGGER"
    shot_zone: float = 0.66                      # only shoot inside the attacking THIRD
                                                 # (half was too greedy: replay showed
                                                 # on-ball ticks at x=0.06 -> own box)
    press_hist_maxlen: int = 200                 # entries fed to the DC (deque cap)


@dataclass
class PadCommand:
    """One gated frame's pad state + diagnostics — everything the shell needs
    to drive the pad and write episode.jsonl/dc_log.jsonl without re-deciding."""
    buttons: list          # ordered pressed names (ACTIVE_IDS order; DC-added last)
    held: list             # names on this frame only via the min-hold rule
    lt: int                # 0 or 255
    rt: int                # 0 or 255
    lx: float              # smoothed + deadzoned stick, [-1, 1]
    ly: float
    dc: dict | None        # DefenseController.decide() result, or None when off
    overlay: dict | None = None  # RuleOverlay arbitration row (T-122), or None


class PlayCore:
    """Stateful per-frame decision machine. State is exactly the live loop's:
    per-button min-hold countdown, the stick EMA, the DC press history. reset()
    clears the two that the pause branches cleared in main() (hold + EMA)."""

    def __init__(self, cfg: CoreConfig | None = None, dc=None, overlay=None,
                 button_source=None):
        self.cfg = cfg or CoreConfig()
        # T-128: cfg.thresh is the optional per-button cut map (--thresholds /
        # --button-thresholds). Fail closed on any name outside the 21-action
        # vocabulary -- a typo'd token would otherwise sit in the map forever
        # as a silent no-op (button_thresholds.load enforces the same rule for
        # the file path; this catches hand-built CoreConfigs).
        unknown = sorted(set(self.cfg.thresh) - set(BUTTON_ACTION_TOKENS))
        if unknown:
            raise ValueError(f"CoreConfig.thresh has unknown action tokens: {unknown}")
        # T-131: per-button press cooldowns. Same fail-closed rule -- a typo'd
        # token must never become a silent no-op.
        bad_gap = sorted(set(self.cfg.press_gap) - set(BUTTON_ACTION_TOKENS))
        if bad_gap:
            raise ValueError(
                f"CoreConfig.press_gap has unknown action tokens: {bad_gap}")
        for name, gap in self.cfg.press_gap.items():
            if not isinstance(gap, (int, float)) or gap < 0:
                raise ValueError(
                    f"CoreConfig.press_gap[{name!r}] must be a non-negative number, "
                    f"got {gap!r}")
        self.dc = dc
        self.overlay = overlay
        # T-130: the object that produced this tick's probs — None for the
        # per-frame jit policy (inference stays in the shell); a sequence
        # source like GruLivePolicy gets reset() propagated below. The core
        # never calls its step: probs arrive as an argument either way, so
        # golden_replay keeps replaying records source-free.
        self.button_source = button_source
        self.hold: dict[str, int] = {}
        self.last_press: dict[str, float] = {}   # T-131: last rising-edge time
        self._last_shot_s = float("-inf")        # T-133
        self.ema_lx = self.ema_ly = 0.0
        # Press history exists only when a rule layer does (same as the live loop):
        # (now_s, frozenset(pressed)) appended BEFORE each decide, so the
        # controller sees the policy stream without its own pending append.
        self.press_hist: deque | None = (
            deque(maxlen=self.cfg.press_hist_maxlen)
            if (dc is not None or overlay is not None) else None)

    def reset(self) -> None:
        """Drop smoothing/commitment state so a stale direction cannot carry
        across a pause (unfocused / occluded / off-pitch branches). A
        sequence-based button source's temporal window goes with them —
        post-pause ticks warm up from the resumed stream, never from
        pre-pause rows."""
        self.ema_lx = self.ema_ly = 0.0
        self.hold.clear()
        self.last_press.clear()
        self._last_shot_s = float("-inf")
        if self.button_source is not None:
            self.button_source.reset()

    def step(self, probs, lx_raw: float, ly_raw: float, now_s: float,
             radar_state: dict | None = None,
             radar_age_ms: float | None = None) -> PadCommand:
        """One gated frame: model outputs + radar + clock -> pad command."""
        thresh = self.cfg.thresh
        raw_on = {name: probs[i] > thresh.get(name, self.cfg.button_threshold)
                  for i, name in ACTIVE_IDS}
        # T-131: a button that stays hot (base-rate biased policy) must not
        # re-fire faster than its gap -- in defence a permanent SOUTH is a
        # player-switch/pass spam that prevents the bot from settling.
        for name, gap in self.cfg.press_gap.items():
            if gap <= 0 or not raw_on.get(name):
                continue
            last = self.last_press.get(name)
            if last is not None and (now_s - last) < gap:
                raw_on[name] = False
                self.hold[name] = 0
            else:
                self.last_press[name] = now_s
        held = []
        for name, on in raw_on.items():
            if on:
                self.hold[name] = self.cfg.btn_min_hold - 1
            elif self.hold.get(name, 0) > 0:
                self.hold[name] -= 1
                held.append(name)
                raw_on[name] = True
        pressed = [n for n in raw_on if raw_on[n] and n not in TRIGGER_TOKENS]
        lt = 255 if raw_on.get("LEFT_TRIGGER") else 0
        rt = 255 if raw_on.get("RIGHT_TRIGGER") else 0

        if self.cfg.stick_ema > 0:
            self.ema_lx = self.cfg.stick_ema * self.ema_lx + (1.0 - self.cfg.stick_ema) * lx_raw
            self.ema_ly = self.cfg.stick_ema * self.ema_ly + (1.0 - self.cfg.stick_ema) * ly_raw
        else:
            self.ema_lx, self.ema_ly = lx_raw, ly_raw
        lx, ly = self.ema_lx, self.ema_ly
        if abs(lx) < self.cfg.stick_threshold:
            lx = 0.0
        if abs(ly) < self.cfg.stick_threshold:
            ly = 0.0

        dec = None
        if self.dc is not None:
            self.press_hist.append((now_s, frozenset(pressed)))
            ok = bool(radar_state and radar_state.get("ok"))
            dec = self.dc.decide(radar_state["blobs"] if ok else [],
                                 self.press_hist, now_s, True,
                                 ball=(radar_state.get("ball") if ok else None))
            if dec["action"] == "switch" and SWITCH_BUTTON not in pressed:
                pressed.append(SWITCH_BUTTON)
                self.hold[SWITCH_BUTTON] = self.cfg.btn_min_hold - 1

        odec = None
        if self.overlay is not None:
            # T-122 arbiter: the overlay sees the same pre-append press stream
            # the DC did; when it wins the tick it REPLACES the command (one
            # source actuates per tick — no merge) and the history entry is
            # rewritten to what actually reached the pad. T-125: bc_lstick is
            # the post-EMA/deadzone BC stick — the explicit fallback the
            # arbiter echoes when the movement lane idles.
            if self.dc is None:
                self.press_hist.append((now_s, frozenset(pressed)))
            odec = self.overlay.step(now_s, bc_buttons=pressed, bc_held=held,
                                     bc_lstick=(lx, ly),
                                     radar_state=radar_state,
                                     radar_age_ms=radar_age_ms,
                                     press_history=self.press_hist)
            if odec["applied"]:
                pressed = list(odec["buttons"])
                held, lt, rt = [], 0, 0
                lx, ly = tuple(odec.get("lstick") or (0.0, 0.0))
                for _b in pressed:
                    self.hold[_b] = self.cfg.btn_min_hold - 1
                self.press_hist[-1] = (now_s, frozenset(pressed))
            elif odec.get("lstick_applied"):
                # T-125 hybrid tick: BC keeps buttons/triggers; the movement
                # lane owns lstick this tick.
                lx, ly = tuple(odec["lstick"])

        # T-133 attack assist: live GRU fires EAST on only ~5% of ticks (mean prob
        # 0.07) because the keyboard data barely contains shots — the bot holds the
        # ball and passes sideways. Fire the shot ourselves when the controlled man
        # actually has the ball in the half we attack, rate-limited.
        if (self.cfg.attack_assist and self.cfg.shot_button not in pressed):
            mv = (odec or {}).get("movement") or {}
            adir = mv.get("attack_dir") or 0
            mk, bl = mv.get("marker"), mv.get("ball")
            if adir and mk and bl:
                bx, by = float(bl["x"]), float(bl["y"])
                z = self.cfg.shot_zone
                attacking = bx > z if adir > 0 else bx < (1.0 - z)
                gap = math.hypot(bx - float(mk["x"]), by - float(mk["y"]))
                if (attacking and gap <= self.cfg.shot_dist
                        and (now_s - self._last_shot_s) >= self.cfg.shot_gap_s):
                    pressed = list(pressed) + [self.cfg.shot_button]
                    self.hold[self.cfg.shot_button] = self.cfg.btn_min_hold - 1
                    self._last_shot_s = now_s

        # T-134 sprint assist: hold RT whenever the radar says we are chasing and
        # not on the ball. Measured: policy RIGHT_TRIGGER mean 0.000 over 1,059 live
        # frames -> the bot walked after every loose ball.
        if (self.cfg.sprint_assist and not rt
                and self.cfg.sprint_button not in pressed):
            mv = (odec or {}).get("movement") or {}
            mode = mv.get("mode")
            mk, bl = mv.get("marker"), mv.get("ball")
            if mode in ("attack", "defend") and mk and bl:
                gap = math.hypot(float(bl["x"]) - float(mk["x"]),
                                 float(bl["y"]) - float(mk["y"]))
                if gap > self.cfg.shot_dist:
                    rt = 255

        return PadCommand(pressed, held, lt, rt, lx, ly, dec, odec)
