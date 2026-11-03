"""Unit tests for agent/rule_overlay.py + its PlayCore integration (task T-122).

Pure stdlib — no game, no pad, no cv2/torch. Fake controllers pin the arbiter's
own rules; the real DefenseController/SetPieceController pin the integration.

    .venv/Scripts/python.exe -m unittest agent.rule_overlay_test -v   (repo root)
    .venv/Scripts/python.exe agent/rule_overlay_test.py               (direct)
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent.rule_overlay import (
        OverlayConfig, RuleOverlay, resolve_overlay_mode)
    from agent.defense_controller import DefenseConfig, DefenseController
    from agent.setpiece_controller import SetPieceConfig, SetPieceController
    from agent.movement_controller import MovementConfig, MovementController
    from agent.play_core import ACTIVE_IDS, CoreConfig, PlayCore
except ImportError:  # direct run from agent/
    from rule_overlay import OverlayConfig, RuleOverlay, resolve_overlay_mode
    from defense_controller import DefenseConfig, DefenseController
    from setpiece_controller import SetPieceConfig, SetPieceController
    from movement_controller import MovementConfig, MovementController
    from play_core import ACTIVE_IDS, CoreConfig, PlayCore

LB = "LEFT_SHOULDER"
N_ACTIONS = 21


def probs_with(**on):
    p = [0.01] * N_ACTIONS
    for i, name in ACTIVE_IDS:
        if name in on:
            p[i] = on[name]
    return p


def blob(cls, x, y, **kw):
    d = {"cls": cls, "x": x, "y": y, "area": 20, "r": 220, "g": 170, "b": 0}
    d.update(kw)
    return d


def radar(blobs, ball=None, ok=True):
    return {"ok": ok, "n": len(blobs), "blobs": blobs,
            "own": [b for b in blobs if b["cls"] == "own"],
            "opp": [b for b in blobs if b["cls"] == "opp"], "ball": ball}


MARKER = blob("marker", 0.5, 0.5)
BALL_FAR = {"x": 0.9, "y": 0.5}


class FakeDefense:
    """Duck-typed DefenseController — returns a canned decision, records calls."""

    def __init__(self, action="none", reason="fake"):
        self.action, self.reason = action, reason
        self.calls = []

    def decide(self, blobs, press_history, now_s, gate_on_pitch, ball=None):
        self.calls.append({"blobs": blobs, "press_history": list(press_history or []),
                           "now_s": now_s, "gate": gate_on_pitch, "ball": ball})
        return {"action": self.action, "reason": self.reason, "state": "IDLE",
                "ball": None, "marker": None, "dist": None}


class FakeSetPiece:
    """Duck-typed SetPieceController — canned decision, records the obs it saw."""

    def __init__(self, state="IN_MATCH", action="none", buttons=(), reason="fake"):
        self.state, self.action, self.reason = state, action, reason
        self.buttons = list(buttons)
        self.calls = []

    def step(self, obs, now_s):
        self.calls.append({"obs": obs, "now_s": now_s})
        return {"state": self.state, "phase": "THROW_IN", "action": self.action,
                "buttons": list(self.buttons), "hold_ms": 120, "aim": None,
                "reason": self.reason, "phase_confidence": 0.6, "phase_source": [],
                "phase_timeout": False, "action_already_fired": False,
                "flags": {}, "detail": {}}


class FakeMovement:
    """Duck-typed MovementController — canned lstick decision, records calls."""

    def __init__(self, mode="attack", lstick=(0.8, 0.0), reason="chase_ball"):
        self.mode, self.lstick, self.reason = mode, lstick, reason
        self.calls = []

    def decide(self, ball=None, own=(), opp=(), marker=(), age_ms=None,
               gate_on_pitch=True):
        self.calls.append({"ball": ball, "own": list(own or []),
                           "opp": list(opp or []),
                           "marker": list(marker or []),
                           "age_ms": age_ms,
                           "gate_on_pitch": bool(gate_on_pitch)})
        return {"lstick": tuple(self.lstick), "reason": self.reason,
                "mode": self.mode, "target": None, "dist": None,
                "attack_dir": 1, "marker": None, "ball": None, "n_opp": 0}


def overlay(mode="active", defense=None, setpiece=None, movement=None,
            **cfg_kw):
    cfg = OverlayConfig(mode=mode, **cfg_kw)
    return RuleOverlay(defense=defense, setpiece=setpiece, movement=movement,
                       cfg=cfg)


def core_with(ov, **kw):
    return PlayCore(CoreConfig(**kw), overlay=ov)


# ------------------------------------------------------------------- priority

class TestPriorityMatrix(unittest.TestCase):
    def test_setpiece_execute_beats_defense_and_bc(self):
        ov = overlay(defense=FakeDefense("switch", "far_from_ball"),
                     setpiece=FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"]))
        row = ov.step(10.0, bc_buttons=["EAST"], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:setpiece")
        self.assertEqual(row["buttons"], ["SOUTH"])
        self.assertTrue(row["applied"])

    def test_setpiece_engaged_empty_buttons_still_owns_tick(self):
        # DETECT stabilising: no buttons, but the tick belongs to the FSM — BC is
        # suppressed so the policy cannot mash through a set piece in progress.
        ov = overlay(defense=FakeDefense("switch"),
                     setpiece=FakeSetPiece("DETECT", "none", [], "stabilising"))
        row = ov.step(10.0, bc_buttons=["SOUTH"], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:setpiece")
        self.assertEqual(row["buttons"], [])
        self.assertTrue(row["applied"])

    def test_defense_beats_bc_when_setpiece_idle(self):
        ov = overlay(defense=FakeDefense("switch", "far_from_ball"),
                     setpiece=FakeSetPiece("IN_MATCH"))
        row = ov.step(10.0, bc_buttons=[], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:defense")
        self.assertEqual(row["buttons"], [LB])
        self.assertTrue(row["applied"])

    def test_verify_state_falls_through_to_defense(self):
        # VERIFY/COOLDOWN are NOT in the engaged set — defense may take the tick.
        ov = overlay(defense=FakeDefense("switch"),
                     setpiece=FakeSetPiece("VERIFY", "none", [], "verifying"))
        row = ov.step(10.0, bc_buttons=[], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:defense")

    def test_all_idle_falls_through_to_bc(self):
        ov = overlay(defense=FakeDefense(), setpiece=FakeSetPiece())
        row = ov.step(10.0, bc_buttons=["SOUTH"], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual((row["src"], row["action"], row["reason"]),
                         ("bc", "bc", "idle"))
        self.assertFalse(row["applied"])


# ------------------------------------------------------------------- staleness

class TestStaleness(unittest.TestCase):
    def _far(self):
        return radar([MARKER], BALL_FAR)

    def test_missing_radar_state_bc_only(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[], radar_state=None, radar_age_ms=0.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "radar_missing"))
        self.assertFalse(row["applied"])

    def test_radar_not_ok_bc_only(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[], radar_state=radar([], None, ok=False),
                      radar_age_ms=0.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "radar_missing"))

    def test_age_over_250ms_bc_only(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[], radar_state=self._far(), radar_age_ms=251.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "radar_stale"))

    def test_age_boundary_250_ok(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[], radar_state=self._far(), radar_age_ms=250.0)
        self.assertEqual(row["src"], "overlay:defense")

    def test_unknown_age_is_stale(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[], radar_state=self._far(), radar_age_ms=None)
        self.assertEqual((row["src"], row["reason"]), ("bc", "radar_stale"))

    def test_stale_feeds_setpiece_not_ok(self):
        # FSMs still observe stale ticks (fail-closed state advance) but must see
        # sanitized input — never stale geometry.
        sp = FakeSetPiece("DETECT")
        ov = overlay(defense=FakeDefense(), setpiece=sp)
        ov.step(10.0, bc_buttons=[], radar_state=self._far(), radar_age_ms=999.0)
        self.assertFalse(sp.calls[0]["obs"]["ok"])

    def test_setpiece_cannot_act_on_stale(self):
        ov = overlay(defense=FakeDefense(),
                     setpiece=FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"]))
        row = ov.step(10.0, bc_buttons=[], radar_state=self._far(), radar_age_ms=999.0)
        self.assertEqual(row["src"], "bc")
        self.assertFalse(row["applied"])


# ------------------------------------------------------------------- rate caps

class TestRateCaps(unittest.TestCase):
    def test_lb_gap_600ms(self):
        ov = overlay(defense=FakeDefense("switch"))
        r = self._rs()
        r1 = ov.step(10.0, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual(r1["src"], "overlay:defense")
        r2 = ov.step(10.5, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual((r2["src"], r2["reason"]), ("bc", "lb_gap"))
        self.assertEqual(r2["suppressed"]["src"], "overlay:defense")
        r3 = ov.step(10.61, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual(r3["src"], "overlay:defense")

    def test_global_two_per_second(self):
        sp = FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"])
        ov = overlay(setpiece=sp)
        r = radar([MARKER], BALL_FAR)
        ticks = [10.0, 10.3, 10.9, 11.2]
        srcs = [ov.step(t, bc_buttons=[], radar_state=r, radar_age_ms=0.0)["src"]
                for t in ticks]
        # 10.0/10.3 apply; 10.9 would be the 3rd actuation inside 1 s -> rate_cap
        # (window boundary is strict: an action exactly 1 s old still counts);
        # by 11.2 only the 10.3 actuation remains in the window -> free.
        self.assertEqual(srcs, ["overlay:setpiece", "overlay:setpiece",
                                "bc", "overlay:setpiece"])

    def test_capped_row_records_suppressed(self):
        sp = FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"])
        ov = overlay(setpiece=sp)
        r = radar([MARKER], BALL_FAR)
        for k in range(2):
            ov.step(10.0 + k * 0.3, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        row = ov.step(10.6, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual(row["reason"], "rate_cap")
        self.assertEqual(row["suppressed"]["buttons"], ["SOUTH"])

    def test_lb_tap_counts_against_global_cap(self):
        # an LB tap occupies one of the two global actuation slots: a set-piece
        # EXECUTE 0.3 s after it must still fit, but a third actuation caps.
        sp = FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"])
        ov = overlay(defense=FakeDefense("switch"), setpiece=sp)
        r = radar([MARKER], BALL_FAR)
        ov.step(10.0, bc_buttons=[], radar_state=r, radar_age_ms=0.0)   # sp 1
        sp.state = "IN_MATCH"                                            # disengage
        row = ov.step(10.3, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:defense")                  # LB 2
        sp.state = "EXECUTE"                                             # re-engage
        row = ov.step(10.6, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "rate_cap"))
        self.assertEqual(row["suppressed"]["src"], "overlay:setpiece")

    def _rs(self):
        return radar([MARKER], BALL_FAR)


# ------------------------------------------------------- single-source actuation

class TestSingleSource(unittest.TestCase):
    def test_overlay_tick_replaces_bc_output_no_merge(self):
        ov = overlay(defense=FakeDefense("switch"),
                     setpiece=FakeSetPiece("IN_MATCH"))
        c = core_with(ov)
        cmd = c.step(probs_with(EAST=0.9, SOUTH=0.9, RIGHT_TRIGGER=0.9), 0.5, -0.5,
                     10.0, radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(cmd.buttons, [LB])        # only the overlay's button
        self.assertEqual((cmd.lt, cmd.rt), (0, 0))  # triggers neutral
        self.assertEqual((cmd.lx, cmd.ly), (0.0, 0.0))  # stick neutral
        self.assertEqual(cmd.held, [])

    def test_overlay_empty_button_own_neutralises_pad(self):
        ov = overlay(setpiece=FakeSetPiece("DETECT", "none", []))
        c = core_with(ov)
        cmd = c.step(probs_with(SOUTH=0.9), 0.5, 0.0, 10.0,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual((cmd.buttons, cmd.lt, cmd.rt, cmd.lx, cmd.ly),
                         ([], 0, 0, 0.0, 0.0))

    def test_bc_tick_untouched_when_overlay_idle(self):
        ov = overlay(defense=FakeDefense(), setpiece=FakeSetPiece())
        c = core_with(ov)
        cmd = c.step(probs_with(EAST=0.9, RIGHT_TRIGGER=0.9), 0.6, -0.6, 10.0,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(cmd.buttons, ["EAST"])
        self.assertEqual(cmd.rt, 255)
        self.assertNotEqual((cmd.lx, cmd.ly), (0.0, 0.0))
        self.assertEqual(cmd.overlay["src"], "bc")

    def test_lb_not_reissued_while_policy_holds_it(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[LB], bc_held=[], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "lb_held"))
        self.assertFalse(row["applied"])

    def test_held_lb_by_min_hold_also_blocks_reissue(self):
        ov = overlay(defense=FakeDefense("switch"))
        row = ov.step(10.0, bc_buttons=[LB], bc_held=[LB],
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(row["reason"], "lb_held")


# ------------------------------------------------------------------ shadow mode

class TestShadowMode(unittest.TestCase):
    def test_shadow_never_actuates_but_decides(self):
        ov = overlay(mode="shadow", defense=FakeDefense("switch"),
                     setpiece=FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"]))
        row = ov.step(10.0, bc_buttons=["EAST"], radar_state=radar([MARKER], BALL_FAR),
                      radar_age_ms=0.0)
        self.assertEqual(row["src"], "overlay:setpiece")   # would-be winner logged
        self.assertFalse(row["applied"])                    # never drives the pad

    def test_shadow_core_passthrough_is_exact_bc(self):
        ov = overlay(mode="shadow", defense=FakeDefense("switch"))
        c = core_with(ov)
        cmd = c.step(probs_with(EAST=0.9), 0.9, 0.0, 10.0,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(cmd.buttons, ["EAST"])   # no LB injected
        self.assertAlmostEqual(cmd.lx, 0.9 * 0.6, places=7)
        self.assertEqual(cmd.overlay["src"], "overlay:defense")

    def test_shadow_consumes_rate_budget_like_active(self):
        # decisions under shadow must see the same cap behaviour active would see
        ov = overlay(mode="shadow", defense=FakeDefense("switch"))
        r = radar([MARKER], BALL_FAR)
        ov.step(10.0, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        row = ov.step(10.5, bc_buttons=[], radar_state=r, radar_age_ms=0.0)
        self.assertEqual((row["src"], row["reason"]), ("bc", "lb_gap"))


# -------------------------------------------------------------- CLI compat map

class TestCompatMapping(unittest.TestCase):
    def test_defense_flag_alone_maps_active_defense_only(self):
        self.assertEqual(resolve_overlay_mode("off", True), ("active", False))

    def test_no_flags_stays_off(self):
        self.assertEqual(resolve_overlay_mode("off", False), ("off", False))

    def test_shadow_explicit_unaffected_by_defense_flag(self):
        self.assertEqual(resolve_overlay_mode("shadow", True), ("shadow", True))

    def test_active_explicit_enables_setpiece(self):
        self.assertEqual(resolve_overlay_mode("active", True), ("active", True))
        self.assertEqual(resolve_overlay_mode("active", False), ("active", True))


# ------------------------------------------------------------------- row schema

class TestEventSchema(unittest.TestCase):
    def test_row_schema_json_roundtrip(self):
        ov = overlay(defense=FakeDefense("switch"), setpiece=FakeSetPiece())
        row = ov.step(10.123, bc_buttons=["EAST"], bc_held=["WEST"],
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=2.5)
        for k in ("type", "t_ms", "mode", "src", "action", "reason", "buttons",
                  "hold_ms", "applied", "stale", "age_ms", "bc", "suppressed",
                  "defense", "setpiece"):
            self.assertIn(k, row)
        self.assertEqual(row["type"], "overlay")
        self.assertIsInstance(row["t_ms"], int)
        self.assertEqual(row["t_ms"], 10123)
        self.assertIn(row["src"], ("bc", "overlay:defense", "overlay:setpiece"))
        self.assertEqual(row["bc"], {"buttons": ["EAST"], "held": ["WEST"]})
        json.dumps(row)  # must be serialisable verbatim into radar.jsonl


# ------------------------------------------------- real controllers (integration)

class TestRealControllers(unittest.TestCase):
    def test_real_defense_far_ball_lb_tap(self):
        ov = overlay(defense=DefenseController(DefenseConfig()),
                     setpiece=SetPieceController(SetPieceConfig()))
        c = core_with(ov)
        cmd = c.step(probs_with(), 0.0, 0.0, 10.0,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(cmd.buttons, [LB])
        self.assertEqual(cmd.overlay["src"], "overlay:defense")
        self.assertEqual(cmd.overlay["action"], "switch")

    def test_real_setpiece_throw_in_fires_south(self):
        # touchline ball + throw_in UI cue >= min_signals -> DETECT...EXECUTE.
        sp = SetPieceController(SetPieceConfig())
        ov = overlay(setpiece=sp)
        blobs = [blob("own", .45, .40), blob("own", .52, .10), blob("own", .2, .3),
                 blob("own", .2, .5), blob("own", .2, .7), blob("opp", .3, .5),
                 blob("opp", .65, .4), blob("opp", .7, .6)]
        rs = radar(blobs, {"x": 0.5, "y": 0.02})
        ui = {"throw_in": True}
        seen = []
        t = 10.0
        for _ in range(8):
            row = ov.step(t, bc_buttons=[], radar_state=rs, radar_age_ms=0.0, ui=ui)
            seen.append((row["src"], row["action"]))
            t += 0.1
        self.assertIn(("overlay:setpiece", "short_pass"), seen)
        fired = seen.index(("overlay:setpiece", "short_pass"))
        self.assertTrue(all(s == "bc" for s, _ in seen[fired + 2:]))  # VERIFY->BC

    def test_real_idle_noop_all_bc(self):
        ov = overlay(defense=DefenseController(DefenseConfig()),
                     setpiece=SetPieceController(SetPieceConfig()))
        rs = radar([MARKER, blob("own", .4, .4), blob("opp", .6, .6)],
                   {"x": 0.52, "y": 0.5})
        hist = [(9.9, frozenset({"SOUTH"}))]
        for k in range(5):
            row = ov.step(10.0 + k * 0.1, bc_buttons=["SOUTH"], press_history=hist,
                          radar_state=rs, radar_age_ms=0.0)
            self.assertEqual((row["src"], row["applied"]), ("bc", False))
            self.assertEqual(row["buttons"], [])

    def test_press_history_includes_current_bc_frame(self):
        d = FakeDefense()
        ov = overlay(defense=d)
        c = core_with(ov)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 10.0,
               radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(d.calls[0]["press_history"], [(10.0, frozenset({"EAST"}))])

    def test_applied_tick_rewrites_history_entry(self):
        # what actually reached the pad (the overlay's buttons), not BC's wish
        d = FakeDefense()
        ov = overlay(defense=FakeDefense("switch"), setpiece=None)
        c = core_with(ov)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 10.0,
               radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(list(c.press_hist)[-1], (10.0, frozenset({LB})))

    def test_hold_arms_overlay_button_into_next_bc_tick(self):
        ov = overlay(defense=FakeDefense("switch"))
        c = core_with(ov, btn_min_hold=2)
        c.step(probs_with(), 0.0, 0.0, 10.0,
               radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        d2 = FakeDefense()  # swap in an idle decider for the next tick
        ov.defense = d2
        cmd = c.step(probs_with(), 0.0, 0.0, 10.1,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertIn(LB, cmd.buttons)
        self.assertIn(LB, cmd.held)          # ~2 frames ≈ 166 ms >= tap_ms=120


# ------------------------------------------------- movement source (T-125)
#
# lstick is its own arbitration channel: setpiece > defense > movement > bc,
# exactly one owner per tick. When the overlay owns the whole tick the stick
# is neutral ("owned_tick"); when nobody owns it the movement decision wins;
# when movement idles the BC stick is used verbatim ("bc_stick_fallback").

class TestMovementChannel(unittest.TestCase):
    def test_movement_steers_while_bc_keeps_buttons(self):
        ov = overlay(defense=FakeDefense(), setpiece=FakeSetPiece(),
                     movement=FakeMovement(lstick=(0.7, -0.3)),
                     movement_mode="active")
        row = ov.step(10.0, bc_buttons=["EAST"], bc_lstick=(0.2, 0.1),
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(row["src"], "bc")            # button channel: BC
        self.assertEqual(row["lstick_src"], "overlay:movement")
        self.assertEqual(row["lstick"], [0.7, -0.3])
        self.assertFalse(row["applied"])               # no button takeover
        self.assertTrue(row["lstick_applied"])         # but the stick IS ours

    def test_setpiece_owned_tick_neutralises_stick(self):
        # an engaged FSM owns the WHOLE tick — movement must not steer
        # underneath it even though its decision is still computed+logged.
        ov = overlay(movement=FakeMovement(lstick=(0.7, 0.0)),
                     setpiece=FakeSetPiece("DETECT", "none", []),
                     movement_mode="active")
        row = ov.step(10.0, bc_buttons=[], bc_lstick=(0.2, 0.1),
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual((row["src"], row["lstick_src"]),
                         ("overlay:setpiece", "overlay:setpiece"))
        self.assertEqual(row["lstick"], [0.0, 0.0])
        self.assertEqual(row["lstick_reason"], "owned_tick")
        self.assertEqual(row["movement"]["mode"], "attack")  # still decided

    def test_defense_owned_tick_neutralises_stick(self):
        ov = overlay(defense=FakeDefense("switch"),
                     movement=FakeMovement(lstick=(0.7, 0.0)),
                     movement_mode="active")
        row = ov.step(10.0, bc_buttons=[], bc_lstick=(0.2, 0.1),
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual((row["src"], row["lstick_src"]),
                         ("overlay:defense", "overlay:defense"))
        self.assertEqual(row["lstick"], [0.0, 0.0])

    def test_movement_idle_explicit_bc_stick_fallback(self):
        ov = overlay(movement=FakeMovement(mode="idle", reason="no_ball"),
                     movement_mode="active")
        row = ov.step(10.0, bc_buttons=[], bc_lstick=(0.33, -0.21),
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual((row["lstick_src"], row["lstick_reason"]),
                         ("bc", "bc_stick_fallback"))
        self.assertEqual(row["lstick"], [0.33, -0.21])  # BC stick verbatim
        self.assertFalse(row["lstick_applied"])

    def test_no_movement_controller_stick_is_bc(self):
        ov = overlay(defense=FakeDefense())
        row = ov.step(10.0, bc_buttons=[], bc_lstick=(0.4, 0.4),
                      radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual((row["lstick_src"], row["lstick_reason"]),
                         ("bc", "movement_off"))
        self.assertEqual(row["lstick"], [0.4, 0.4])
        self.assertIsNone(row["movement"])

    def test_shadow_movement_never_actuates(self):
        ov = overlay(movement=FakeMovement(lstick=(0.7, 0.0)),
                     movement_mode="shadow")
        c = core_with(ov)
        cmd = c.step(probs_with(EAST=0.9), 0.9, 0.0, 10.0,
                     radar_state=radar([MARKER], BALL_FAR), radar_age_ms=0.0)
        self.assertEqual(cmd.overlay["lstick_src"], "overlay:movement")
        self.assertFalse(cmd.overlay["lstick_applied"])
        self.assertAlmostEqual(cmd.lx, 0.9 * 0.6, places=7)  # BC EMA stick

    def test_stale_radar_movement_idles_to_bc(self):
        mv = FakeMovement(mode="idle", reason="radar_stale")
        ov = overlay(movement=mv, movement_mode="active")
        row = ov.step(10.0, bc_buttons=[], bc_lstick=(0.5, 0.5),
                      radar_state=None, radar_age_ms=None)
        self.assertEqual(row["lstick_src"], "bc")
        self.assertEqual(row["lstick"], [0.5, 0.5])
        # the controller is still consulted every tick, on sanitized input
        self.assertEqual(mv.calls[0]["ball"], None)
        self.assertEqual(mv.calls[0]["marker"], [])

    def test_hybrid_tick_pad_command(self):
        """The hybrid contract: one tick, BC buttons + movement lstick."""
        ov = overlay(movement=MovementController(MovementConfig()),
                     movement_mode="active")
        c = core_with(ov)
        rs = radar([MARKER, blob("own", 0.05, 0.5), blob("opp", 0.6, 0.6)],
                   {"x": 0.75, "y": 0.5})
        cmd = c.step(probs_with(EAST=0.9), 0.6, -0.6, 10.0,
                     radar_state=rs, radar_age_ms=0.0)
        self.assertEqual(cmd.buttons, ["EAST"])            # BC keeps buttons
        self.assertGreater(cmd.lx, 0.0)                    # movement steers R
        self.assertAlmostEqual(cmd.ly, 0.0, places=4)      # ball level -> no y
        self.assertNotAlmostEqual(cmd.lx, 0.6 * 0.6, places=4)  # not BC's EMA
        self.assertEqual(cmd.overlay["lstick_src"], "overlay:movement")

    def test_no_radar_bc_stick_unchanged(self):
        ov = overlay(movement=MovementController(MovementConfig()),
                     movement_mode="active")
        c = core_with(ov)
        cmd = c.step(probs_with(), 0.9, -0.9, 10.0,
                     radar_state=None, radar_age_ms=None)
        # BC path untouched: lx = ema(0.9)=0.54, ly = ema(-0.9)=-0.54
        self.assertAlmostEqual((cmd.lx, cmd.ly), (0.54, -0.54), places=7)
        self.assertEqual(cmd.overlay["lstick_src"], "bc")

    def test_single_lstick_owner_invariant(self):
        # Across every arbitration branch exactly one lstick_src is emitted,
        # drawn from the fixed vocabulary.
        ov = overlay(defense=FakeDefense("switch"),
                     setpiece=FakeSetPiece("EXECUTE", "short_pass", ["SOUTH"]),
                     movement=FakeMovement(lstick=(0.7, 0.0)),
                     movement_mode="active")
        rs = radar([MARKER], BALL_FAR)
        vocab = {"bc", "overlay:setpiece", "overlay:defense",
                 "overlay:movement"}
        rows = [ov.step(10.0, bc_buttons=[], radar_state=rs, radar_age_ms=0.0),
                ov.step(10.5, bc_buttons=[], radar_state=rs, radar_age_ms=0.0),
                ov.step(11.0, bc_buttons=[], radar_state=None,
                        radar_age_ms=None)]
        for row in rows:
            self.assertIn(row["lstick_src"], vocab)
            self.assertIn("lstick", row)
            if row["lstick_src"] in ("overlay:setpiece", "overlay:defense"):
                self.assertEqual(row["lstick"], [0.0, 0.0])
            if row["lstick_src"] == "bc":
                self.assertIn(row["lstick_reason"],
                              ("bc_stick_fallback", "movement_off"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
