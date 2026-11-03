"""Unit tests for agent/movement_controller.py (task T-125).

Pure stdlib — no game, no pad, no cv2/torch. Synthetic blob geometry only.

    .venv/Scripts/python.exe -m unittest agent.movement_controller_test -v   (repo root)
    .venv/Scripts/python.exe agent/movement_controller_test.py               (direct)
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent.movement_controller import MovementConfig, MovementController
except ImportError:  # direct run from agent/
    from movement_controller import MovementConfig, MovementController


def blob(cls, x, y, **kw):
    d = {"cls": cls, "x": x, "y": y, "area": 20, "r": 220, "g": 170, "b": 0}
    d.update(kw)
    return d


# Keeper heuristic: an own blob parked at a goal mouth pins the defended goal.
OWN_LEFT = [blob("own", 0.05, 0.5), blob("own", 0.4, 0.4), blob("own", 0.6, 0.6)]
OWN_RIGHT = [blob("own", 0.95, 0.5), blob("own", 0.4, 0.4), blob("own", 0.6, 0.6)]
BALL_FAR_RIGHT = {"x": 0.75, "y": 0.5}   # attack half when attacking +1 (right)
MARKER_MID = blob("marker", 0.5, 0.5)


def mag(stick):
    return math.hypot(float(stick[0]), float(stick[1]))


class TestFailClosed(unittest.TestCase):
    """Every absence/staleness path must collapse to mode=idle with a named reason."""

    def setUp(self):
        self.mc = MovementController(MovementConfig())

    def _d(self, **kw):
        kw.setdefault("ball", BALL_FAR_RIGHT)
        kw.setdefault("own", OWN_LEFT)
        kw.setdefault("marker", [MARKER_MID])
        kw.setdefault("age_ms", 0.0)
        return self.mc.decide(**kw)

    def test_gate_off_idle(self):
        d = self._d(gate_on_pitch=False)
        self.assertEqual((d["mode"], d["reason"]), ("idle", "gate_off"))
        self.assertEqual(d["lstick"], (0.0, 0.0))

    def test_stale_over_250_idle(self):
        d = self._d(age_ms=251.0)
        self.assertEqual((d["mode"], d["reason"]), ("idle", "radar_stale"))
        self.assertEqual(d["lstick"], (0.0, 0.0))

    def test_age_boundary_250_still_drives(self):
        self.assertNotEqual(self._d(age_ms=250.0)["mode"], "idle")

    def test_unknown_age_idle(self):
        d = self._d(age_ms=None)
        self.assertEqual((d["mode"], d["reason"]), ("idle", "radar_stale"))

    def test_negative_age_idle(self):
        d = self._d(age_ms=-1.0)
        self.assertEqual((d["mode"], d["reason"]), ("idle", "radar_stale"))

    def test_no_marker_idle(self):
        d = self._d(marker=[])
        self.assertEqual((d["mode"], d["reason"]), ("idle", "no_marker"))

    def test_marker_dict_form_accepted(self):
        d = self._d(marker=MARKER_MID)
        self.assertNotEqual(d["mode"], "idle")

    def test_no_ball_idle(self):
        d = self._d(ball=None)
        self.assertEqual((d["mode"], d["reason"]), ("idle", "no_ball"))

    def test_no_own_side_idle(self):
        # keeper heuristic cannot pin a defended goal without own blobs
        d = self._d(own=[])
        self.assertEqual((d["mode"], d["reason"]), ("idle", "no_own_side"))

    def test_behind_own_goal_left_idle(self):
        # defending the x=0 goal: a ball at x<0.05 is behind our own line —
        # steering there would run the player backwards into the net. Hold.
        d = self._d(ball={"x": 0.03, "y": 0.5}, marker=[blob("marker", 0.3, 0.5)])
        self.assertEqual((d["mode"], d["reason"]), ("idle", "behind_own_goal"))
        self.assertEqual(d["lstick"], (0.0, 0.0))

    def test_behind_own_goal_right_idle(self):
        # mirrored: defending x=1, ball at x>0.95 is behind our line
        d = self._d(own=OWN_RIGHT, ball={"x": 0.97, "y": 0.5},
                    marker=[blob("marker", 0.7, 0.5)])
        self.assertEqual((d["mode"], d["reason"]), ("idle", "behind_own_goal"))

    def test_ball_at_own_goal_edge_still_drives(self):
        # just outside the safeguard band -> normal steering resumes
        d = self._d(ball={"x": 0.06, "y": 0.5}, marker=[blob("marker", 0.3, 0.5)])
        self.assertNotEqual(d["mode"], "idle")


class TestAttackDirection(unittest.TestCase):
    def test_right_target_positive_lx(self):
        mc = MovementController(MovementConfig())
        d = mc.decide(ball=BALL_FAR_RIGHT, own=OWN_LEFT,
                      marker=[MARKER_MID], age_ms=0.0)
        self.assertEqual(d["mode"], "attack")
        self.assertGreater(d["lstick"][0], 0.0)   # target right -> push right
        self.assertAlmostEqual(d["lstick"][1], 0.0, places=4)

    def test_left_target_negative_lx(self):
        mc = MovementController(MovementConfig())
        # defending right goal -> attack dir -1; ball at x=0.25 is attack half
        d = mc.decide(ball={"x": 0.25, "y": 0.5}, own=OWN_RIGHT,
                      marker=[MARKER_MID], age_ms=0.0)
        self.assertEqual(d["mode"], "attack")
        self.assertLess(d["lstick"][0], 0.0)

    def test_downscreen_target_negative_ly(self):
        # radar +y is DOWN the minimap = down-screen; stick +ly = UP-screen.
        # A ball below the marker on the radar must yield ly < 0.
        mc = MovementController(MovementConfig())
        d = mc.decide(ball={"x": 0.75, "y": 0.8}, own=OWN_LEFT,
                      marker=[blob("marker", 0.5, 0.5)], age_ms=0.0)
        self.assertEqual(d["mode"], "attack")
        self.assertLess(d["lstick"][1], 0.0)
        self.assertGreater(d["lstick"][0], 0.0)

    def test_upscreen_target_positive_ly(self):
        mc = MovementController(MovementConfig())
        d = mc.decide(ball={"x": 0.75, "y": 0.2}, own=OWN_LEFT,
                      marker=[blob("marker", 0.5, 0.5)], age_ms=0.0)
        self.assertGreater(d["lstick"][1], 0.0)

    def test_attack_dir_config_overrides_inference(self):
        # no own blobs at all, but cfg pins the attack direction -> steer works
        mc = MovementController(MovementConfig(attack_dir=1))
        d = mc.decide(ball=BALL_FAR_RIGHT, own=[],
                      marker=[MARKER_MID], age_ms=0.0)
        self.assertEqual(d["mode"], "attack")
        self.assertGreater(d["lstick"][0], 0.0)

    def test_marker_picked_nearest_ball(self):
        # the '+' glyph can split into two blobs; the real cursor is the one
        # nearest the ball (same rule as DefenseController).
        mc = MovementController(MovementConfig())
        far = blob("marker", 0.2, 0.2)
        near = blob("marker", 0.7, 0.5)
        d = mc.decide(ball=BALL_FAR_RIGHT, own=OWN_LEFT,
                      marker=[far, near], age_ms=0.0)
        self.assertEqual(d["marker"], {"x": 0.7, "y": 0.5})
        self.assertAlmostEqual(d["dist"], 0.05, places=3)


class TestDeadzoneAndRamp(unittest.TestCase):
    def test_inside_deadzone_holds_position(self):
        mc = MovementController(MovementConfig(deadzone=0.03))
        d = mc.decide(ball={"x": 0.52, "y": 0.5}, own=OWN_LEFT,
                      marker=[MARKER_MID], age_ms=0.0)
        self.assertEqual((d["mode"], d["reason"]), ("attack", "on_target"))
        self.assertEqual(d["lstick"], (0.0, 0.0))

    def test_magnitude_ramps_with_distance(self):
        mc = MovementController(MovementConfig(gain=4.0, max_stick=1.0,
                                               min_stick=0.35))
        near = mc.decide(ball={"x": 0.6, "y": 0.5}, own=OWN_LEFT,
                         marker=[MARKER_MID], age_ms=0.0)   # dist 0.1
        far = mc.decide(ball={"x": 0.9, "y": 0.5}, own=OWN_LEFT,
                        marker=[MARKER_MID], age_ms=0.0)    # dist 0.4
        self.assertLess(mag(near["lstick"]), mag(far["lstick"]))
        self.assertAlmostEqual(mag(near["lstick"]), 0.4, places=3)  # gain*dist
        self.assertAlmostEqual(mag(far["lstick"]), 1.0, places=3)   # capped

    def test_min_stick_floor_on_tiny_offsets(self):
        # dist 0.05 * gain 4 = 0.20 -> below min_stick, floored up so the game
        # deadzone cannot swallow the command
        mc = MovementController(MovementConfig(gain=4.0, min_stick=0.35))
        d = mc.decide(ball={"x": 0.55, "y": 0.5}, own=OWN_LEFT,
                      marker=[MARKER_MID], age_ms=0.0)
        self.assertAlmostEqual(mag(d["lstick"]), 0.35, places=3)


class TestHysteresis(unittest.TestCase):
    """Angle changes < hysteresis_deg keep the previous direction (no flip)."""

    def setUp(self):
        self.mc = MovementController(MovementConfig(hysteresis_deg=12.0,
                                                    gain=4.0))
        self.own = OWN_LEFT

    def _d(self, ball):
        return self.mc.decide(ball=ball, own=self.own, marker=[MARKER_MID],
                              age_ms=0.0)

    def test_small_angle_change_keeps_direction(self):
        d1 = self._d({"x": 0.7, "y": 0.5})          # dir (1, 0)
        self.assertGreater(d1["lstick"][0], 0.0)
        d2 = self._d({"x": 0.7, "y": 0.53})         # ~8.5 deg off -> keep (1, 0)
        self.assertGreater(d2["lstick"][0], 0.0)
        self.assertAlmostEqual(d2["lstick"][1], 0.0, places=4)

    def test_large_angle_change_flips_direction(self):
        self._d({"x": 0.7, "y": 0.5})               # dir (1, 0)
        d2 = self._d({"x": 0.7, "y": 0.75})         # ~40 deg -> must flip
        self.assertLess(d2["lstick"][1], 0.0)

    def test_idle_clears_hysteresis(self):
        self._d({"x": 0.7, "y": 0.5})
        self.mc.decide(ball=None, own=self.own, marker=[MARKER_MID],
                       age_ms=0.0)                 # idle: memory dropped
        d = self.mc.decide(ball={"x": 0.7, "y": 0.75}, own=self.own,
                           marker=[MARKER_MID], age_ms=0.0)
        self.assertLess(d["lstick"][1], 0.0)        # fresh direction, not stale


class TestDefendMode(unittest.TestCase):
    """Ball on the defended half -> steer to a goal-side intercept point."""

    def setUp(self):
        self.mc = MovementController(MovementConfig(defend_depth=0.30,
                                                    deadzone=0.01))

    def test_goal_side_intercept(self):
        # own goal left (x=0); ball (0.35,0.5) own half -> intercept =
        # ball + (goal-ball)*0.3 = (0.245, 0.5). Marker at (0.15,0.5) sits
        # goal-side of it -> moving out is away from goal -> steer right.
        d = self.mc.decide(ball={"x": 0.35, "y": 0.5}, own=OWN_LEFT,
                           marker=[blob("marker", 0.15, 0.5)], age_ms=0.0)
        self.assertEqual((d["mode"], d["reason"]),
                         ("defend", "goal_side_intercept"))
        self.assertGreater(d["lstick"][0], 0.0)
        self.assertAlmostEqual(d["target"][0], 0.245, places=3)

    def test_never_goalwards_holds_when_ball_side(self):
        # Pressing policy: with the ball this close the controller CLOSES DOWN
        # instead of parking (T-126 refinement). The hold path is pinned by
        # test_hold_path_with_press_disabled below, where press is off.
        d = self.mc.decide(ball={"x": 0.35, "y": 0.5}, own=OWN_LEFT,
                           marker=[blob("marker", 0.30, 0.5)], age_ms=0.0)
        self.assertEqual((d["mode"], d["reason"]), ("defend", "press_ball"))
        # ball is at x=0.35, marker at 0.30 -> pressing moves AWAY from goal (x=0)
        self.assertGreater(d["lstick"][0], 0.0)

    def test_hold_path_with_press_disabled(self):
        # marker (0.30,0.5) sits between ball (0.35) and goal (0): reaching the
        # intercept (0.245) would move TOWARD our own goal -> hold, never
        # goalwards. Pressing disabled to exercise the hold branch itself.
        mc = MovementController(MovementConfig(press_radius=0.0))
        d = mc.decide(ball={"x": 0.35, "y": 0.5}, own=OWN_LEFT,
                      marker=[blob("marker", 0.30, 0.5)], age_ms=0.0)
        self.assertEqual((d["mode"], d["reason"]),
                         ("defend", "holding_goal_side"))
        self.assertEqual(d["lstick"], (0.0, 0.0))

    def test_defend_mirrored_right_goal(self):
        # defending x=1: ball (0.65,0.5) own half, intercept (0.755,0.5);
        # marker (0.85,0.5) goal-side -> steer left (away from goal).
        d = self.mc.decide(ball={"x": 0.65, "y": 0.5}, own=OWN_RIGHT,
                           marker=[blob("marker", 0.85, 0.5)], age_ms=0.0)
        self.assertEqual(d["mode"], "defend")
        self.assertLess(d["lstick"][0], 0.0)
        self.assertAlmostEqual(d["target"][0], 0.755, places=3)


class TestDecisionSchema(unittest.TestCase):
    def test_json_roundtrip_and_fields(self):
        mc = MovementController(MovementConfig())
        d = mc.decide(ball=BALL_FAR_RIGHT, own=OWN_LEFT,
                      marker=[MARKER_MID], age_ms=5.0)
        for k in ("lstick", "reason", "mode", "target", "dist",
                  "attack_dir", "marker", "ball"):
            self.assertIn(k, d)
        self.assertIn(d["mode"], ("attack", "defend", "idle"))
        lx, ly = d["lstick"]
        self.assertTrue(-1.0 <= lx <= 1.0 and -1.0 <= ly <= 1.0)
        json.dumps(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
