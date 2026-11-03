"""Unit tests for agent/defense_controller.py (job kb5). Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.defense_dc_test -v        (from repo root)
    .venv/Scripts/python.exe agent/defense_dc_test.py                  (or directly)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent.defense_controller import DefenseConfig, DefenseController
except ImportError:  # direct run from agent/
    from defense_controller import DefenseConfig, DefenseController


def blob(cls, x, y, **kw):
    d = {"cls": cls, "x": x, "y": y, "area": 20, "r": 220, "g": 170, "b": 0}
    d.update(kw)
    return d


def idle_hist(n, t_end, dt=0.1):
    """n frames of frames-flowing-but-no-buttons history ending at t_end."""
    return [(t_end - (n - 1 - i) * dt, frozenset()) for i in range(n)]


MARKER = blob("marker", 0.5, 0.5)
OPP = blob("opp", 0.8, 0.3)
OWN = blob("own", 0.4, 0.6)


class TestTeammateGate(unittest.TestCase):
    """T-132: switching is only worth it when a team-mate really is closer."""

    def _ctl(self):
        return DefenseController(DefenseConfig(dist_switch=0.28, cooldown_s=0.0,
                                               stuck_silent_s=99.0))

    def test_switch_when_a_teammate_is_much_closer(self):
        ctl = self._ctl()
        blobs = [blob("marker", 0.50, 0.50), blob("own", 0.10, 0.10)]
        ball = {"x": 0.12, "y": 0.12}
        dec = ctl.decide(blobs, [], 10.0, True, ball=ball)
        self.assertEqual(dec["action"], "switch")

    def test_hold_when_nobody_is_closer(self):
        ctl = self._ctl()
        blobs = [blob("marker", 0.50, 0.50), blob("own", 0.95, 0.95)]
        ball = {"x": 0.05, "y": 0.05}
        dec = ctl.decide(blobs, [], 10.0, True, ball=ball)
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["reason"], "no_better_option")

    def test_without_own_blobs_the_old_rule_applies(self):
        ctl = self._ctl()
        blobs = [blob("marker", 0.50, 0.50)]
        ball = {"x": 0.05, "y": 0.05}
        dec = ctl.decide(blobs, [], 10.0, True, ball=ball)
        self.assertEqual(dec["action"], "switch")


class TestDefenseController(unittest.TestCase):
    def setUp(self):
        self.ctl = DefenseController(DefenseConfig())

    # 1. marker + ball close together (dist < dist_switch) -> passive, not a blocked reason
    def test_close_ball_no_switch(self):
        dec = self.ctl.decide([MARKER, OPP], [(9.9, frozenset({"SOUTH"}))], 10.0, True,
                              ball={"x": 0.55, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertNotIn(dec["reason"], ("cooldown", "rate_limit"))
        self.assertEqual(dec["state"], "IDLE")

    # 2. ball far but cooldown still active -> blocked with reason "cooldown"
    def test_far_during_cooldown(self):
        hist = [(9.9, frozenset({"SOUTH"}))]
        first = self.ctl.decide([MARKER], hist, 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(first["action"], "switch")
        dec = self.ctl.decide([MARKER], hist, 10.5, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["reason"], "cooldown")

    # 3. ball far, cooldown elapsed -> switch / far_from_ball / DEFEND
    def test_far_ball_switch_defend(self):
        hist = [(9.9, frozenset({"SOUTH"}))]  # recent press -> NOT silent -> DEFEND path
        dec = self.ctl.decide([MARKER, OPP], hist, 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "switch")
        self.assertEqual(dec["reason"], "far_from_ball")
        self.assertEqual(dec["state"], "DEFEND")
        self.assertAlmostEqual(dec["dist"], 0.4, places=6)

    # 4. ball=None -> passive IDLE
    def test_no_ball_idle(self):
        dec = self.ctl.decide([MARKER], [], 10.0, True, ball=None)
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["state"], "IDLE")

    # 5. no marker blob -> reason no_marker
    def test_no_marker(self):
        dec = self.ctl.decide([OPP, OWN], [], 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["reason"], "no_marker")
        self.assertEqual(dec["state"], "IDLE")

    # 6. two markers -> the one nearest the ball wins
    def test_two_markers_picks_nearest(self):
        far_m = blob("marker", 0.1, 0.5)
        near_m = blob("marker", 0.85, 0.5)
        dec = self.ctl.decide([far_m, near_m], [(9.9, frozenset({"SOUTH"}))], 10.0, True,
                              ball={"x": 0.9, "y": 0.5})
        self.assertAlmostEqual(dec["marker"]["x"], 0.85)
        self.assertAlmostEqual(dec["dist"], 0.05, places=6)
        self.assertEqual(dec["action"], "none")  # chosen marker is close to the ball

    # 7. gate_on_pitch=False -> passive regardless of geometry
    def test_gate_off_passthrough(self):
        dec = self.ctl.decide([MARKER], [], 10.0, False, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["state"], "IDLE")

    # 8a. stuck: frames flowing with zero presses for >6s and ball far -> escape switch
    def test_stuck_empty_presses_far(self):
        hist = idle_hist(80, 10.0)  # 8 s of frames, no buttons
        dec = self.ctl.decide([MARKER], hist, 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "switch")
        self.assertEqual(dec["reason"], "stuck")
        self.assertEqual(dec["state"], "STUCK")

    # 8b. completely empty history also counts as silent (radar.jsonl shadow mode)
    def test_stuck_empty_history(self):
        dec = self.ctl.decide([MARKER], [], 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "switch")
        self.assertEqual(dec["reason"], "stuck")

    # 8c. stuck band only (0.15 < dist <= 0.28): fires via STUCK, not DEFEND
    def test_stuck_band_only(self):
        dec = self.ctl.decide([MARKER], [], 10.0, True, ball={"x": 0.7, "y": 0.5})
        self.assertEqual(dec["action"], "switch")
        self.assertEqual(dec["reason"], "stuck")

    # 9. silent but ball close (dist <= stuck_dist) -> passive
    def test_silent_but_close_no_switch(self):
        dec = self.ctl.decide([MARKER], [], 10.0, True, ball={"x": 0.6, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["state"], "IDLE")

    # 10. rate cap: max_switch_per_min reached inside the window -> rate_limit
    def test_rate_limit(self):
        cfg = DefenseConfig(max_switch_per_min=25)
        ctl = DefenseController(cfg)
        for k in range(25):  # 25 legal switches, 1.3 s apart, inside one 60 s window
            dec = ctl.decide([MARKER], [], k * 1.3, True, ball={"x": 0.9, "y": 0.5})
            self.assertEqual(dec["action"], "switch")
        dec = ctl.decide([MARKER], [], 25 * 1.3, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["reason"], "rate_limit")

    # 11. cooldown resets on each switch: +1.19 s blocked, +1.21 s allowed
    def test_cooldown_reset(self):
        self.ctl.decide([MARKER], [], 10.0, True, ball={"x": 0.9, "y": 0.5})  # switch fires
        blocked = self.ctl.decide([MARKER], [], 11.19, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual((blocked["action"], blocked["reason"]), ("none", "cooldown"))
        free = self.ctl.decide([MARKER], [], 11.21, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(free["action"], "switch")  # last switch was still t=10.0

    # 12. state stays IDLE across a run of quiet frames
    def test_idle_sequence(self):
        for k in range(10):
            dec = self.ctl.decide([MARKER, OPP], [(9.9 + k * 0.1, frozenset({"SOUTH"}))],
                                  10.0 + k * 0.1, True, ball={"x": 0.55, "y": 0.5})
            self.assertEqual(dec["action"], "none")
            self.assertEqual(dec["state"], "IDLE")
            self.assertEqual(self.ctl.state, "IDLE")

    # 13. marker present but ball=None -> still passive
    def test_marker_without_ball(self):
        dec = self.ctl.decide([MARKER, OWN, OPP], idle_hist(80, 10.0), 10.0, True, ball=None)
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["state"], "IDLE")

    # 14. an LB press inside press_history counts for cooldown -> no instant re-switch
    def test_observed_lb_press_applies_cooldown(self):
        hist = [(9.5, frozenset({"LEFT_SHOULDER"})), (9.9, frozenset({"SOUTH"}))]
        dec = self.ctl.decide([MARKER], hist, 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "none")
        self.assertEqual(dec["reason"], "cooldown")

    # 15. radar not ok -> caller passes empty blobs -> no_marker / IDLE
    def test_radar_not_ok_empty_blobs(self):
        dec = self.ctl.decide([], [], 10.0, True, ball=None)
        self.assertEqual((dec["action"], dec["reason"], dec["state"]),
                         ("none", "no_marker", "IDLE"))

    # 16. press_history=None is tolerated (defensive)
    def test_none_press_history(self):
        dec = self.ctl.decide([MARKER], None, 10.0, True, ball={"x": 0.9, "y": 0.5})
        self.assertEqual(dec["action"], "switch")  # silent -> stuck switch

    # 17. decision dict always carries the full schema
    def test_output_schema(self):
        dec = self.ctl.decide([MARKER], [(9.9, frozenset({"SOUTH"}))], 10.0, True,
                              ball={"x": 0.9, "y": 0.5})
        self.assertEqual(set(dec), {"action", "reason", "state", "ball", "marker", "dist"})
        self.assertEqual(dec["ball"], {"x": 0.9, "y": 0.5})
        self.assertEqual(dec["marker"], {"x": 0.5, "y": 0.5})


if __name__ == "__main__":
    unittest.main(verbosity=2)
