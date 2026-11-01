"""Unit tests for agent/phase_button_stats.py (job fcp0-T2). Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.phase_button_stats_test -v   (from repo root)
    .venv/Scripts/python.exe agent/phase_button_stats_test.py               (or directly)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import phase_button_stats as pbs
except ImportError:  # direct run from agent/
    import phase_button_stats as pbs


def own_blob(x, y):
    return {"cls": "own", "x": x, "y": y, "area": 20, "r": 200, "g": 200, "b": 200}


def radar_row(i, t, ball_x=None, own=(), ok=True):
    return {"i": i, "t": t, "ok": ok, "n": len(own) + (1 if ball_x is not None else 0),
            "blobs": list(own),
            "ball": ({"x": ball_x, "y": 0.5} if ball_x is not None else None)}


def ep_row(i, t, buttons=(), rt=0):
    return {"i": i, "t": t, "buttons": list(buttons), "held": [], "lt": 0, "rt": rt,
            "lx": 0.0, "ly": 0.0, "gate": 1, "lat_ms": 1.0}


class TestOwnGoalSide(unittest.TestCase):
    def test_gk_left(self):
        own = [own_blob(0.05, 0.5), own_blob(0.6, 0.3), own_blob(0.7, 0.7)]
        self.assertEqual(pbs.own_goal_side(own), "left")

    def test_gk_right(self):
        own = [own_blob(0.95, 0.5), own_blob(0.4, 0.3)]
        self.assertEqual(pbs.own_goal_side(own), "right")

    def test_no_own_blobs(self):
        self.assertIsNone(pbs.own_goal_side([]))
        self.assertIsNone(pbs.own_goal_side(None))


class TestPhaseOf(unittest.TestCase):
    def test_ball_far_side_is_attack(self):
        # own goal left -> attacking right: ball x>0.5 = ATTACK
        self.assertEqual(pbs.phase_of({"x": 0.8, "y": 0.5}, "left"), "ATTACK")
        self.assertEqual(pbs.phase_of({"x": 0.2, "y": 0.5}, "left"), "DEFENSE")

    def test_mirrored(self):
        self.assertEqual(pbs.phase_of({"x": 0.2, "y": 0.5}, "right"), "ATTACK")
        self.assertEqual(pbs.phase_of({"x": 0.8, "y": 0.5}, "right"), "DEFENSE")

    def test_unknown_when_missing(self):
        self.assertEqual(pbs.phase_of(None, "left"), "UNKNOWN")
        self.assertEqual(pbs.phase_of({"x": 0.9, "y": 0.5}, None), "UNKNOWN")


class TestRisingEdges(unittest.TestCase):
    def test_edges_count_presses_not_held(self):
        rows = [ep_row(1, 0.0, ()), ep_row(2, 0.1, ("SOUTH",)), ep_row(3, 0.2, ("SOUTH",)),
                ep_row(4, 0.3, ()), ep_row(5, 0.4, ("SOUTH",))]
        self.assertEqual(pbs.count_edges(rows, "SOUTH"), 2)

    def test_edge_across_time_gap_ignored(self):
        rows = [ep_row(1, 0.0, ("SOUTH",)), ep_row(2, 30.0, ("SOUTH",))]
        self.assertEqual(pbs.count_edges(rows, "SOUTH"), 1)  # gap -> treat as release+press once

    def test_rt_uses_analog(self):
        rows = [ep_row(1, 0.0, (), rt=0), ep_row(2, 0.1, (), rt=255), ep_row(3, 0.2, (), rt=0)]
        self.assertEqual(pbs.count_edges(rows, "RIGHT_TRIGGER"), 1)


class TestAnalyzeRows(unittest.TestCase):
    def setUp(self):
        # own goal left; ball x 0.8 -> ATTACK on even i, ball x 0.2 -> DEFENSE on odd i
        gk = own_blob(0.05, 0.5)
        self.ep = []
        self.rd = []
        for i in range(1, 101):
            t = i * 0.1
            attacking = (i % 2 == 0)
            btns = []
            if attacking and i % 4 == 0:
                btns.append("SOUTH")     # 25 SOUTH frames on attack frames
            if not attacking and i % 10 == 1:
                btns.append("SOUTH")     # 5 SOUTH frames on defense frames
            if attacking and i % 10 == 0:
                btns.append("EAST")      # 5 EAST on attack
            self.ep.append(ep_row(i, t, btns, rt=255 if attacking else 0))
            self.rd.append(radar_row(i, t, ball_x=(0.8 if attacking else 0.2), own=[gk]))

    def test_phase_split(self):
        st = pbs.analyze_rows(self.ep, self.rd)
        self.assertEqual(st["phases"]["ATTACK"]["frames"], 50)
        self.assertEqual(st["phases"]["DEFENSE"]["frames"], 50)
        self.assertEqual(st["phases"]["UNKNOWN"]["frames"], 0)

    def test_rates(self):
        st = pbs.analyze_rows(self.ep, self.rd)
        atk = st["phases"]["ATTACK"]["buttons"]["SOUTH"]
        dfn = st["phases"]["DEFENSE"]["buttons"]["SOUTH"]
        self.assertEqual(atk["frames_pressed"], 25)
        self.assertAlmostEqual(atk["duty"], 0.5, places=4)
        self.assertEqual(dfn["frames_pressed"], 10)
        self.assertAlmostEqual(dfn["duty"], 0.2, places=4)
        rt = st["phases"]["ATTACK"]["buttons"]["RIGHT_TRIGGER"]
        self.assertAlmostEqual(rt["duty"], 1.0, places=4)

    def test_duration_and_ppm(self):
        st = pbs.analyze_rows(self.ep, self.rd)
        self.assertGreater(st["duration_s"], 9.0)
        self.assertIn("presses_per_min", st["phases"]["ATTACK"]["buttons"]["SOUTH"])

    def test_radar_not_ok_counts_unknown(self):
        rd = [dict(r, ok=False, blobs=[], ball=None) for r in self.rd]
        st = pbs.analyze_rows(self.ep, rd)
        self.assertEqual(st["phases"]["UNKNOWN"]["frames"], 100)


class TestPropose(unittest.TestCase):
    def test_threshold_table_shape(self):
        st = {"phases": {p: {"frames": 10, "buttons": {
            "SOUTH": {"duty": 0.4, "presses_per_min": 30.0, "duty_p95_win": 0.8, "ppm_p95_win": 60.0},
            "EAST": {"duty": 0.1, "presses_per_min": 5.0, "duty_p95_win": 0.3, "ppm_p95_win": 12.0},
            "RIGHT_TRIGGER": {"duty": 0.9, "presses_per_min": 2.0, "duty_p95_win": 1.0, "ppm_p95_win": 4.0},
        }} for p in ("ATTACK", "DEFENSE", "UNKNOWN")}, "duration_s": 100.0}
        prop = pbs.propose(st)
        self.assertIn("ATTACK", prop)
        self.assertIn("SOUTH", prop["ATTACK"])
        row = prop["ATTACK"]["SOUTH"]
        self.assertIn("duty_spam", row)
        self.assertIn("ppm_spam", row)
        self.assertGreater(row["duty_spam"], 0)
        self.assertGreater(row["ppm_spam"], 0)

    def test_render_md_mentions_assumptions_and_run(self):
        res = {"run": "demo_run", "ok": True,
               "stats": {"frames": 10, "phases": {"ATTACK": {"frames": 10, "seconds": 50.0, "buttons": {
                   "SOUTH": {"frames_pressed": 5, "duty": 0.5, "edges": 3, "presses_per_min": 30.0,
                              "duty_p95_win": 0.9, "ppm_p95_win": 50.0},
                   "EAST": {"frames_pressed": 1, "duty": 0.1, "edges": 1, "presses_per_min": 5.0},
                   "RIGHT_TRIGGER": {"frames_pressed": 9, "duty": 0.9, "edges": 2,
                                      "presses_per_min": 2.0}}}},
                        "duration_s": 60.0, "own_goal": {"left": 10, "right": 0, "none": 0}},
               "phase_log": {"rows": 0, "presses": 0, "note": "-"},
               "propose": {"ATTACK": {"SOUTH": {"duty_spam": 0.9, "ppm_spam": 50.0}}}}
        md = pbs.render_md([res])
        self.assertIn("demo_run", md)
        self.assertIn("heuristic", md.lower())
        self.assertIn("ATTACK", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
