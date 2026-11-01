"""Unit tests for agent/actuator_test.py (job fcp0). Stdlib unittest only — the module's
analysis core is pure stdlib so these run without Windows/cv2/vgamepad:

    .venv/Scripts/python.exe -m unittest agent.actuator_test_test -v   (from repo root)
    .venv/Scripts/python.exe agent/actuator_test_test.py               (or directly)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import actuator_test as at
except ImportError:  # direct run from agent/
    import actuator_test as at


def marker_blob(x, y):
    return {"cls": "marker", "x": x, "y": y, "area": 20, "r": 230, "g": 170, "b": 0}


def sample(t, mx=None, my=None, ball=True, ok=True):
    """One radar sample dict in the shape the harness stores."""
    return {"t": t, "ok": ok,
            "marker": ({"x": mx, "y": my} if mx is not None else None),
            "ball": ({"x": 0.5, "y": 0.5} if ball else None)}


class TestPickMarker(unittest.TestCase):
    def test_picks_nearest_ball(self):
        blobs = [marker_blob(0.1, 0.1), marker_blob(0.9, 0.9), {"cls": "own", "x": 0.5, "y": 0.5}]
        m = at.pick_marker(blobs, ball={"x": 0.85, "y": 0.85})
        self.assertEqual((m["x"], m["y"]), (0.9, 0.9))

    def test_no_marker_none(self):
        self.assertIsNone(at.pick_marker([{"cls": "own", "x": 0.5, "y": 0.5}]))
        self.assertIsNone(at.pick_marker([], ball={"x": 0.5, "y": 0.5}))
        self.assertIsNone(at.pick_marker(None))

    def test_no_ball_takes_first(self):
        m = at.pick_marker([marker_blob(0.3, 0.4), marker_blob(0.9, 0.9)], ball=None)
        self.assertEqual((m["x"], m["y"]), (0.3, 0.4))


class TestWindowMedian(unittest.TestCase):
    def test_median_of_window(self):
        samples = [sample(0.0, 0.50, 0.50), sample(0.1, 0.52, 0.50), sample(0.2, 0.48, 0.50)]
        med = at.window_median(samples, 1.2, (-1.3, -0.3))  # covers t in [-0.1, 0.9]
        self.assertIsNotNone(med)
        self.assertAlmostEqual(med["x"], 0.50, places=4)

    def test_empty_window_none(self):
        med = at.window_median([sample(0.0, 0.5, 0.5)], 10.0, (-1.3, -0.3))
        self.assertIsNone(med)

    def test_marker_less_samples_ignored(self):
        samples = [sample(0.0, None), sample(0.05, 0.4, 0.4)]
        med = at.window_median(samples, 1.0, (-1.3, -0.3))
        self.assertEqual((med["x"], med["y"]), (0.4, 0.4))


class TestL3Evaluate(unittest.TestCase):
    def _samples(self, before_xy, after_xy, t_cmd=10.0, n=20):
        """Synthetic track: marker sits at before_xy until t_cmd, then jumps to after_xy."""
        out = []
        for k in range(n):
            t = t_cmd - 1.5 + k * (4.0 / (n - 1))  # -1.5 .. +2.5 around t_cmd
            xy = before_xy if t < t_cmd else after_xy
            out.append(sample(t, xy[0], xy[1]))
        return out

    def test_clear_switch_responds(self):
        l3 = at.l3_evaluate(self._samples((0.2, 0.5), (0.8, 0.5)), t_cmd=10.0)
        self.assertTrue(l3["responded"])
        self.assertGreater(l3["jump"], at.JUMP_THRESH)

    def test_small_drift_no_response(self):
        l3 = at.l3_evaluate(self._samples((0.4, 0.5), (0.45, 0.52)), t_cmd=10.0)
        self.assertFalse(l3["responded"])

    def test_single_flicker_ignored(self):
        """One displaced sample inside the after window must not pass the median."""
        s = self._samples((0.3, 0.5), (0.32, 0.5))
        s[14]["marker"] = {"x": 0.95, "y": 0.9}  # one flicker far away
        l3 = at.l3_evaluate(s, t_cmd=10.0)
        self.assertFalse(l3["responded"])

    def test_missing_marker_unevaluable(self):
        s = [sample(t, None) for t in (8.7, 9.0, 10.7, 11.0, 12.0)]
        l3 = at.l3_evaluate(s, t_cmd=10.0)
        self.assertIsNone(l3["responded"])
        self.assertEqual(l3["evaluable"], False)


class TestSchedule(unittest.TestCase):
    def test_counts_and_interleave(self):
        sch = at.build_schedule(holds=(200, 300, 500), reps=10, n_controls=15)
        presses = [s for s in sch if s["kind"] == "press"]
        controls = [s for s in sch if s["kind"] == "control"]
        self.assertEqual(len(presses), 30)
        self.assertEqual(len(controls), 15)
        for h in (200, 300, 500):
            self.assertEqual(sum(1 for p in presses if p["hold_ms"] == h), 10)
        # controls are interleaved (not a tail block): first 6 trials contain a control
        self.assertIn("control", [s["kind"] for s in sch[:6]])

    def test_deterministic(self):
        self.assertEqual(at.build_schedule(), at.build_schedule())


class TestBotProcesses(unittest.TestCase):
    ROWS = [
        {"ProcessId": 100, "CommandLine": "python -u agent\\play_bc_pad.py --policy x.pt"},
        {"ProcessId": 200, "CommandLine": "python -m agent.auto_train --poll 600"},
        {"ProcessId": 300, "CommandLine": "powershell Get-CimInstance Win32_Process auto_train"},  # the probe itself
        {"ProcessId": 400, "CommandLine": "python agent\\actuator_test.py"},                       # self
        {"ProcessId": 500, "CommandLine": "C:\\git\\bash.exe -c ls"},
    ]

    def test_flags_bot_loops(self):
        hits = at._bot_processes(self.ROWS, self_pid=400)
        pids = {h["ProcessId"] for h in hits}
        self.assertIn(100, pids)
        self.assertIn(200, pids)

    def test_ignores_self_and_probe(self):
        hits = at._bot_processes(self.ROWS, self_pid=400)
        pids = {h["ProcessId"] for h in hits}
        self.assertNotIn(400, pids)   # own pid
        self.assertNotIn(300, pids)   # the probe cmdline mentioning a pattern
        self.assertNotIn(500, pids)


class TestSummarize(unittest.TestCase):
    def _rec(self, kind="press", hold=200, l2=True, responded=True, jump=0.5):
        return {"kind": kind, "hold_ms": hold,
                "l1_command_issued": True,
                "l2_vigem_submitted": (l2 if kind == "press" else None),
                "l3": {"responded": responded, "evaluable": responded is not None,
                       "jump": jump}}

    def test_all_pass(self):
        recs = [self._rec(hold=h) for h in (200, 300, 500)] * 10
        recs += [self._rec(kind="control", hold=None, responded=False, jump=0.02) for _ in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "PASS")
        self.assertEqual(s["response_rate"], 1.0)
        self.assertEqual(s["control_rate"], 0.0)
        self.assertEqual(s["best_hold_ms"], 200)

    def test_l2_failure_fails_layer2(self):
        recs = [self._rec(l2=False, responded=None, jump=None) for _ in range(30)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "FAIL_L2")
        self.assertEqual(s["layer_broken"], "L2")

    def test_background_equal_fails_l3(self):
        """Press response ~= control rate -> game not responding (layer 3)."""
        recs = [self._rec(responded=(k % 5 == 0)) for k in range(30)]
        recs += [self._rec(kind="control", hold=None, responded=(k % 5 == 0), jump=0.4)
                 for k in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "FAIL_L3")
        self.assertEqual(s["layer_broken"], "L3")

    def test_partial(self):
        recs = [self._rec(responded=(k % 3 == 0)) for k in range(30)]  # ~33%
        recs += [self._rec(kind="control", hold=None, responded=False, jump=0.01)
                 for _ in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "PARTIAL")

    def test_unevaluable_excluded(self):
        recs = [self._rec(responded=True) for _ in range(25)]
        recs += [self._rec(responded=None, jump=None) for _ in range(5)]
        s = at.summarize(recs)
        self.assertEqual(s["evaluable_press"], 25)
        self.assertEqual(s["verdict"], "PASS")

    def test_per_hold_table(self):
        recs = [self._rec(hold=200, responded=False, jump=0.01) for _ in range(10)]
        recs += [self._rec(hold=300, responded=True) for _ in range(10)]
        recs += [self._rec(hold=500, responded=True) for _ in range(10)]
        s = at.summarize(recs)
        self.assertEqual(s["per_hold"]["200"]["rate"], 0.0)
        self.assertEqual(s["per_hold"]["500"]["rate"], 1.0)


class TestReportIO(unittest.TestCase):
    def test_writes_json_and_md(self):
        import json
        import tempfile
        recs = [{"kind": "press", "hold_ms": 200, "l1_command_issued": True,
                 "l2_vigem_submitted": True, "l3": {"responded": True, "evaluable": True, "jump": 0.5}}]
        with tempfile.TemporaryDirectory() as td:
            pj, pm = at.write_report(Path(td), {"note": "t"}, recs, at.summarize(recs))
            self.assertTrue(pj.exists() and pm.exists())
            data = json.loads(pj.read_text(encoding="utf-8"))
            self.assertEqual(len(data["records"]), 1)
            self.assertIn("verdict", data["summary"])
            self.assertIn("200", pm.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
