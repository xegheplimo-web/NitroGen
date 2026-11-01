"""Unit tests for agent/stage_timings.py (GATE-B). All synthetic -- a fake
clock drives every duration; no game, no capture, no pad, no torch/cv2.
Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.stage_timings_test -v
    .venv/Scripts/python.exe agent/stage_timings_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import stage_timings as stm  # noqa: E402


class FakeClock:
    """Deterministic perf_counter: advanced manually between calls."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def adv(self, ms: float):
        self.now += ms / 1000.0


def _iteration(st, clk, gaps_ms):
    """One fake loop iteration: begin + the six runner ticks, `gaps_ms` = the
    wall time spent inside each stage in STAGES order."""
    st.begin()
    for name, ms in zip(stm.STAGES, gaps_ms):
        clk.adv(ms)
        st.tick(name)


class TestOffByDefault(unittest.TestCase):
    def test_disabled_is_noop(self):
        """enabled=False -> every hook is a no-op, no rows, no file."""
        clk = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            st = stm.StageTimer(enabled=False, out=td, clock=clk)
            st.begin()
            clk.adv(5)
            st.tick("capture")
            with st.stage("inference"):
                clk.adv(2)
            st.finish()
            self.assertEqual(st.rows, [])
            self.assertEqual(st.skipped, 0)
            self.assertFalse((Path(td) / "stage_timings.jsonl").exists())
            self.assertFalse(st.summary()["enabled"])

    def test_on_off_equivalence_same_path(self):
        """The identical instrumented sequence produces output only when ON."""
        clk = FakeClock()
        off = stm.StageTimer(enabled=False, clock=clk)
        _iteration(off, clk, [1, 2, 3, 4, 5, 6])
        off.finish()
        self.assertEqual(off.rows, [])
        on = stm.StageTimer(enabled=True, clock=clk)
        _iteration(on, clk, [1, 2, 3, 4, 5, 6])
        on.finish()
        self.assertEqual(len(on.rows), 1)
        self.assertTrue(on.rows[0]["complete"])
        self.assertEqual(on.rows[0]["inference"], 3.0)


class TestTimings(unittest.TestCase):
    def test_stage_durations_and_other(self):
        """Each tick closes its stage; the loop tail lands in 'other'."""
        clk = FakeClock()
        st = stm.StageTimer(enabled=True, clock=clk)
        st.begin()
        clk.adv(4); st.tick("capture")
        clk.adv(6); st.tick("preprocess")
        clk.adv(2); st.tick("inference")
        clk.adv(3); st.tick("radar")
        clk.adv(1); st.tick("pad")
        clk.adv(5); st.tick("log")
        clk.adv(62)                     # rate-limit sleep + tail -> other
        st.begin()                      # commits the row
        row = st.rows[0]
        self.assertEqual(row["capture"], 4.0)
        self.assertEqual(row["preprocess"], 6.0)
        self.assertEqual(row["inference"], 2.0)
        self.assertEqual(row["radar"], 3.0)
        self.assertEqual(row["pad"], 1.0)
        self.assertEqual(row["log"], 5.0)
        self.assertEqual(row["other"], 62.0)
        self.assertEqual(row["total"], 83.0)
        self.assertTrue(row["complete"])

    def test_context_manager_stage(self):
        """with st.stage(name) measures exactly the wrapped block."""
        clk = FakeClock()
        st = stm.StageTimer(enabled=True, clock=clk)
        st.begin()
        with st.stage("capture"):
            clk.adv(7)
        with st.stage("inference"):
            clk.adv(2)
        st.finish()
        self.assertEqual(st.rows[0]["capture"], 7.0)
        self.assertEqual(st.rows[0]["inference"], 2.0)
        self.assertFalse(st.rows[0]["complete"])

    def test_skipped_iterations_counted_not_written(self):
        """begin()->begin() with no tick = a skipped (all-continue) iteration."""
        clk = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            st = stm.StageTimer(enabled=True, out=td, clock=clk)
            st.begin(); clk.adv(50)       # unfocused iteration: continue'd
            st.begin(); clk.adv(50)       # another one
            _iteration(st, clk, [1, 1, 1, 1, 1, 1])
            st.finish()
            self.assertEqual(st.skipped, 2)
            self.assertEqual(len(st.rows), 1)
            lines = (Path(td) / "stage_timings.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)   # only the real iteration wrote

    def test_incomplete_row_not_complete(self):
        """An off-pitch iteration carries the stages that ran, flagged."""
        clk = FakeClock()
        st = stm.StageTimer(enabled=True, clock=clk)
        st.begin()
        clk.adv(4); st.tick("capture")
        clk.adv(6); st.tick("preprocess")   # then `continue` (not on pitch)
        _iteration(st, clk, [1, 1, 1, 1, 1, 1])
        st.finish()
        self.assertFalse(st.rows[0]["complete"])
        self.assertNotIn("inference", st.rows[0])
        self.assertTrue(st.rows[1]["complete"])

    def test_summary_percentiles(self):
        clk = FakeClock()
        st = stm.StageTimer(enabled=True, clock=clk)
        for i in range(10):
            _iteration(st, clk, [float(i + 1), 2, 3, 4, 5, 6])
        rep = st.finish()
        cap = rep["stages"]["capture"]
        self.assertEqual(cap["n"], 10)
        self.assertEqual(cap["p50_ms"], 5.5)
        self.assertEqual(cap["p95_ms"], 9.55)
        self.assertEqual(rep["complete_rows"], 10)
        self.assertEqual(rep["stages"]["total"]["p50_ms"], 25.5)


class TestRunnerWiring(unittest.TestCase):
    def test_play_bc_pad_flag_patch(self):
        """Source-level wiring check (play_bc_pad can't import w/o the game
        stack): the flag exists and the loop carries the six stage ticks."""
        src = (REPO / "agent" / "play_bc_pad.py").read_text(encoding="utf-8")
        self.assertIn('"--stage-timing"', src)
        self.assertIn("StageTimer", src)
        self.assertEqual(src.count("st.tick("), len(stm.STAGES))
        for name in stm.STAGES:
            self.assertIn(f'st.tick("{name}")', src)
        self.assertEqual(src.count("st.begin()"), 1)


if __name__ == "__main__":
    unittest.main()
