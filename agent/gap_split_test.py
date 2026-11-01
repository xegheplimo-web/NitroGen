"""Unit tests for agent/gap_split.py (job T-110). Pure synthetic timelines --
no files, no torch, no cv2:

    .venv/Scripts/python.exe -m unittest agent.gap_split_test -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import gap_split as gs  # noqa: E402


def _tl(sid: str, t) -> dict:
    return {"session_id": sid, "t": [float(x) for x in t]}


class TestGapSplit(unittest.TestCase):
    def test_middle_anchor_exact_gap(self):
        # 901 rows at 1 s spacing (duration 900 s); middle 10% span = [405,495];
        # the 90 s margins eat (315,405) + (495,585) -> exact 90 s gaps.
        res = gs.gap_split([_tl("s", range(901))], val_frac=0.10, gap_s=90.0)
        self.assertTrue(res["ok"], res.get("reason"))
        self.assertEqual(res["val_session"], "s")
        self.assertEqual(res["val"]["s"], list(range(405, 496)))
        self.assertEqual(res["train"]["s"], list(range(0, 316)) + list(range(585, 901)))
        self.assertEqual(res["dropped"]["s"], list(range(316, 405)) + list(range(496, 585)))
        # rows at exactly +/-90 s of the span edge are kept (gap satisfied at equality)
        self.assertAlmostEqual(res["proof"]["left_gap_s"], 90.0)
        self.assertAlmostEqual(res["proof"]["right_gap_s"], 90.0)
        self.assertAlmostEqual(res["proof"]["min_gap_s"], 90.0)

    def test_val_span_is_contiguous(self):
        res = gs.gap_split([_tl("s", range(2000))], val_frac=0.10, gap_s=90.0)
        self.assertTrue(res["ok"], res.get("reason"))
        v = res["val"]["s"]
        self.assertEqual(v, list(range(v[0], v[-1] + 1)))
        self.assertEqual(res["val_span_s"], [899.55, 1099.45])

    def test_second_timeline_fully_train(self):
        res = gs.gap_split([_tl("a", range(500)), _tl("b", range(300))],
                           val_frac=0.20, gap_s=60.0, val_session="a")
        self.assertTrue(res["ok"], res.get("reason"))
        self.assertEqual(res["train"]["b"], list(range(300)))
        self.assertEqual(res["val"].get("b"), [])
        self.assertEqual(res["val_session"], "a")

    def test_default_host_is_longest_duration(self):
        res = gs.gap_split([_tl("short", range(100)), _tl("long", range(2000))],
                           val_frac=0.10, gap_s=90.0)
        self.assertTrue(res["ok"], res.get("reason"))
        self.assertEqual(res["val_session"], "long")

    def test_tail_anchor(self):
        # duration 900 s -> tail 10% = [810,900]; right margin hits nothing.
        res = gs.gap_split([_tl("s", range(901))], val_frac=0.10, gap_s=90.0,
                           anchor="tail")
        self.assertTrue(res["ok"], res.get("reason"))
        self.assertEqual(res["val"]["s"], list(range(810, 901)))
        self.assertAlmostEqual(res["proof"]["left_gap_s"], 90.0)
        self.assertIsNone(res["proof"]["right_gap_s"])

    def test_infeasible_when_session_too_short(self):
        # 99 s of data cannot host a 10% span plus two 90 s margins.
        res = gs.gap_split([_tl("s", range(100))], val_frac=0.10, gap_s=90.0)
        self.assertFalse(res["ok"])
        self.assertIn("reason", res)

    def test_infeasible_when_no_train_remains(self):
        # 181 s: an 18 s middle span survives but the margins consume every
        # train row on both sides.
        res = gs.gap_split([_tl("s", range(181))], val_frac=0.10, gap_s=90.0)
        self.assertFalse(res["ok"])

    def test_sparse_timestamps(self):
        # t sampled every ~0.067 s like the real recorders.
        t = [k * 0.067 for k in range(2000)]
        res = gs.gap_split([_tl("s", t)], val_frac=0.10, gap_s=9.0)
        self.assertTrue(res["ok"], res.get("reason"))
        v = res["val"]["s"]
        self.assertGreater(len(v), 0)
        vt0, vt1 = t[v[0]], t[v[-1]]
        for k in res["train"]["s"]:
            self.assertTrue(t[k] <= vt0 - 9.0 + 1e-9 or t[k] >= vt1 + 9.0 - 1e-9,
                            f"train row t={t[k]} inside the 9 s margin")

    def test_deterministic(self):
        tls = [_tl("a", range(500)), _tl("b", range(1500))]
        r1 = gs.gap_split(tls, val_frac=0.10, gap_s=90.0)
        r2 = gs.gap_split(tls, val_frac=0.10, gap_s=90.0)
        self.assertEqual(r1, r2)

    def test_output_vocabulary_is_train_val_dropped(self):
        # The splitter only ever emits train/val/dropped -- there is no path by
        # which a caller's holdout timeline could leak into either live split
        # unless it was passed in; here we just pin the output vocabulary.
        res = gs.gap_split([_tl("s", range(1000))], val_frac=0.10, gap_s=90.0)
        self.assertEqual(set(res["train"]) | set(res["val"]) | set(res["dropped"]),
                         {"s"})

    def test_bad_anchor_rejected(self):
        with self.assertRaises(ValueError):
            gs.gap_split([_tl("s", range(1000))], anchor="random")

    def test_missing_val_session_rejected(self):
        res = gs.gap_split([_tl("s", range(1000))], val_session="nope")
        self.assertFalse(res["ok"])

    def test_eval_rows_compaction(self):
        res = gs.gap_split([_tl("a", range(901)), _tl("b", range(300))],
                           val_frac=0.10, gap_s=90.0, val_session="a")
        rows = gs.eval_rows(res)
        self.assertEqual(rows, [{"session_id": "a", "row_start": 405,
                                 "row_end": 496}])


class TestSplitReport(unittest.TestCase):
    def test_rule_text_documents_gap(self):
        res = gs.gap_split([_tl("s", range(1000))], val_frac=0.10, gap_s=90.0)
        self.assertIn("90", res["rule"])
        self.assertEqual(res["method"], "gap")
        self.assertEqual(res["gap_s"], 90.0)
        self.assertEqual(res["anchor"], "middle")


if __name__ == "__main__":
    unittest.main()
