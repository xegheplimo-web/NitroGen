"""Golden-replay tests for the FC-P0 functional-core split (offline, no game needed).

Replays recorded runs through agent/play_core.py and asserts the regenerated
decisions/pad stream match the recorded golden logs:

  G-DC     dc_log.jsonl is rebuilt from radar.jsonl + the policy stream — >=99% of
           frames must carry the same (action, reason).
  G-Golden episode.jsonl is rebuilt from probs.jsonl + radar.jsonl — >=99% of
           frames must carry the same pad state (button SET + triggers + stick
           within input-quantization tolerance).

The s3dc1 record was produced by radar.py @bcfa443 (pre-D-31 pick_ball), so the
harness replays the legacy ball pick; see golden_replay.pick_ball_for_record.

    .venv/Scripts/python.exe -m unittest agent.golden_replay_test -v
    .venv/Scripts/python.exe agent/golden_replay_test.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import golden_replay as gr
    from agent.play_core import CoreConfig
except ImportError:  # direct run from agent/
    import golden_replay as gr
    from play_core import CoreConfig

REPO = Path(__file__).resolve().parents[1]
S3DC1 = REPO / "out" / "fc" / "pad_run_s3_dc1"
KB2V1_GATE = REPO / "out" / "fc" / "pad_gate_kb2v1"
KB2V1_RUN2 = REPO / "out" / "fc" / "pad_run_kb2v1_2"

HAVE_S3DC1 = (S3DC1 / "episode.jsonl").exists() and (S3DC1 / "radar.jsonl").exists()
HAVE_KB2V1 = (KB2V1_GATE / "episode.jsonl").exists() and (KB2V1_GATE / "probs.jsonl").exists()
HAVE_KB2V1_2 = (KB2V1_RUN2 / "episode.jsonl").exists() and (KB2V1_RUN2 / "probs.jsonl").exists()


class TestHelpers(unittest.TestCase):
    def test_load_jsonl_and_record(self):
        if not HAVE_S3DC1:
            self.skipTest("s3dc1 record not present")
        rec = gr.load_record(S3DC1)
        self.assertEqual(len(rec.episode), 6404)
        self.assertEqual(len(rec.episode), len(rec.probs))
        self.assertEqual(len(rec.episode), len(rec.radar))
        self.assertEqual(len(rec.episode), len(rec.dc_log))
        self.assertEqual(rec.meta["btn_min_hold"], 2)
        self.assertEqual(rec.meta["stick_ema"], 0.4)

    def test_pick_ball_legacy_rejects_non_own(self):
        blobs = [{"cls": "opp", "x": 0.5, "y": 0.5, "area": 6, "r": 200, "g": 30, "b": 30}]
        self.assertIsNone(gr.pick_ball_legacy(blobs))

    def test_pick_ball_legacy_smallest_bright_own(self):
        blobs = [
            {"cls": "own", "x": 0.3, "y": 0.3, "area": 20, "r": 200, "g": 200, "b": 200},
            {"cls": "own", "x": 0.4, "y": 0.4, "area": 20, "r": 200, "g": 200, "b": 200},
            {"cls": "own", "x": 0.5, "y": 0.5, "area": 20, "r": 200, "g": 200, "b": 200},
            {"cls": "own", "x": 0.6, "y": 0.6, "area": 20, "r": 200, "g": 200, "b": 200},
            {"cls": "own", "x": 0.55, "y": 0.55, "area": 6, "r": 220, "g": 220, "b": 220},
        ]
        ball = gr.pick_ball_legacy(blobs)
        self.assertEqual((ball["x"], ball["y"]), (0.55, 0.55))

    def test_compare_pad_set_vs_order(self):
        cmd = gr.PadRow(buttons=["EAST", "SOUTH"], lt=0, rt=255, lx=0.3, ly=-0.3)
        row = {"buttons": ["SOUTH", "EAST"], "lt": 0, "rt": 255, "lx": 0.3, "ly": -0.3}
        ok, diffs = gr.compare_pad(row, cmd, stick_tol=0.002)
        self.assertTrue(ok, diffs)  # same pad state, order is not pad state
        row2 = dict(row, buttons=["SOUTH"])
        ok, diffs = gr.compare_pad(row2, cmd, stick_tol=0.002)
        self.assertFalse(ok)
        self.assertIn("buttons", diffs)


@unittest.skipUnless(HAVE_S3DC1, "out/fc/pad_run_s3_dc1 not present")
class TestS3DC1Golden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = gr.load_record(S3DC1)

    def test_ball_field_reproduced_exactly(self):
        """pick_ball_legacy over radar.jsonl must reproduce dc_log's ball field —
        the deterministic perception input to every DC decision (0% tolerance)."""
        mode = gr.pick_ball_for_record(self.rec)
        self.assertEqual(mode, "legacy")
        bad = 0
        for r, d in zip(self.rec.radar, self.rec.dc_log):
            ball = gr.pick_ball_legacy(r["blobs"]) if r["ok"] else None
            got = {"x": ball["x"], "y": ball["y"]} if ball else None
            if got != d["ball"]:
                bad += 1
        self.assertEqual(bad, 0)

    def test_dc_replay_matches_99pct(self):
        """G-DC: rebuilt DC decisions match dc_log action+reason on >=99% frames."""
        rep = gr.replay_dc(self.rec)
        self.assertGreaterEqual(rep["match_pct"], 99.0,
                                f"dc mismatches: {rep['bad'][:10]}")

    def test_pad_replay_matches_99pct(self):
        """G-Golden: rebuilt pad stream matches episode.jsonl on >=99% frames."""
        rep = gr.replay_pad(self.rec)
        self.assertGreaterEqual(rep["match_pct"], 99.0,
                                f"pad mismatches: {rep['bad'][:10]}")

    def test_pad_replay_field_rates(self):
        """Field-level sanity: triggers exact, buttons/held near-exact."""
        rep = gr.replay_pad(self.rec)
        n = rep["n"]
        self.assertLess(rep["field_mismatches"]["buttons"], n * 0.01)
        self.assertLess(rep["field_mismatches"]["held"], n * 0.01)
        self.assertEqual(rep["field_mismatches"]["triggers"], 0)


@unittest.skipUnless(HAVE_KB2V1, "out/fc/pad_gate_kb2v1 not present")
class TestKb2v1GateGolden(unittest.TestCase):
    def test_pad_replay_matches_99pct_no_dc(self):
        rec = gr.load_record(KB2V1_GATE)
        rep = gr.replay_pad(rec)
        self.assertGreaterEqual(rep["match_pct"], 99.0,
                                f"pad mismatches: {rep['bad'][:10]}")


@unittest.skipUnless(HAVE_KB2V1_2, "out/fc/pad_run_kb2v1_2 not present")
class TestKb2v1Run2Golden(unittest.TestCase):
    def test_pad_replay_matches_99pct_no_dc(self):
        rec = gr.load_record(KB2V1_RUN2)
        rep = gr.replay_pad(rec)
        self.assertGreaterEqual(rep["match_pct"], 99.0,
                                f"pad mismatches: {rep['bad'][:10]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
