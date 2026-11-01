"""Unit tests for agent/overlay_extract/quality.py (T-117). Synthetic only:

    .venv/Scripts/python.exe -m unittest agent.overlay_extract.quality_test -v
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

try:
    from agent.overlay_extract.core import BUTTONS, UNKNOWN, temporal_events
    from agent.overlay_extract.quality import (_scores, diagnostics, evaluate,
                                               split_manifest, validate_segments)
    from agent.overlay_extract.storage import write_jsonl
    from agent.overlay_extract.core_test import build_fixture, measured
except ImportError:  # discovered as overlay_extract.* (agent/ on sys.path)
    from overlay_extract.core import BUTTONS, UNKNOWN, temporal_events  # type: ignore
    from overlay_extract.quality import (_scores, diagnostics, evaluate,  # type: ignore
                                         split_manifest, validate_segments)
    from overlay_extract.storage import write_jsonl  # type: ignore
    from overlay_extract.core_test import build_fixture, measured  # type: ignore


class TestDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_diagnostics_do_not_admit_missing_controls(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "partially-observed.jsonl"
            write_jsonl(source, [measured(self.fixture, i) for i in range(10)])
            report = diagnostics(source)
        self.assertGreater(report["readable_seconds_not_ground_truth"], 0)
        self.assertEqual(report["fully_observed_intervals"], [])
        self.assertEqual(report["verified_clean_hours"], 0)
        self.assertFalse(report["ground_truth_evaluated"])

    def test_complete_control_intervals_exclude_unknown_gaps(self):
        rows = [measured(self.fixture, i) for i in range(10)]
        for i, row in enumerate(rows):
            for button in BUTTONS:
                row["button_states"][button] = "RELEASED"  # schema-only synthetic state
                row["validity_mask"][button] = True
            if i == 5:
                row["button_states"]["Y"] = UNKNOWN
                row["validity_mask"]["Y"] = False
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "known-test-states.jsonl"
            write_jsonl(path, rows)
            report = diagnostics(path)
        self.assertEqual(len(report["fully_observed_intervals"]), 2)
        self.assertEqual(report["fully_observed_intervals"][0]["end_ms"], rows[4]["timestamp_ms"])
        self.assertEqual(report["fully_observed_intervals"][1]["start_ms"], rows[6]["timestamp_ms"])


class TestEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_scores_math(self):
        self.assertEqual(_scores(8, 1, 1), {"precision": 8/9, "recall": 8/9,
                                            "f1": 16/18, "tp": 8, "fp": 1, "fn": 1})
        self.assertIsNone(_scores(0, 0, 0)["f1"])

    def test_evaluation_requires_independent_human_labels(self):
        with self.assertRaisesRegex(ValueError, "manual labels"):
            evaluate(self.fixture["reference"], self.fixture["reference"], 33)

    def test_synthetic_evaluation_is_never_real_pass(self):
        rows = [measured(self.fixture, i) for i in range(96)]
        for before, after in zip(rows, rows[1:]):
            temporal_events(before, after)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "predicted.jsonl"
            write_jsonl(p, rows)
            report = evaluate(p, self.fixture["reference"], 33, allow_synthetic=True)
        self.assertGreaterEqual(report["button_f1"], .95)
        self.assertLess(report["analog_mae"], .03)
        self.assertTrue(report["synthetic_fixture"])
        self.assertFalse(report["passed"])

    def test_manual_reference_must_match_source_hash(self):
        prediction = measured(self.fixture, 8)
        prediction["video_sha256"] = "a" * 64
        truth = copy.deepcopy(prediction)
        truth["label_source"] = "manual"
        truth["evidence"] = {"annotator": "test-only", "video_sha256": "b" * 64,
                             "frame_sha256": "c" * 64}
        with tempfile.TemporaryDirectory() as td:
            pred_path, truth_path = Path(td) / "pred.jsonl", Path(td) / "truth.jsonl"
            write_jsonl(pred_path, [prediction])
            write_jsonl(truth_path, [truth])
            with self.assertRaisesRegex(ValueError, "same video SHA256"):
                evaluate(pred_path, truth_path, 33)


class TestSplits(unittest.TestCase):
    def test_exact_duplicate_sources_share_split(self):
        entries = [{"video_id": s, "status": "accepted", "content_hash": "same",
                    "duplicate_reviewed": True, "source_url": s} for s in ("a", "b")]
        result = split_manifest(entries)
        self.assertEqual(len({r["split"] for r in result["sources"]}), 1)

    def test_same_session_source_shares_split(self):
        # Session-level unit: distinct hashes under one source_url still land
        # in a single split (no frame-near leakage across train/val/test).
        entries = [{"video_id": s, "status": "accepted", "content_hash": h,
                    "duplicate_reviewed": True, "source_url": "session-1"}
                   for s, h in (("a", "h1"), ("b", "h2"), ("c", "h3"))]
        result = split_manifest(entries)
        self.assertEqual(len({r["split"] for r in result["sources"]}), 1)
        self.assertEqual(len({r["leakage_group"] for r in result["sources"]}), 1)

    def test_locked_holdout_preserved(self):
        entries = [{"video_id": "a", "status": "accepted", "content_hash": "one",
                    "duplicate_reviewed": True, "split": "test", "holdout_locked": True}]
        self.assertEqual(split_manifest(entries, "differentseed")["sources"][0]["split"], "test")

    def test_conflicting_holdouts_are_rejected(self):
        entries = [{"video_id": s, "status": "accepted", "content_hash": "same",
                    "duplicate_reviewed": True, "split": split, "holdout_locked": True}
                   for s, split in (("a", "train"), ("b", "test"))]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            split_manifest(entries)

    def test_unreviewed_reposts_are_quarantined(self):
        result = split_manifest([{"video_id": "a", "status": "accepted", "content_hash": "one"}])
        self.assertFalse(result["sources"])
        self.assertEqual(len(result["withheld"]), 1)

    def test_overlapping_skills_never_double_count(self):
        segments = [{"video_id": "a", "start_ms": 0, "end_ms": 100, "skill": "defense", "verified": True},
                    {"video_id": "a", "start_ms": 50, "end_ms": 150, "skill": "passing", "verified": True}]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            validate_segments(segments)


if __name__ == "__main__":
    unittest.main()
