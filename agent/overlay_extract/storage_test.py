"""Unit tests for agent/overlay_extract/storage.py (T-117). Synthetic only:

    .venv/Scripts/python.exe -m unittest agent.overlay_extract.storage_test -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

try:
    from agent.overlay_extract.core import AXES, temporal_events
    from agent.overlay_extract.storage import (atomic_json, probe, read_jsonl,
                                               write_jsonl, write_parquet)
    from agent.overlay_extract.core_test import build_fixture, measured
except ImportError:  # discovered as overlay_extract.* (agent/ on sys.path)
    from overlay_extract.core import AXES, temporal_events  # type: ignore
    from overlay_extract.storage import (atomic_json, probe, read_jsonl,  # type: ignore
                                         write_jsonl, write_parquet)
    from overlay_extract.core_test import build_fixture, measured  # type: ignore


class TestAtomicJson(unittest.TestCase):
    def test_atomic_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "meta.json"
            atomic_json(path, {"k": [1, 2], "nested": {"a": "b"}})
            self.assertEqual(json.loads(path.read_text()), {"k": [1, 2], "nested": {"a": "b"}})
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_jsonl_roundtrip_and_corrupt_tail_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.jsonl"
            write_jsonl(path, [{"a": 1}, {"a": 2}])
            self.assertEqual([r["a"] for r in read_jsonl(path)], [1, 2])
            with path.open("a", encoding="utf8") as f:
                f.write('{"uncommitted":')
            with self.assertRaisesRegex(ValueError, "Invalid JSONL"):
                list(read_jsonl(path))


class TestProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_probe_reads_stream_via_pyav(self):
        meta = probe(self.fixture["video"])
        self.assertEqual(meta["codec"], "ffv1")
        self.assertEqual(meta["width"], 640)
        self.assertEqual(meta["height"], 360)
        self.assertAlmostEqual(meta["fps"], 60, delta=1)
        self.assertAlmostEqual(meta["duration_seconds"], 2.4, delta=.3)
        self.assertFalse(meta["quality_minimum_met"])       # below 720p minimum
        self.assertFalse(meta["overlay_verified"])


class TestParquet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_parquet_roundtrip_preserves_nulls_events_and_analog(self):
        rows = [measured(self.fixture, i) for i in range(10)]
        for before, after in zip(rows, rows[1:]):
            temporal_events(before, after)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test.parquet"
            report = write_parquet(out, rows, batch_size=3)
            reread = pq.read_table(out).to_pylist()
        self.assertTrue(report["roundtrip_passed"])
        self.assertEqual(report["rows_read_back"], 10)
        for a, b in zip(rows, reread):
            for key in ("button_states", "button_events", "validity_mask", *AXES):
                self.assertEqual(a[key], b[key], key)
        self.assertEqual(reread[0]["button_states"]["R3"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
