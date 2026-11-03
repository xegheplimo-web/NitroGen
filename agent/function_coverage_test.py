"""Tests for agent.function_coverage (Sếp rule: train ALL functions, lose none)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.function_coverage import (
    ARROW_GATE, DEFAULT_GATES, audit_sessions, evaluate, main)


def _write_session(d: Path, name: str, downs):
    s = d / name
    s.mkdir(parents=True)
    with (s / "keys.jsonl").open("w", encoding="utf-8") as fh:
        for i, vk in enumerate(downs):
            fh.write(json.dumps({"t_ms": i, "qpc": i, "vk": vk, "evt": "down"}) + "\n")


class FunctionCoverageTests(unittest.TestCase):
    def test_counts_merge_sessions_and_map_tokens(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_session(d, "s1", [0x44] * 3 + [0x45] * 2)
            _write_session(d, "s2", [0x44] * 2)
            (d / "emptylabs").mkdir()  # no keys.jsonl -> skipped
            counts, arrows, n, _ = audit_sessions(d, DEFAULT_GATES, ARROW_GATE)
            self.assertEqual(n, 2)
            self.assertEqual(counts["EAST"], 5)
            self.assertEqual(counts["RIGHT_TRIGGER"], 2)

    def test_arrow_direction_detected(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_session(d, "s1", [39] * 4, )
            counts, arrows, n, _ = audit_sessions(d, DEFAULT_GATES, ARROW_GATE)
            self.assertEqual(arrows.get(39), 4)

    def test_evaluate_flags_missing_functions_only(self):
        counts = {"SOUTH": 600, "EAST": 5, "WEST": 5}
        arrows = {37: 10}
        checks, failed = evaluate(counts, arrows, {"SOUTH": 500, "EAST": 100, "WEST": 50}, 200)
        names = {c["fn"] for c in failed}
        self.assertIn("EAST", names)
        self.assertIn("WEST", names)
        self.assertIn("arrow:ly+", names)
        self.assertNotIn("SOUTH", names)

    def test_main_exit_codes(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_session(d, "s1", [0x53] * 600)
            import sys as _s
            _argv = _s.argv
            _s.argv = ["x", str(d)]
            try:
                self.assertEqual(main(), 2)
            finally:
                _s.argv = _argv


if __name__ == "__main__":
    unittest.main()
