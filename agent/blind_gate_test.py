"""Tests for agent.blind_gate (T-141b)."""
from __future__ import annotations

import unittest

from agent.blind_gate import blind_tick


class BlindGateTests(unittest.TestCase):
    def test_marker_seen_resets(self):
        is_blind, last = blind_tick(True, 10.0, 12.0, 1.0)
        self.assertFalse(is_blind)
        self.assertEqual(last, 12.0)

    def test_not_blind_inside_gate(self):
        is_blind, last = blind_tick(False, 10.0, 10.5, 1.0)
        self.assertFalse(is_blind)

    def test_blind_after_gate(self):
        is_blind, last = blind_tick(False, 10.0, 10.0 + 1.5, 1.0)
        self.assertTrue(is_blind)

    def test_radar_off_is_never_blind(self):
        is_blind, last = blind_tick(None, None, 99.0, 1.0)
        self.assertFalse(is_blind)

    def test_first_missing_marker_children_no_last(self):
        # no marker yet and never seen one -> cannot be blind without a last_seen
        is_blind, last = blind_tick(False, None, 5.0, 1.0)
        self.assertFalse(is_blind)
        self.assertEqual(last, 5.0)


if __name__ == "__main__":
    unittest.main()
