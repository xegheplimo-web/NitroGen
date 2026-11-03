"""Unit tests for agent/button_thresholds.py — the T-128 per-button decision
threshold file: load/validate (fail-closed) + apply (pure, deterministic).

The module bridges scripts/calibrate_buttons.py output and the live decision
path: a malformed file must never reach the pad (unknown token, out-of-range
cut, empty body all raise ThresholdError), and apply() must give the same
token set for the same probability vector every call.

    .venv/Scripts/python.exe -m unittest agent.button_thresholds_test -v
    .venv/Scripts/python.exe agent/button_thresholds_test.py
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import button_thresholds as bt
    from agent.button_thresholds import ButtonThresholds, ThresholdError
except ImportError:  # direct run from agent/
    import button_thresholds as bt
    from button_thresholds import ButtonThresholds, ThresholdError

from nitrogen.shared import BUTTON_ACTION_TOKENS

MOD_SRC = Path(__file__).resolve().parent / "button_thresholds.py"
N_ACTIONS = len(BUTTON_ACTION_TOKENS)

VALID_DOC = {"schema_version": 1,
             "thresholds": {"SOUTH": 0.2, "EAST": 0.4, "LEFT_TRIGGER": 0.2},
             "default": 0.5,
             "source": "val=20261103_042612 calib=first-half eval=second-half"}


def probs_with(**on):
    """21-vector of ~0 probs with `on` = {token: prob} overrides."""
    p = [0.01] * N_ACTIONS
    for i, name in enumerate(BUTTON_ACTION_TOKENS):
        if name in on:
            p[i] = on[name]
    return p


def write_tmp(doc) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                    encoding="utf-8")
    with f:
        f.write(doc if isinstance(doc, str) else json.dumps(doc))
    return Path(f.name)


class TestModulePurity(unittest.TestCase):
    """apply/parse stay pure and the whole module stays light: no game stack,
    no clock, no numpy — the decision path must replay identically offline."""

    BANNED_ROOTS = {
        "cv2", "torch", "numpy", "vgamepad", "dxcam", "pyautogui", "pywinctl",
        "winsdk", "win32api", "win32con", "win32gui", "pywintypes",
        "time", "os", "requests", "socket", "asyncio",
    }

    def test_no_banned_imports(self):
        tree = ast.parse(MOD_SRC.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = imported & self.BANNED_ROOTS
        self.assertEqual(bad, set(), f"button_thresholds imports heavy modules: {bad}")


class TestApply(unittest.TestCase):
    def test_default_cut_is_half(self):
        out = bt.apply(probs_with(EAST=0.6, SOUTH=0.3))
        self.assertEqual(out, ["EAST"])            # SOUTH 0.3 < default 0.5

    def test_strictly_greater(self):
        self.assertEqual(bt.apply(probs_with(EAST=0.5)), [])
        self.assertEqual(bt.apply(probs_with(EAST=0.5001)), ["EAST"])

    def test_map_lowers_cut(self):
        out = bt.apply(probs_with(SOUTH=0.3, EAST=0.45),
                       {"SOUTH": 0.2, "EAST": 0.4})
        self.assertEqual(out, ["EAST", "SOUTH"])   # BUTTON_ACTION_TOKENS order

    def test_map_leaves_others_at_default(self):
        out = bt.apply(probs_with(SOUTH=0.3, EAST=0.45), {"SOUTH": 0.2})
        self.assertEqual(out, ["SOUTH"])           # EAST still needs > 0.5

    def test_default_override(self):
        out = bt.apply(probs_with(EAST=0.4), {}, default=0.3)
        self.assertEqual(out, ["EAST"])

    def test_accepts_loaded_object(self):
        t = ButtonThresholds(thresholds={"SOUTH": 0.2}, default=0.5)
        out = bt.apply(probs_with(SOUTH=0.3, EAST=0.45), t)
        self.assertEqual(out, ["SOUTH"])

    def test_deterministic(self):
        p = probs_with(SOUTH=0.3, EAST=0.9, LEFT_TRIGGER=0.25)
        a = bt.apply(p, {"SOUTH": 0.2, "LEFT_TRIGGER": 0.2})
        b = bt.apply(list(p), {"SOUTH": 0.2, "LEFT_TRIGGER": 0.2})
        self.assertEqual(a, b)

    def test_order_is_token_order_not_input(self):
        p = probs_with(WEST=0.9, BACK=0.9, EAST=0.9)
        self.assertEqual(bt.apply(p), ["BACK", "EAST", "WEST"])

    def test_unknown_token_rejected(self):
        with self.assertRaises(ThresholdError):
            bt.apply(probs_with(EAST=0.9), {"SOTUH": 0.3})

    def test_default_out_of_range_rejected(self):
        with self.assertRaises(ThresholdError):
            bt.apply(probs_with(EAST=0.9), {}, default=1.0)


class TestParse(unittest.TestCase):
    def test_valid_doc(self):
        t = bt.parse(VALID_DOC)
        self.assertEqual(t.thresholds,
                         {"SOUTH": 0.2, "EAST": 0.4, "LEFT_TRIGGER": 0.2})
        self.assertEqual(t.default, 0.5)
        self.assertEqual(t.source, VALID_DOC["source"])

    def test_unknown_token_rejected(self):
        doc = dict(VALID_DOC, thresholds={"SOUTH": 0.2, "BOGUS": 0.3})
        with self.assertRaises(ThresholdError):
            bt.parse(doc)

    def test_cut_out_of_range_rejected(self):
        for bad in (0.0, 1.0, -0.1, 1.5, "high", None):
            with self.assertRaises(ThresholdError, msg=f"cut {bad!r}"):
                bt.parse(dict(VALID_DOC, thresholds={"SOUTH": bad}))

    def test_default_out_of_range_rejected(self):
        for bad in (0.0, 1.0, "x"):
            with self.assertRaises(ThresholdError, msg=f"default {bad!r}"):
                bt.parse(dict(VALID_DOC, default=bad))

    def test_wrong_schema_version_rejected(self):
        for bad in (2, 0, "1", None):
            with self.assertRaises(ThresholdError, msg=f"schema {bad!r}"):
                bt.parse(dict(VALID_DOC, schema_version=bad))

    def test_thresholds_must_be_object(self):
        for bad in ([0.2], "SOUTH", 0.5, None):
            with self.assertRaises(ThresholdError, msg=f"thresholds {bad!r}"):
                bt.parse(dict(VALID_DOC, thresholds=bad))

    def test_doc_must_be_object(self):
        for bad in ([1], "x", 0.5, None):
            with self.assertRaises(ThresholdError, msg=f"doc {bad!r}"):
                bt.parse(bad)

    def test_empty_thresholds_ok(self):
        t = bt.parse({"schema_version": 1, "thresholds": {}})
        self.assertEqual(t.thresholds, {})
        self.assertEqual(t.default, 0.5)           # absent -> 0.5

    def test_float_cut_accepted_as_number(self):
        t = bt.parse(dict(VALID_DOC, thresholds={"SOUTH": 0.25}))
        self.assertEqual(t.thresholds["SOUTH"], 0.25)


class TestLoad(unittest.TestCase):
    def test_roundtrip(self):
        t = bt.load(write_tmp(VALID_DOC))
        self.assertEqual(t.thresholds["SOUTH"], 0.2)
        self.assertEqual(t.source, VALID_DOC["source"])

    def test_missing_file(self):
        with self.assertRaises(ThresholdError):
            bt.load("definitely/not/a/file.json")

    def test_empty_file(self):
        with self.assertRaises(ThresholdError):
            bt.load(write_tmp(""))

    def test_whitespace_only_file(self):
        with self.assertRaises(ThresholdError):
            bt.load(write_tmp("   \n  "))

    def test_malformed_json(self):
        with self.assertRaises(ThresholdError):
            bt.load(write_tmp('{"thresholds": {'))

    def test_loaded_file_applies(self):
        t = bt.load(write_tmp(VALID_DOC))
        out = bt.apply(probs_with(SOUTH=0.3, EAST=0.45, LEFT_TRIGGER=0.25), t)
        self.assertEqual(out, ["EAST", "LEFT_TRIGGER", "SOUTH"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
