"""Unit tests for agent/overlay_extract/export_adapter.py (T-117, GIAI ĐOẠN 3).

Synthetic samples only -- these verify the OUR-episode.jsonl adapter contract:
explicit button_map, unmapped presses diverted to staging (never coerced),
validity_mask preserved, sub-frame presses surviving resample, ly sign flip.

    .venv/Scripts/python.exe -m unittest agent.overlay_extract.export_adapter_test -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

try:
    from agent.overlay_extract.core import BUTTONS, UNKNOWN, empty_sample
    from agent.overlay_extract.export_adapter import (ACTION_TOKENS, align_gameplay,
                                                      convert, export_episode,
                                                      load_button_map, resample)
    from agent.overlay_extract.storage import read_jsonl, write_jsonl
except ImportError:  # discovered as overlay_extract.* (agent/ on sys.path)
    from overlay_extract.core import BUTTONS, UNKNOWN, empty_sample  # type: ignore
    from overlay_extract.export_adapter import (ACTION_TOKENS, align_gameplay,  # type: ignore
                                                convert, export_episode,
                                                load_button_map, resample)
    from overlay_extract.storage import read_jsonl, write_jsonl  # type: ignore


def _sample(t, states=None, axes=None, triggers=None, video_id="v", session_id="s"):
    s = empty_sample(video_id, session_id, t, int(t), {}, f"frames/{int(t):06d}.jpg")
    for b, st in (states or {}).items():
        s["button_states"][b] = st
        s["validity_mask"][b] = st != UNKNOWN
    for a, v in (axes or {}).items():
        s[a] = v
        s["validity_mask"][a] = v is not None
    for side, v in (triggers or {}).items():
        s[f"{side}_trigger"] = v
        s[f"{side}_trigger_mode"] = "analog" if v is not None else "unknown"
        s["validity_mask"][f"{side}_trigger"] = v is not None
    return s


def _mapping(**overrides):
    bm = {b: UNKNOWN for b in BUTTONS}
    bm.update(overrides)
    return {"button_map": bm, "invert_ly": True, "trigger_full_scale": 255,
            "mapping_version": "test-map-v1"}


class TestButtonMap(unittest.TestCase):
    def test_default_skeleton_loads_all_unknown(self):
        mapping = load_button_map()   # packaged overlay_profile.yaml
        self.assertEqual(set(mapping["button_map"]), set(BUTTONS))
        self.assertTrue(all(v == UNKNOWN for v in mapping["button_map"].values()))
        self.assertTrue(mapping["invert_ly"])
        self.assertEqual(mapping["trigger_full_scale"], 255)

    def test_map_rejects_bad_token(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text("button_map:\n  A: NOT_A_TOKEN\n")
            with self.assertRaisesRegex(ValueError, "not an action token"):
                load_button_map(p)

    def test_map_rejects_foreign_button_name(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text("button_map:\n  NOT_A_BUTTON: SOUTH\n")
            with self.assertRaisesRegex(ValueError, "outside the extractor schema"):
                load_button_map(p)

    def test_shared_action_token_table_matches_repo(self):
        from nitrogen.shared import BUTTON_ACTION_TOKENS
        self.assertEqual(set(BUTTON_ACTION_TOKENS), set(ACTION_TOKENS))


class TestConvert(unittest.TestCase):
    def test_mapped_button_exports_token(self):
        s = _sample(100, states={"A": "PRESSED", "B": "RELEASED"})
        mapping = _mapping(A="SOUTH", B="EAST")
        row, unmapped = next(convert([s], mapping))
        self.assertEqual(row["buttons"], ["SOUTH"])        # B observed released -> no token
        self.assertEqual(row["held"], ["A"])               # raw physical names
        self.assertEqual(unmapped, [])
        self.assertTrue(row["token_valid"]["SOUTH"])
        self.assertTrue(row["token_valid"]["EAST"])

    def test_episode_shape_and_no_gate_placeholder(self):
        s = _sample(100, states={"A": "RELEASED"}, axes={"left_stick_x": .5},
                    triggers={"right": .4})
        row, _ = next(convert([s], _mapping(A="SOUTH")))
        for key in ("i", "t", "file", "buttons", "held", "lt", "rt", "lx", "ly",
                    "validity_mask", "button_states", "sticks", "triggers"):
            self.assertIn(key, row)
        self.assertNotIn("gate", row)
        self.assertNotIn("lat_ms", row)
        self.assertEqual(row["t"], .1)
        self.assertEqual(row["label_source"], "overlay_observed")
        self.assertEqual(row["episode_type"], "overlay_observed")

    def test_unmapped_press_diverts_row_never_coerced(self):
        s = _sample(0, states={"A": "PRESSED"})
        row, unmapped = next(convert([s], _mapping()))     # default: all UNKNOWN
        self.assertEqual(unmapped, ["A"])
        self.assertEqual(row["buttons"], [])               # NOT UNKNOWN->released/0

    def test_mapped_unknown_keeps_row_with_mask_false(self):
        # Partial labels: an UNKNOWN state on a MAPPED button is not coerced to
        # released -- the row exports, token absent, validity false.
        s = _sample(0, states={"A": UNKNOWN, "B": "RELEASED"})
        row, unmapped = next(convert([s], _mapping(A="SOUTH", B="EAST")))
        self.assertEqual(unmapped, [])
        self.assertNotIn("SOUTH", row["buttons"])
        self.assertFalse(row["token_valid"]["SOUTH"])
        self.assertFalse(row["validity_mask"]["A"])

    def test_ignore_records_but_still_exports(self):
        s = _sample(0, states={"GUIDE": "PRESSED"})
        row, unmapped = next(convert([s], _mapping(GUIDE="IGNORE")))
        self.assertEqual(unmapped, [])
        self.assertEqual(row["ignored_pressed"], ["GUIDE"])
        self.assertEqual(row["buttons"], [])

    def test_ly_inverted_to_pad_convention(self):
        # Extractor +y is down (image space); our contract +ly is up (XInput).
        s = _sample(0, axes={"left_stick_x": .5, "left_stick_y": -.8})
        row, _ = next(convert([s], _mapping()))
        self.assertAlmostEqual(row["lx"], .5)
        self.assertAlmostEqual(row["ly"], .8)

    def test_triggers_scale_and_null_stays_null(self):
        s = _sample(0, triggers={"left": None, "right": .4})
        row, _ = next(convert([s], _mapping()))
        self.assertIsNone(row["lt"])                        # no silent analog-zero
        self.assertEqual(row["rt"], 102)

    def test_synthetic_label_never_upgraded(self):
        s = _sample(0)
        s["label_source"] = "synthetic_test"
        row, _ = next(convert([s], _mapping()))
        self.assertEqual(row["label_source"], "synthetic_test")
        self.assertEqual(row["episode_type"], "synthetic_test")


class TestResample(unittest.TestCase):
    def test_40ms_press_survives_resample(self):
        # A 40 ms tap between bin edges must not vanish at 6 Hz.
        rows = [_sample(0, states={"A": "RELEASED"}),
                _sample(40, states={"A": "PRESSED"}),
                _sample(80, states={"A": "RELEASED"})]
        out = list(resample(rows, hz=6, mapping=_mapping(A="SOUTH")))
        self.assertEqual(len(out), 1)
        row, unmapped = out[0]
        self.assertEqual(unmapped, [])
        self.assertIn("SOUTH", row["buttons"])             # union of pressing intervals
        self.assertIn("A", row["held"])
        self.assertEqual(row["button_states"]["A"], "RELEASED")  # endpoint raw state kept

    def test_resample_hz_config_sets_windows(self):
        rows = [_sample(t) for t in range(0, 501, 25)]
        out = [r for r, _ in resample(rows, hz=12, mapping=_mapping())]
        interval = 1000.0 / 12
        self.assertEqual(len(out), 7)                      # ceil(501/83.33)+1 bins used
        self.assertEqual(out[0]["window_start_ms"], 0)
        self.assertAlmostEqual(out[0]["window_end_ms"], interval)
        self.assertAlmostEqual(out[1]["t"], interval / 1000, delta=1e-3)
        self.assertEqual([r["i"] for r in out], list(range(len(out))))
        fast = [r for r, _ in resample(rows, hz=30, mapping=_mapping())]
        self.assertGreater(len(fast), len(out))

    def test_resample_unmapped_press_in_bin_diverts(self):
        rows = [_sample(0), _sample(10, states={"Y": "PRESSED"})]
        out = list(resample(rows, hz=6, mapping=_mapping(A="SOUTH")))
        self.assertEqual(out[0][1], ["Y"])

    def test_resample_nonmonotonic_fails(self):
        rows = [_sample(50), _sample(10)]
        with self.assertRaisesRegex(ValueError, "Non-monotonic"):
            list(resample(rows, hz=12, mapping=_mapping()))


class TestAlignGameplay(unittest.TestCase):
    def _aligned(self, row, max_error=20):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw.jsonl"
            write_jsonl(src, row)
            return list(align_gameplay(src, max_error))

    def test_measured_delay_syncs_to_gameplay_frame(self):
        rows = []
        for i, t in enumerate((0, 17, 50)):
            s = _sample(t)
            s["frame_index"], s["observation_frame_index"] = i, i
            s["frame_path"] = f"obs/{i}.jpg"
            s["timestamp_ms"] = t - 50
            s["overlay_delay_ms"] = 50
            rows.append(s)
        aligned = self._aligned(rows)
        self.assertEqual(aligned[2]["frame_index"], 0)
        self.assertEqual(aligned[2]["observation_frame_index"], 2)
        self.assertTrue(aligned[2]["validity_mask"]["synchronization"])
        self.assertFalse(aligned[0]["validity_mask"]["synchronization"])

    def test_unmeasured_sync_stays_invalid(self):
        row = _sample(33)
        row["overlay_delay_ms"] = None
        self.assertFalse(self._aligned([row])[0]["validity_mask"]["synchronization"])


class TestExportEpisode(unittest.TestCase):
    def test_export_splits_mapped_and_unmapped(self):
        rows = [_sample(0, states={"A": "PRESSED"}),
                _sample(40, states={"Y": "PRESSED"})]
        with tempfile.TemporaryDirectory() as td:
            report = export_episode(rows, Path(td), _mapping(A="SOUTH"), hz=None)
            episode = list(read_jsonl(Path(report["episode_path"])))
            unmapped = list(read_jsonl(Path(report["unmapped_path"])))
        self.assertEqual(report["rows_exported"], 1)
        self.assertEqual(report["rows_unmapped"], 1)
        self.assertEqual(episode[0]["buttons"], ["SOUTH"])
        self.assertEqual(unmapped[0]["unmapped_buttons"], ["Y"])
        self.assertEqual(unmapped[0]["label_source"], "overlay_observed")
        self.assertFalse(report["consumed_by_training"])

    def test_default_map_diverts_everything_honestly(self):
        rows = [_sample(0, states={"A": "PRESSED"})]
        with tempfile.TemporaryDirectory() as td:
            report = export_episode(rows, Path(td), hz=None)   # packaged skeleton
        self.assertEqual(report["rows_exported"], 0)
        self.assertEqual(report["rows_unmapped"], 1)
        self.assertEqual(report["mapping_version"], "overlay-map-v0-unmapped")


if __name__ == "__main__":
    unittest.main()
