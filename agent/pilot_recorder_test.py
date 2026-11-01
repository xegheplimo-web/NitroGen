"""Unit tests for agent/pilot_recorder.py (GATE-B). All synthetic -- the QA
gate is pure functions over fabricated label rows; no game, no capture, no pad,
no torch/cv2/vgamepad. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.pilot_recorder_test -v
    .venv/Scripts/python.exe agent/pilot_recorder_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import pilot_recorder as pr  # noqa: E402

FPS = 15.0
DT = 1.0 / FPS


def _row(i, t, buttons=(), raw=0, lt=0, rt=0):
    """Synthetic pad-mode label row (record_pad schema subset)."""
    return {"i": i, "t": round(t, 4), "t_ns": int(t * 1e9),
            "file": f"frames/{i:06d}.jpg", "buttons": list(buttons),
            "lx": 0.0, "ly": 0.0, "lt": lt, "rt": rt, "raw": raw}


def _raw_of(tokens):
    """Inverse of the XInput mask map so synthetic rows stay self-consistent."""
    inv = {v: m for m, v in pr.BUTTON_MASK_TO_TOKEN.items()}
    return sum(inv.get(t, 0) for t in tokens)


def _rows(n, t0=0.0, buttons=(), dt=DT):
    return [_row(i, t0 + i * dt, buttons=buttons, raw=_raw_of(buttons))
            for i in range(n)]


def _radar(n, t0=0.0, dt=DT, ok=True):
    return [{"i": i, "t": round(t0 + i * dt, 4), "ok": ok, "n": 23,
             "blobs": []} for i in range(n)]


def _cfg(**kw):
    base = dict(fps=FPS, min_rows=8)
    base.update(kw)
    return pr.PilotQAConfig(**base)


class TestCleanWindow(unittest.TestCase):
    def test_pass_verdict(self):
        rows = _rows(40)
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep["verdict"], "PASS", rep["reasons"])
        self.assertEqual(pr.qa_exit_code(rep), 0)
        self.assertEqual(rep["metrics"]["double_label_count"], 0)
        self.assertEqual(rep["metrics"]["stuck_button_count"], 0)
        self.assertEqual(rep["metrics"]["radar_coverage"], 1.0)

    def test_skew_within_budget_passes(self):
        rows = _rows(40)
        for k in (3, 11, 27):  # +/-10 ms jitter, under the 30 ms p95 budget
            rows[k]["t"] += 0.010
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep["verdict"], "PASS", rep["reasons"])
        self.assertLessEqual(rep["metrics"]["timestamp_skew_ms_p95"], 30.0)


class TestFailures(unittest.TestCase):
    def test_timestamp_skew_fails_exit4(self):
        rows = _rows(40)
        for k in range(20):           # every other dt off by 60 ms
            rows[2 * k + 1]["t"] += 0.060
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(pr.qa_exit_code(rep), 4)
        self.assertTrue(any("timestamp_skew" in r for r in rep["reasons"]))

    def test_drop_frame_rate_fails(self):
        rows = _rows(60)
        rows[20]["t"] += 3 * DT       # one 4-period hole -> ~3 lost slots (5%)
        rep = pr.compute_pilot_qa(rows, _radar(60), _cfg(), source="pad")
        m = rep["metrics"]
        self.assertGreaterEqual(m["drop_slots_lost"], 3)
        # tighten the bar so the same data must fail
        rep2 = pr.compute_pilot_qa(rows, _radar(60),
                                   _cfg(max_drop_frame_rate=0.01), source="pad")
        self.assertEqual(rep2["verdict"], "FAIL")
        self.assertTrue(any("drop_frame_rate" in r for r in rep2["reasons"]))

    def test_double_label_bounce_fails(self):
        """A 1-frame release between depresses = bounce, not a double-tap."""
        rows = _rows(40)
        for k in (10, 11):            # press 1: held 2 frames
            rows[k]["buttons"] = ["SOUTH"]; rows[k]["raw"] = _raw_of(["SOUTH"])
        for k in (15, 16):            # press 2: edges 10->15 = 0.333 s = legit
            rows[k]["buttons"] = ["SOUTH"]; rows[k]["raw"] = _raw_of(["SOUTH"])
        rep_ok = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep_ok["metrics"]["double_label_bounce"], 0)
        # release row 11, single-frame press at 12 -> edges 10->12 = 0.133 s
        del rows[11]["buttons"]; rows[11]["raw"] = 0
        rows[12]["buttons"] = ["SOUTH"]; rows[12]["raw"] = _raw_of(["SOUTH"])
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertGreaterEqual(rep["metrics"]["double_label_bounce"], 1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(pr.qa_exit_code(rep), 4)

    def test_double_label_duplicate_i_fails(self):
        rows = _rows(40)
        rows.append(_row(7, rows[7]["t"]))          # second label for frame 7
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep["metrics"]["double_label_dupe_i"], 1)
        self.assertEqual(rep["verdict"], "FAIL")

    def test_stuck_button_fails(self):
        rows = _rows(40)
        for r in rows[5:30]:          # EAST held 25 frames ~1.7 s -- under 3 s
            r["buttons"] = ["EAST"]; r["raw"] = _raw_of(["EAST"])
        rep_ok = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep_ok["metrics"]["stuck_button_count"], 0)
        for r in rows[5:40]:          # now ~2.4 s -- still under 3 s at 15 fps
            r["buttons"] = ["EAST"]; r["raw"] = _raw_of(["EAST"])
        rep = pr.compute_pilot_qa(rows, _radar(40),
                                  _cfg(stuck_hold_s=2.0), source="pad")
        self.assertEqual(rep["metrics"]["stuck_button_count"], 1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("stuck_button" in r for r in rep["reasons"]))

    def test_keyboard_vs_pad_mismatch_fails(self):
        """raw word says SOUTH but the emitted tokens don't (wiring bug)."""
        rows = _rows(40)
        rows[9]["buttons"] = []                      # label dropped the press
        rows[9]["raw"] = _raw_of(["SOUTH"])
        rep = pr.compute_pilot_qa(rows, _radar(40), _cfg(), source="pad")
        self.assertEqual(rep["metrics"]["keyboard_vs_pad_mismatch"], 1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(pr.qa_exit_code(rep), 4)

    def test_radar_coverage_fails(self):
        rows = _rows(40)
        rep = pr.compute_pilot_qa(rows, _radar(40, ok=False), _cfg(), source="pad")
        self.assertEqual(rep["metrics"]["radar_coverage"], 0.0)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("radar_coverage" in r for r in rep["reasons"]))

    def test_insufficient_rows_fails(self):
        rep = pr.compute_pilot_qa(_rows(4), _radar(4), _cfg(), source="pad")
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("insufficient_frames" in r for r in rep["reasons"]))


class TestManifestAndArtifacts(unittest.TestCase):
    def test_pilot_qa_written_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pilot_qa.json"
            rep = pr.compute_pilot_qa(_rows(10), _radar(10), _cfg(), source="pad")
            pr.write_pilot_qa(p, rep)
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["verdict"], "PASS")
            self.assertIn("metrics", loaded)
            self.assertIn("thresholds", loaded)

    def test_meta_fields_keep_gameplay_version_verbatim(self):
        args = types.SimpleNamespace(context="defense",
                                     gameplay_version="FC Online 12th 30/03/2026 (custom note)",
                                     input_source="pad", calibration_seconds=20.0,
                                     title="FC ONLINE", fps=15.0,
                                     argv_list=["--context", "defense"],
                                     started="2026-11-02T10:00:00")
        meta = pr.build_meta(out=Path("out/fc/dataset/pilot_d1"), args=args,
                             input_meta={"index": 0, "dll_name": "XInput1_4.dll"},
                             qa={"verdict": "PASS"}, frames=123, idle=5,
                             pitch=100, cap_invalid=0, dur_s=30.0,
                             guard_meta={"occluded_frames": 0})
        self.assertEqual(meta["episode_type"], "human_pilot")
        self.assertEqual(meta["label_source"], "HUMAN")
        self.assertEqual(meta["context"], "defense")
        self.assertEqual(meta["gameplay_version"],
                         "FC Online 12th 30/03/2026 (custom note)")
        self.assertEqual(meta["rights_status"], "own")
        self.assertEqual(meta["session_id"], "pilot_d1")
        self.assertEqual(meta["input_scheme"], "xinput_pad")


if __name__ == "__main__":
    unittest.main()
