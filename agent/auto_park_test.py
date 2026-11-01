"""Unit tests for agent/auto_park.py (job T-108). All synthetic -- no game,
no capture, no pad, no torch/cv2/vgamepad. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.auto_park_test -v   (from repo root)
    .venv/Scripts/python.exe agent/auto_park_test.py               (or directly)

Round dirs are fabricated in a temp dir with just the artefacts the watcher
reads: episode.jsonl (required by round_evaluator), radar.jsonl (the only
trusted IN_MATCH evidence), meta.json / summary.json. The park state lives in
<state_dir>/autonomous_park_state.json and the marker in
<state_dir>/autonomous_park_ready.json -- both under the test temp dir.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import auto_park as ap
    from agent import round_evaluator as rev
except ImportError:  # direct run from agent/
    import auto_park as ap
    import round_evaluator as rev

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- builders
def ep_row(i, t, gate=1, **extra):
    r = {"i": i, "t": round(t, 3), "buttons": [], "held": [], "lt": 0, "rt": 0,
         "lx": 0.0, "ly": 0.0, "gate": gate, "lat_ms": 1.5}
    r.update(extra)
    return r


def radar_row(i, t, marker=True):
    blobs = [{"cls": "own", "x": 0.30, "y": 0.40, "area": 12, "r": 240, "g": 240, "b": 240}]
    if marker:
        blobs.append({"cls": "marker", "x": 0.5, "y": 0.5, "area": 15,
                      "r": 230, "g": 170, "b": 0})
    return {"i": i, "t": round(t, 3), "ok": True, "n": len(blobs), "blobs": blobs,
            "ball": {"x": 0.5, "y": 0.5}}


def write_round(root: Path, name: str, n=60, dt=0.5, live=(10, 50),
                summary=True, radar=True) -> Path:
    """One finished round dir. live=(a,b) marks i in [a,b] as IN_MATCH via the
    radar marker (the evaluator's hysteresis trims the edges); live=None -> a
    full no-match round. summary=False leaves the round 'unfinished'."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    ep = [ep_row(i + 1, i * dt) for i in range(n)]
    (d / "episode.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ep), encoding="utf-8")
    if radar:
        rows = [radar_row(r["i"], r["t"],
                          marker=(live is not None and live[0] <= r["i"] <= live[1]))
                for r in ep]
        (d / "radar.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(
        {"pad": "ViGEmBus VX360Gamepad", "runner": "play_bc_pad.py"}),
        encoding="utf-8")
    if summary:
        (d / "summary.json").write_text(json.dumps(
            {"schema_version": 2, "seconds": n * dt, "frames": n}), encoding="utf-8")
    return d


def notify_lines(path: Path):
    if not path.exists():
        return []
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class AutoParkTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "state"
        self.notify = self.root / "notify.log"

    def check(self, round_dir, **kw):
        kw.setdefault("state_dir", self.state_dir)
        kw.setdefault("notify_log", self.notify)
        return ap.check_round(round_dir, **kw)

    # ---------------------------------------------------------- park trigger
    def test_one_no_match_round_does_not_park(self):
        """Boundary: a single no-match round keeps WATCHING -- n=2 is the rule."""
        d = write_round(self.root, "seg_1", live=None)
        v = self.check(d)
        self.assertEqual(v["state"], ap.WATCHING)
        self.assertEqual(v["exit_code"], 0)
        self.assertEqual(v["consecutive_no_match_rounds"], 1)
        self.assertFalse((self.state_dir / ap.MARKER_NAME).exists())
        self.assertEqual(notify_lines(self.notify), [])

    def test_two_consecutive_no_match_rounds_park(self):
        """Happy park: 2 consecutive no-match rounds -> PARKED + one notify."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=None)
        self.check(d1)
        v = self.check(d2)
        self.assertEqual(v["state"], ap.PARKED)
        self.assertEqual(v["exit_code"], ap.EXIT_PARKED)
        self.assertEqual(ap.EXIT_PARKED, 3)                    # documented contract
        self.assertEqual(v["consecutive_no_match_rounds"], 2)
        marker = json.loads((self.state_dir / ap.MARKER_NAME)
                            .read_text(encoding="utf-8"))
        self.assertEqual(marker["state"], ap.PARKED)
        self.assertEqual(marker["reason"], "PARKED_NO_MATCH")
        self.assertEqual(marker["consecutive_no_match_rounds"], 2)
        lines = notify_lines(self.notify)
        self.assertEqual(len([ln for ln in lines if "PARKED_NO_MATCH" in ln]), 1)
        self.assertTrue(v["notified_now"])

    def test_match_round_does_not_count(self):
        """A round with real IN_MATCH evidence resets nothing but stays at 0."""
        d = write_round(self.root, "seg_1", live=(10, 50))
        v = self.check(d)
        self.assertEqual(v["state"], ap.WATCHING)
        self.assertEqual(v["exit_code"], 0)
        self.assertFalse(v["no_match"])
        self.assertEqual(v["consecutive_no_match_rounds"], 0)
        self.assertGreaterEqual(v["in_match_seconds"], ap.MIN_IN_MATCH_S)

    def test_match_resets_streak(self):
        """no-match, match, no-match -> streak is 1, not parked."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=(10, 50))
        d3 = write_round(self.root, "seg_3", live=None)
        self.check(d1)
        self.check(d2)
        v = self.check(d3)
        self.assertEqual(v["state"], ap.WATCHING)
        self.assertEqual(v["consecutive_no_match_rounds"], 1)

    # ---------------------------------------------------------- recovery
    def test_parked_then_match_clears(self):
        """Recovery: a later finished round with a real match rewrites the
        marker to CLEARED (never hard-deleted) and resumes (exit 0)."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=None)
        self.check(d1)
        self.assertEqual(self.check(d2)["state"], ap.PARKED)
        d3 = write_round(self.root, "seg_3", live=(10, 50))
        v = self.check(d3)
        self.assertEqual(v["state"], ap.CLEARED)
        self.assertEqual(v["exit_code"], 0)
        marker = json.loads((self.state_dir / ap.MARKER_NAME)
                            .read_text(encoding="utf-8"))
        self.assertEqual(marker["state"], ap.CLEARED)     # rewritten, not deleted
        lines = notify_lines(self.notify)
        self.assertEqual(len([ln for ln in lines if "PARKED_NO_MATCH" in ln]), 1)
        self.assertEqual(len([ln for ln in lines if "PARK_CLEARED" in ln]), 1)

    def test_owner_reset_clears_park(self):
        """The owner lane from GPT §4: --reset is the explicit resume command."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=None)
        self.check(d1)
        self.check(d2)
        self.assertTrue(ap.is_parked(self.state_dir))
        r = ap.reset(self.state_dir, notify_log=self.notify)
        self.assertTrue(r["cleared"])
        self.assertFalse(ap.is_parked(self.state_dir))
        marker = json.loads((self.state_dir / ap.MARKER_NAME)
                            .read_text(encoding="utf-8"))
        self.assertEqual(marker["state"], ap.CLEARED)
        self.assertEqual(marker["reason"], "owner_reset")

    # ---------------------------------------------------------- notify once
    def test_notify_exactly_once_while_parked(self):
        """Checker re-run on more no-match rounds must not re-notify."""
        rounds = [write_round(self.root, f"seg_{i}", live=None) for i in range(4)]
        for d in rounds[:3]:
            v = self.check(d)
        self.assertEqual(v["state"], ap.PARKED)            # stays parked
        v2 = self.check(rounds[3])
        self.assertEqual(v2["state"], ap.PARKED)
        self.assertFalse(v2["notified_now"])
        lines = notify_lines(self.notify)
        self.assertEqual(len([ln for ln in lines if "PARKED_NO_MATCH" in ln]), 1)

    # ---------------------------------------------------------- marker file
    def test_marker_write_is_atomic(self):
        """tmp + os.replace: no leftover .tmp files, marker always valid JSON."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=None)
        self.check(d1)
        self.check(d2)
        leftovers = list(self.state_dir.glob("*.tmp"))
        self.assertEqual(leftovers, [])
        for name in (ap.MARKER_NAME, ap.STATE_NAME):
            json.loads((self.state_dir / name).read_text(encoding="utf-8"))

    # ---------------------------------------------------------- no-match edge cases
    def test_missing_radar_jsonl_is_no_match(self):
        """No radar.jsonl -> zero IN_MATCH evidence -> counts as no-match."""
        d = write_round(self.root, "seg_1", live=None, radar=False)
        v = self.check(d)
        self.assertTrue(v["no_match"])
        self.assertEqual(v["in_match_seconds"], 0.0)
        self.assertEqual(v["consecutive_no_match_rounds"], 1)

    def test_missing_round_dir_is_no_match(self):
        """A vanished round dir produced no match evidence -> no-match."""
        v = self.check(self.root / "seg_gone")
        self.assertTrue(v["no_match"])
        self.assertEqual(v["consecutive_no_match_rounds"], 1)

    def test_round_in_progress_is_skipped(self):
        """Fresh artefacts + no summary.json = still being written: never
        counted, never parked, state file untouched."""
        d = write_round(self.root, "seg_1", live=None, summary=False)
        v = self.check(d)
        self.assertEqual(v["state"], ap.IN_PROGRESS)
        self.assertEqual(v["exit_code"], 0)
        st = ap._load_state(self.state_dir)
        self.assertEqual(st["consecutive_no_match_rounds"], 0)

    def test_stale_unfinished_round_counts(self):
        """A crashed round (no summary.json, artefacts long cold) IS counted --
        it already had its chance to produce a match."""
        d = write_round(self.root, "seg_1", live=None, summary=False)
        old = time.time() - ap.IN_PROGRESS_GRACE_S - 60
        for p in d.iterdir():
            os.utime(p, (old, old))
        v = self.check(d)
        self.assertTrue(v["no_match"])
        self.assertEqual(v["consecutive_no_match_rounds"], 1)

    def test_min_in_match_boundary(self):
        """in_match_seconds >= threshold is a match; below is no-match."""
        d = write_round(self.root, "seg_1", live=(10, 50))
        s = rev.evaluate_round(d)["metrics"]["match"]["in_match_seconds"]
        v = self.check(d, min_in_match_s=s)
        self.assertFalse(v["no_match"])                    # >= -> match
        v2 = self.check(d, min_in_match_s=s + 0.01)
        self.assertTrue(v2["no_match"])                    # strictly below

    # ---------------------------------------------------------- CLI contract
    def test_cli_exit_code_3_when_parked(self):
        """As a process: PARKED -> stdout line + exit code 3 (documented)."""
        d1 = write_round(self.root, "seg_1", live=None)
        d2 = write_round(self.root, "seg_2", live=None)
        for d in (d1, d2):
            r = subprocess.run(
                [sys.executable, "-m", "agent.auto_park", "--round", str(d),
                 "--state-dir", str(self.state_dir),
                 "--notify-log", str(self.notify)],
                cwd=str(REPO), capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)
        self.assertIn("PARKED_NO_MATCH", r.stdout)
        self.assertIn("reason=", r.stdout)

    # ---------------------------------------------------------- supervisor wiring
    def test_supervisor_flag_wired(self):
        """The launcher-loop patch: --no-match-auto-park flag exists, calls
        auto_park.check_round after a segment, propagates EXIT_PARKED."""
        src = (REPO / "agent" / "overnight_fc.py").read_text(encoding="utf-8")
        self.assertIn('"--no-match-auto-park"', src)
        self.assertIn("auto_park.check_round", src)
        self.assertIn("EXIT_PARKED", src)
        self.assertIn("import auto_park", src)


if __name__ == "__main__":
    unittest.main()
