"""Unit tests for agent/skill_tagger.py (GATE-B). All synthetic -- sessions
are fabricated dirs of jsonl; no frames are decoded, no game/cv2/torch.
Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.skill_tagger_test -v
    .venv/Scripts/python.exe agent/skill_tagger_test.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import skill_tagger as st  # noqa: E402

DT = 0.08   # ~12.5 fps label rows


def _w(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _jsonl(path: Path, rows: list[dict]) -> Path:
    return _w(path, "".join(json.dumps(r) + "\n" for r in rows))


def _own(x, y, area=30):
    return {"x": x, "y": y, "area": area, "r": 200, "g": 200, "b": 200,
            "cls": "own"}


def _ball(x, y):
    """A ball blob: small area + saturated white inside the own-blob pool."""
    return {"x": x, "y": y, "area": 5, "r": 250, "g": 250, "b": 250,
            "cls": "own"}


def _marker(x, y):
    return {"x": x, "y": y, "area": 20, "r": 240, "g": 170, "b": 0,
            "cls": "marker"}


def _blobs(ball_xy, marker_xy=None, extra_own=4):
    blobs = [_own(0.30 + 0.1 * k, 0.5, area=30) for k in range(extra_own)]
    if marker_xy:
        blobs.append(_marker(*marker_xy))
    if ball_xy:
        blobs.append(_ball(*ball_xy))
    return blobs


def _label_rows(n, t0=0.0, presses=None):
    """presses: {row_idx: [tokens]} on a record_pad-style dataset schema."""
    rows = []
    for i in range(n):
        rows.append({"i": i, "t": round(t0 + i * DT, 3),
                     "file": f"frames/{i:06d}.jpg",
                     "buttons": list((presses or {}).get(i, [])),
                     "lx": 0.0, "ly": 0.0, "lt": 0, "rt": 0,
                     "raw": 0, "keys": []})
    return rows


def _radar_rows(idxs_balls, t0=0.0, marker_xy=(0.4, 0.5)):
    """idxs_balls: {row_i: ball_xy or None}; one radar row per index."""
    return [{"i": i, "t": round(t0 + i * DT, 3), "ok": xy is not None,
             "n": len(_blobs(xy, marker_xy)),
             "blobs": _blobs(xy, marker_xy)}
            for i, xy in idxs_balls.items()]


def _session(root: Path, name: str, label_rows, radar_rows=None,
             episode=False, meta=None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    _jsonl(d / ("episode.jsonl" if episode else "dataset.jsonl"), label_rows)
    if radar_rows is not None:
        _jsonl(d / "radar.jsonl", radar_rows)
    if meta is not None:
        _w(d / "meta.json", json.dumps(meta))
    return d


def _tags_of(res, skill):
    return [r for r in res["tags"] if r["skill_tag"] == skill]


class TestSwitchEvents(unittest.TestCase):
    def test_lb_press_makes_switch_segment(self):
        """Two LB depresses -> two switch segments at press time."""
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={10: ["LEFT_SHOULDER"],
                                            11: ["LEFT_SHOULDER"],
                                            30: ["LEFT_SHOULDER"]})
            d = _session(Path(td), "sess_lb", rows)
            res = st.tag_session(st.load_session(d))
            sw = _tags_of(res, "switch")
            self.assertEqual(len(sw), 2)          # held run = ONE press
            self.assertEqual(sw[0]["i0"], 10)
            self.assertAlmostEqual(sw[0]["t0"], 10 * DT, places=3)
            self.assertEqual(sw[1]["i0"], 30)
            self.assertEqual(sw[0]["evidence"]["press"], "LEFT_SHOULDER")

    def test_record_fc_keynames_map_to_tokens(self):
        """session1-era rows carry key NAMES in 'keys', no 'buttons'."""
        with tempfile.TemporaryDirectory() as td:
            rows = [{"t": round(i * DT, 3), "file": f"frames/{i+1:06d}.jpg",
                     "keys": (["KeyQ"] if i == 12 else ["KeyS"] if i == 20
                              else ["ArrowUp"])} for i in range(40)]
            d = _session(Path(td), "sess_fc", rows)
            res = st.tag_session(st.load_session(d))
            self.assertEqual(len(_tags_of(res, "switch")), 1)
            self.assertEqual(len(res["tags"]), 2)   # switch + pass candidate


class TestPassCandidates(unittest.TestCase):
    def test_south_depress_with_ball_handoff(self):
        """SOUTH + ball relocates inside the window -> pass segment."""
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={20: ["SOUTH"]})
            balls = {i: (0.40, 0.50) for i in range(50)}
            for i in range(22, 50):               # ball leaves the foot
                balls[i] = (0.40 + (i - 21) * 0.05, 0.50)
            d = _session(Path(td), "sess_pass", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            pa = _tags_of(res, "pass")
            self.assertEqual(len(pa), 1)
            self.assertEqual(pa[0]["i0"], 20)
            self.assertTrue(pa[0]["evidence"]["ball_moved"])

    def test_south_depress_no_radar_null_tag(self):
        """The required no-radar degradation: candidate logged, tag null."""
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={20: ["SOUTH"]})
            d = _session(Path(td), "sess_noradar", rows)   # no radar.jsonl
            res = st.tag_session(st.load_session(d))
            nulls = [r for r in res["tags"] if r["skill_tag"] is None]
            self.assertEqual(len(nulls), 1)
            self.assertEqual(nulls[0]["reason"], "no_radar")
            self.assertEqual(res["coverage"]["tags"]["pass"], 0)

    def test_south_depress_no_handoff_null(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={20: ["SOUTH"]})
            balls = {i: (0.40, 0.50) for i in range(50)}   # ball never moves
            d = _session(Path(td), "sess_still", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            nulls = [r for r in res["tags"] if r["skill_tag"] is None]
            self.assertEqual(nulls[0]["reason"], "no_handoff")

    def test_marker_jump_counts_as_handoff(self):
        """Marker teleport after SOUTH = control moved to the receiver."""
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={20: ["SOUTH"]})
            radar = []
            for i in range(50):
                mxy = (0.4, 0.5) if i <= 21 else (0.75, 0.5)  # teleport
                radar.append({"i": i, "t": round(i * DT, 3), "ok": True,
                              "n": 6, "blobs": _blobs((0.4, 0.5), mxy)})
            d = _session(Path(td), "sess_mark", rows, radar_rows=radar)
            res = st.tag_session(st.load_session(d))
            self.assertEqual(len(_tags_of(res, "pass")), 1)


class TestShotCandidates(unittest.TestCase):
    def test_east_in_opponent_third_is_shot(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={25: ["EAST"]})
            balls = {i: (0.80, 0.50) for i in range(50)}    # x>=2/3 = opp third
            d = _session(Path(td), "sess_shot", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            self.assertEqual(len(_tags_of(res, "shot")), 1)

    def test_east_in_own_half_is_null(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={25: ["EAST"]})
            balls = {i: (0.40, 0.50) for i in range(50)}
            d = _session(Path(td), "sess_mid", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            nulls = [r for r in res["tags"] if r["skill_tag"] is None]
            self.assertEqual(nulls[0]["reason"], "not_opp_third")

    def test_attack_direction_left_flips_third(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(50, presses={25: ["EAST"]})
            balls = {i: (0.15, 0.50) for i in range(50)}   # left third
            d = _session(Path(td), "sess_left", rows,
                         radar_rows=_radar_rows(balls))
            cfg = st.TagConfig(attack_direction="left")
            res = st.tag_session(st.load_session(d), cfg)
            self.assertEqual(len(_tags_of(res, "shot")), 1)


class TestDefenseWindows(unittest.TestCase):
    def test_ball_in_own_third_with_input_is_defense(self):
        with tempfile.TemporaryDirectory() as td:
            presses = {i: ["SOUTH"] for i in range(20, 32)}  # active input
            rows = _label_rows(60, presses=presses)
            balls = {i: (0.10, 0.50) for i in range(60)}   # own third (right att.)
            d = _session(Path(td), "sess_def", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            df = _tags_of(res, "defense")
            self.assertEqual(len(df), 1)
            self.assertEqual(df[0]["i0"], 20)
            self.assertEqual(df[0]["i1"], 31)
            self.assertGreaterEqual(df[0]["evidence"]["window_s"], 0.8)

    def test_idle_input_is_not_defense(self):
        """Ball parked in own third but the human does nothing -> no window."""
        with tempfile.TemporaryDirectory() as td:
            rows = _label_rows(60)                          # no presses
            balls = {i: (0.10, 0.50) for i in range(60)}
            d = _session(Path(td), "sess_idle", rows,
                         radar_rows=_radar_rows(balls))
            res = st.tag_session(st.load_session(d))
            self.assertEqual(_tags_of(res, "defense"), [])


class TestEndToEnd(unittest.TestCase):
    def _two_session_root(self, td):
        root = Path(td)
        s1 = _session(root, "human_a", _label_rows(30, presses={
            5: ["LEFT_SHOULDER"], 12: ["SOUTH"]}),
            radar_rows=_radar_rows({i: (0.4 + (i > 13) * 0.3, 0.5)
                                    for i in range(30)}),
            meta={"episode_type": "human_pilot"})
        s2 = _session(root, "bot_round_x", _label_rows(30), episode=True,
                      meta={"episode_type": "bot_eval"})
        return s1, s2

    def test_tag_all_and_stable_sha(self):
        with tempfile.TemporaryDirectory() as td:
            s1, s2 = self._two_session_root(td)
            sessions = [{"dir": str(s1), "label_source": "HUMAN"},
                        {"dir": str(s2), "label_source": "bot_observation"}]
            res = st.tag_all(sessions, st.TagConfig())
            out = Path(td) / "skill_tags.jsonl"
            sha1 = st.write_tags(out, res)
            res2 = st.tag_all(sessions, st.TagConfig())
            sha2 = st.write_tags(out, res2)
            self.assertEqual(sha1, sha2)
            self.assertEqual(sha1, hashlib.sha256(
                out.read_bytes()).hexdigest())
            cov = {c["session"]: c for c in res["coverage"]}
            self.assertEqual(cov["human_a"]["tags"]["switch"], 1)
            self.assertEqual(cov["human_a"]["tags"]["pass"], 1)
            self.assertEqual(cov["bot_round_x"]["label_source"],
                             "bot_observation")
            self.assertEqual(res["summary"]["totals"]["switch"], 1)

    def test_ledger_discovery_valid_only(self):
        with tempfile.TemporaryDirectory() as td:
            s1, s2 = self._two_session_root(td)
            ledger = Path(td) / "ledger.jsonl"
            _jsonl(ledger, [
                {"id": "human_a", "dir": str(s1), "episode_type": "human_pilot",
                 "state": "VALID"},
                {"id": "bot_round_x", "dir": str(s2),
                 "episode_type": "bot_eval", "state": "VALID"},
                {"id": "s3", "dir": str(s1), "episode_type": "human_demo",
                 "state": "INVALID"}])
            found = st.discover_from_ledger(ledger)
            self.assertEqual(sorted(r["id"] for r in found),
                             ["bot_round_x", "human_a"])
            ha = next(r for r in found if r["id"] == "human_a")
            self.assertEqual(ha["label_source"], "HUMAN")


class TestRunbook(unittest.TestCase):
    def test_runbook_exists_with_parseable_headings(self):
        p = REPO / "docs" / "PILOT_RUNBOOK.md"
        self.assertTrue(p.exists(), "docs/PILOT_RUNBOOK.md must exist")
        text = p.read_text(encoding="utf-8")
        headings = [ln for ln in text.splitlines() if ln.startswith("##")]
        self.assertGreaterEqual(len(headings), 4)
        joined = text.lower()
        for needle in ("attack", "defense", "mixed", "pilot_qa",
                       "--gameplay-version", "exit 4"):
            self.assertIn(needle, joined)


if __name__ == "__main__":
    unittest.main()
