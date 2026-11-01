"""Unit tests for agent/dataset_qa.py (job T-109). All synthetic -- no game,
no capture, no pad, no torch/cv2/vgamepad. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.dataset_qa_test -v   (from repo root)
    .venv/Scripts/python.exe agent/dataset_qa_test.py               (or directly)

Record dirs are fabricated in a temp dir: dataset.jsonl / episode.jsonl /
keys.jsonl / radar.jsonl / meta.json / frames/*.jpg plus a ledger.jsonl and a
bc/holdout.json wherever the test needs them.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import dataset_qa as dq  # noqa: E402


def _w(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _jsonl(path: Path, rows: list[dict]) -> Path:
    return _w(path, "".join(json.dumps(r) + "\n" for r in rows))


def _dataset_rows(n: int, t0: float = 0.0, dt: float = 0.08,
                  keys=None) -> list[dict]:
    return [{"t": round(t0 + k * dt, 3), "file": f"frames/{k:06d}.jpg",
             "keys": list(keys or [])} for k in range(n)]


def _episode_rows(n: int, t0: float = 0.0, dt: float = 0.08) -> list[dict]:
    return [{"i": k + 1, "t": round(t0 + k * dt, 3), "buttons": [], "held": [],
             "lt": 0, "rt": 0, "lx": 0.0, "ly": 0.0, "gate": 1, "lat_ms": 1.5}
            for k in range(n)]


def _make_session(root: Path, name: str, n: int = 6,
                  rows: list[dict] | None = None, frames: bool = True,
                  episode: bool = False, meta: dict | None = None) -> Path:
    d = root / name
    (d / "frames").mkdir(parents=True, exist_ok=True)
    if episode:
        _jsonl(d / "episode.jsonl", rows if rows is not None else _episode_rows(n))
    else:
        _jsonl(d / "dataset.jsonl", rows if rows is not None else _dataset_rows(n))
    if frames:
        base = 1 if episode else 0     # episode.jsonl i is 1-based (play_bc_pad)
        for k in range(base, base + n):
            _w(d / "frames" / f"{k:06d}.jpg", f"jpeg-bytes-{name}-{k}")
    if meta is not None:
        _w(d / "meta.json", json.dumps(meta))
    return d


def _ledger_row(d: Path, sid: str, etype: str = "human_demo",
                state: str = "VALID", frames: int = 6,
                checked: str = "2026-11-01T00:00:00") -> dict:
    return {"id": sid, "dir": str(d), "episode_type": etype, "state": state,
            "checked": checked, "usable_for": ["train", "eval"],
            "actions": {"frames": frames}}


def _write_ledger(root: Path, rows: list[dict]) -> Path:
    return _jsonl(root / "out" / "fc" / "ledger.jsonl", rows)


class TestDiscovery(unittest.TestCase):
    def test_discovery_happy_path(self):
        """auto_train's resolution: VALID human_demo + human_correction-with-
        train in, INVALID and bot_eval rows out."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _make_session(root, "sA")
            s2 = _make_session(root, "sB")
            s3 = _make_session(root, "sC")
            s4 = _make_session(root, "sD")
            _write_ledger(root, [
                _ledger_row(s1, "sA", "human_demo", "VALID"),
                _ledger_row(s2, "sB", "human_correction", "VALID"),
                _ledger_row(s3, "sC", "human_demo", "INVALID"),
                _ledger_row(s4, "sD", "bot_eval", "VALID")])
            found = dq.discover_human_sessions(root / "out" / "fc" / "ledger.jsonl")
            self.assertEqual(sorted(s["id"] for s in found), ["sA", "sB"])

    def test_discovery_correction_without_train_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _make_session(root, "sA")
            row = _ledger_row(s1, "sA", "human_correction", "VALID")
            row["usable_for"] = ["eval"]          # no "train" -> not a label
            _write_ledger(root, [row])
            found = dq.discover_human_sessions(root / "out" / "fc" / "ledger.jsonl")
            self.assertEqual(found, [])


class TestSplitsAndLeakage(unittest.TestCase):
    def _three_sessions(self, root: Path):
        ds = []
        rows = []
        for k, (name, chk) in enumerate(
                [("s1", "2026-10-18T01:00:00"), ("s2", "2026-10-22T01:00:00"),
                 ("s3", "2026-11-01T12:00:00")]):
            d = _make_session(root, name)
            ds.append(d)
            rows.append(_ledger_row(d, name, checked=chk))
        return ds, rows

    def test_val_holdout_excluded_from_train(self):
        """holdout = the lock file; val = newest VALID; train = the rest."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, rows = self._three_sessions(root)
            splits = dq.assign_splits(rows, ["s2"], val_count=1)
            self.assertEqual(splits["holdout_sessions"], ["s2"])
            self.assertEqual(splits["val_sessions"], ["s3"])   # newest
            self.assertEqual(splits["train_sessions"], ["s1"])
            flat = (splits["train_sessions"] + splits["val_sessions"]
                    + splits["holdout_sessions"])
            self.assertEqual(len(flat), len(set(flat)))

    def test_newest_is_holdout_falls_back(self):
        """When the newest VALID session IS the locked holdout, val moves to
        the next newest -- the holdout is never used for early stopping."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, rows = self._three_sessions(root)
            splits = dq.assign_splits(rows, ["s3"], val_count=1)
            self.assertEqual(splits["val_sessions"], ["s2"])
            self.assertEqual(splits["train_sessions"], ["s1"])
            self.assertNotIn("s3", splits["train_sessions"])

    def test_frame_random_split_prohibited(self):
        v = dq.check_split_spec({"method": "frame_random",
                                 "train_sessions": ["a"], "val_sessions": ["b"]})
        self.assertTrue(any("prohibited" in x for x in v))
        ok = dq.check_split_spec({"method": "session",
                                  "train_sessions": ["a"], "val_sessions": ["b"],
                                  "holdout_sessions": ["c"]})
        self.assertEqual(ok, [])
        dup = dq.check_split_spec({"method": "session",
                                   "train_sessions": ["a", "b"],
                                   "val_sessions": ["b"]})
        self.assertTrue(any("more than one split" in x for x in dup))

    def test_leakage_duplicate_frames_across_splits(self):
        """Identical frame bytes in sessions on different sides of the split =
        leakage."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _make_session(root, "tr", n=3)
            s2 = _make_session(root, "va", n=3)
            # identical content -> same sha256 -> duplicate
            _w(s2 / "frames" / "000000.jpg", "jpeg-bytes-tr-0")
            rows = [_ledger_row(s1, "tr"), _ledger_row(s2, "va")]
            splits = {"method": "session", "train_sessions": ["tr"],
                      "val_sessions": ["va"], "holdout_sessions": []}
            fh = {"tr": dq._frame_hashes(s1), "va": dq._frame_hashes(s2)}
            rep = dq.leakage_report(rows, splits, fh)
            self.assertEqual(rep["verdict"], "FAIL")
            kinds = {f["kind"] for f in rep["findings"]}
            self.assertIn("duplicate_frames", kinds)

    def test_leakage_clean_splits_pass(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _make_session(root, "tr", n=3)
            s2 = _make_session(root, "va", n=3)
            rows = [_ledger_row(s1, "tr"), _ledger_row(s2, "va")]
            splits = {"method": "session", "train_sessions": ["tr"],
                      "val_sessions": ["va"], "holdout_sessions": []}
            fh = {"tr": dq._frame_hashes(s1), "va": dq._frame_hashes(s2)}
            rep = dq.leakage_report(rows, splits, fh)
            self.assertEqual(rep["verdict"], "PASS")


class TestSessionQA(unittest.TestCase):
    def test_happy_session_passes(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "ok_sess", n=6)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "ok_sess"))
            self.assertEqual(rep["verdict"], "PASS", rep["reasons"])
            self.assertEqual(rep["label_source"], "HUMAN")
            self.assertEqual(rep["frames"], 6)

    def test_monotonic_violation_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _dataset_rows(6)
            rows[3]["t"] = rows[1]["t"] - 0.5   # clock went backwards
            d = _make_session(Path(td), "bad_t", rows=rows)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "bad_t"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertTrue(any("regression" in r for r in rep["reasons"]))
            self.assertFalse(rep["checks"]["timestamps"]["ok"])

    def test_schema_missing_field_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _dataset_rows(4)
            del rows[2]["file"]
            d = _make_session(Path(td), "bad_schema", rows=rows)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "bad_schema"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertFalse(rep["checks"]["schema"]["ok"])

    def test_pad_owner_multi_fails(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "two_pads")
            _w(d.parent / "two_pads.stdout.log",
               "[pad] policy=a.pt\n[pad] policy=b.pt\n")
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "two_pads"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertTrue(rep["checks"]["pad_lifecycle"]["flagged"])
            self.assertEqual(rep["checks"]["pad_lifecycle"]["owners"], 2)

    def test_record_completeness_tracker_fails(self):
        """A row carrying SOME T-106 tracker keys must carry ALL ten."""
        with tempfile.TemporaryDirectory() as td:
            rows = _dataset_rows(4)
            rows[1]["tracker_version"] = 1
            rows[1]["evaluable"] = True          # 2 of 10 -> incomplete
            d = _make_session(Path(td), "partial_trk", rows=rows)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "partial_trk"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertFalse(rep["checks"]["record_completeness"]["ok"])

    def test_missing_frame_files_fail(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "no_frames", n=4, frames=False)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "no_frames"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertTrue(any("without a JPEG" in r for r in rep["reasons"]))

    def test_missing_i_gap_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [{"i": i, "t": i * 0.08, "file": f"frames/{i:06d}.jpg",
                     "keys": []} for i in (0, 1, 3, 4)]   # i=2 missing
            d = _make_session(Path(td), "gap_i", rows=rows, n=4)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "gap_i"))
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertEqual(rep["checks"]["frame_gaps"]["missing_i"], 1)

    def test_episode_jsonl_runs_t107_g1(self):
        """Dirs carrying episode.jsonl get the evaluator's G1 verdict verbatim."""
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "bot_round_x", episode=True, n=6)
            rep = dq.qa_dataset_dir(d, _ledger_row(d, "bot_round_x", "bot_eval"))
            self.assertIn("t107_g1", rep)
            self.assertEqual(rep["t107_g1"]["g1"]["verdict"], "PASS")
            self.assertEqual(rep["verdict"], "PASS")
            self.assertEqual(rep["label_source"], "bot_observation")

    def test_label_source_tagging(self):
        self.assertEqual(dq.label_source_of("human_demo", "s1"), "HUMAN")
        self.assertEqual(dq.label_source_of("human_correction", "s3"),
                         "human_correction")
        self.assertEqual(dq.label_source_of("bot_eval", "pad_run1"),
                         "bot_observation")
        self.assertEqual(dq.label_source_of(None, "bot_round_v4_r1"),
                         "bot_observation")


class TestManifest(unittest.TestCase):
    def test_manifest_deterministic(self):
        """Same inputs -> byte-identical manifest (created_at injectable)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1 = _make_session(root, "s1", n=3)
            d2 = _make_session(root, "s2", n=3)
            d3 = _make_session(root, "s3", n=3)
            rows = [_ledger_row(d1, "s1", checked="2026-10-18T01:00:00"),
                    _ledger_row(d2, "s2", checked="2026-10-22T01:00:00"),
                    _ledger_row(d3, "s3", checked="2026-11-01T12:00:00")]
            qa = {r["id"]: dq.qa_dataset_dir(Path(r["dir"]), r) for r in rows}
            splits = dq.assign_splits(rows, ["s3"], val_count=1)
            src = {r["id"]: dq._source_hashes(Path(r["dir"])) for r in rows}
            fi = {r["id"]: {"dir": "frames", "count": 3, "label_rows": 3,
                            "missing": 0,
                            "merkle_sha256": dq._merkle_root(
                                list(dq._frame_hashes(Path(r["dir"])).values()))}
                  for r in rows}
            lk = {"verdict": "PASS", "findings": []}
            kw = dict(root=root, feature_schema_hash="abc123",
                      encoder_hash="def456", now="2026-11-02T00:00:00")
            m1 = dq.build_manifest(rows, qa, splits, src, fi, lk, **kw)
            m2 = dq.build_manifest(rows, qa, splits, src, fi, lk, **kw)
            self.assertEqual(json.dumps(m1, sort_keys=True),
                             json.dumps(m2, sort_keys=True))
            e1 = next(e for e in m1["sessions"] if e["id"] == "s1")
            self.assertEqual(e1["split"], "train")
            self.assertIn("dataset.jsonl", e1["sources"])
            self.assertEqual(len(e1["sources"]["dataset.jsonl"]), 64)
            self.assertEqual(m1["normalizer_version"], "raw_v1")
            self.assertEqual(m1["split"]["counts"]["train"]["frames"], 3)
            self.assertEqual(m1["split"]["counts"]["holdout"]["sessions"], 1)

    def test_manifest_source_sha256_changes_with_content(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "sx", n=2)
            h1 = dq._source_hashes(d)
            _w(d / "dataset.jsonl",
               (d / "dataset.jsonl").read_text() + " ")
            h2 = dq._source_hashes(d)
            self.assertNotEqual(h1["dataset.jsonl"], h2["dataset.jsonl"])


class TestAuditEndToEnd(unittest.TestCase):
    def test_audit_full_pipeline(self):
        """discovery -> qa -> split -> leakage, against a fabricated root."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _make_session(root / "out" / "fc" / "dataset", "session1", n=4)
            s2 = _make_session(root / "out" / "fc" / "dataset", "session2", n=4)
            s3 = _make_session(root / "out" / "fc" / "dataset", "kb2", n=4)
            _write_ledger(root, [
                _ledger_row(s1, "session1", checked="2026-10-18T01:00:00"),
                _ledger_row(s2, "session2", checked="2026-10-22T01:00:00"),
                _ledger_row(s3, "kb2", checked="2026-11-01T12:00:00")])
            _w(root / "out" / "fc" / "bc" / "holdout.json",
               json.dumps({"sessions": ["session2"]}))
            rep = dq.audit(root)
            self.assertEqual(rep["sessions_discovered"], 3)
            self.assertEqual(rep["split"]["train_sessions"], ["session1"])
            self.assertEqual(rep["split"]["val_sessions"], ["kb2"])
            self.assertEqual(rep["split"]["holdout_sessions"], ["session2"])
            self.assertEqual(rep["leakage"]["verdict"], "PASS")
            for sid in ("session1", "session2", "kb2"):
                self.assertEqual(rep["qa"][sid]["verdict"], "PASS")
                self.assertTrue(rep["sources"][sid]["dataset.jsonl"])


if __name__ == "__main__":
    unittest.main()
