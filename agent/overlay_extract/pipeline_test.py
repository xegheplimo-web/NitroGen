"""Unit tests for agent/overlay_extract/pipeline.py (T-117, GIAI ĐOẠN 5 lock).

The PortableFileLock suite simulates a second process with a second file
handle/thread: Windows byte-range locks (msvcrt) and POSIX flock both exclude
overlapping handles in the same process, so thread tests are faithful.

    .venv/Scripts/python.exe -m unittest agent.overlay_extract.pipeline_test -v
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

try:
    from agent.overlay_extract.pipeline import (PortableFileLock, extract,
                                                frame_at, source_id)
    from agent.overlay_extract.storage import atomic_json, read_jsonl
    from agent.overlay_extract.core_test import build_fixture
except ImportError:  # discovered as overlay_extract.* (agent/ on sys.path)
    from overlay_extract.pipeline import (PortableFileLock, extract,  # type: ignore
                                          frame_at, source_id)
    from overlay_extract.storage import atomic_json, read_jsonl  # type: ignore
    from overlay_extract.core_test import build_fixture  # type: ignore


class TestPortableFileLock(unittest.TestCase):
    def test_fcntl_absent_on_windows(self):
        if os.name != "nt":
            self.skipTest("Windows-only assertion")
        lock_path = Path(tempfile.mkdtemp()) / "x.lock"
        lock = PortableFileLock(lock_path)
        self.assertTrue(lock.acquire())
        import msvcrt  # noqa: F401 -- proves the win32 branch is live
        self.assertNotIn("fcntl", sys.modules)
        lock.close()

    def test_second_handle_excluded_then_acquires_after_release(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.lock"
            first = PortableFileLock(path)
            self.assertTrue(first.acquire())
            # A second process simulation: separate handle, same path.
            second = PortableFileLock(path)
            self.assertFalse(second.acquire())          # non-blocking == LOCK_NB
            first.release()
            self.assertTrue(second.acquire())
            second.close()
            first.close()

    def test_contention_across_threads(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.lock"
            holder = PortableFileLock(path)
            self.assertTrue(holder.acquire())
            result = {}
            def contender():
                rival = PortableFileLock(path)
                result["acquired"] = rival.acquire()
                rival.close()
            t = threading.Thread(target=contender)
            t.start()
            t.join(10)
            self.assertFalse(result["acquired"])
            holder.close()

    def test_timeout_polls_until_deadline(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.lock"
            holder = PortableFileLock(path)
            self.assertTrue(holder.acquire())
            rival = PortableFileLock(path)
            t0 = time.monotonic()
            self.assertFalse(rival.acquire(timeout=.3))
            self.assertGreaterEqual(time.monotonic() - t0, .25)
            holder.release()
            self.assertTrue(rival.acquire(timeout=1.0))
            rival.close()
            holder.close()

    def test_context_manager_releases(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.lock"
            with PortableFileLock(path) as lock:
                self.assertTrue(lock.acquire())
            rival = PortableFileLock(path)
            self.assertTrue(rival.acquire())
            rival.close()


class TestIngestionGuard(unittest.TestCase):
    def test_url_ingestion_is_restricted(self):
        self.assertEqual(source_id("https://youtu.be/3Kl7BAhPG5A"), "3Kl7BAhPG5A")
        with self.assertRaises(ValueError):
            source_id("http://127.0.0.1/admin")
        with self.assertRaises(ValueError):
            source_id("https://www.youtube.com/playlist?list=abc")


class TestExtract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_timestamp_not_derived_from_index(self):
        _, pts = frame_at(self.fixture["video"], .050)
        self.assertAlmostEqual(pts, 50, delta=.01)
        self.assertNotAlmostEqual(pts, 2/60*1000, delta=1)

    def test_checkpoint_resume_truncates_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            result = extract(self.fixture["video"], self.fixture["profile_path"],
                             "fixture", out, max_frames=18)
            self.assertFalse(result["processing_completed"])
            raw = out / "controller_raw/fixture.jsonl"
            # Bad shutdown mid-write: garbage tail after the last commit.
            with raw.open("ab") as f:
                f.write(b'{"unfinished":')
            result = extract(self.fixture["video"], self.fixture["profile_path"],
                             "fixture", out)
            rows = list(read_jsonl(raw))
            self.assertTrue(result["processing_completed"])
            self.assertTrue(result["resumed"])
            self.assertEqual(len(rows), 96)
            self.assertEqual([r["frame_index"] for r in rows], list(range(96)))
            for got, want in zip([r["source_timestamp_ms"] for r in rows],
                                 self.fixture["timestamps"]):
                self.assertAlmostEqual(got, want, delta=1e-3)
            self.assertEqual(result["verified_clean_hours"], 0)
            self.assertTrue(result["parquet_roundtrip"]["roundtrip_passed"])
            self.assertTrue(all((out / r["frame_path"]).is_file() for r in rows))
            done = extract(self.fixture["video"], self.fixture["profile_path"],
                           "fixture", out)
            self.assertTrue(done["already_complete"])

    def test_changed_profile_cannot_mix_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            extract(self.fixture["video"], self.fixture["profile_path"],
                    "fixture", out, max_frames=5)
            profile = copy.deepcopy(self.fixture["profile"])
            profile["deadzone"] = .1
            altered = out / "different.json"
            atomic_json(altered, profile)
            with self.assertRaisesRegex(ValueError, "Source/profile changed"):
                extract(self.fixture["video"], altered, "fixture", out)

    def test_extract_refuses_while_lock_held(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            held = PortableFileLock(out / "checkpoints" / "fixture.lock")
            self.assertTrue(held.acquire())
            try:
                with self.assertRaisesRegex(ValueError, "active extraction"):
                    extract(self.fixture["video"], self.fixture["profile_path"],
                            "fixture", out)
            finally:
                held.close()

    def test_held_lock_released_after_extract(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            extract(self.fixture["video"], self.fixture["profile_path"],
                    "fixture", out, max_frames=3)
            # Lock released on exit: a second handle can take it immediately.
            rival = PortableFileLock(out / "checkpoints" / "fixture.lock")
            self.assertTrue(rival.acquire())
            rival.close()


if __name__ == "__main__":
    unittest.main()
