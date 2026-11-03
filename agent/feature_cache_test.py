"""Unit tests for agent/feature_cache.py (job T-109). All synthetic -- no game,
no capture, no torch/cv2: the radar extractor, frame loader and encoder are all
injected fakes. numpy + stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.feature_cache_test -v
    .venv/Scripts/python.exe agent/feature_cache_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent import feature_cache as fc  # noqa: E402


def _w(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def _jsonl(path: Path, rows: list[dict]) -> Path:
    return _w(path, "".join(json.dumps(r) + "\n" for r in rows))


def _dataset_rows(n: int, keys=None) -> list[dict]:
    return [{"t": k * 0.08, "file": f"frames/{k:06d}.jpg",
             "keys": list(keys or [])} for k in range(n)]


def _episode_rows(n: int) -> list[dict]:
    return [{"i": k + 1, "t": k * 0.08, "buttons": [], "held": [],
             "lx": 0.0, "ly": 0.0, "lt": 0, "rt": 0, "gate": 1, "lat_ms": 1.0}
            for k in range(n)]


def _make_session(root: Path, name: str, n: int = 5,
                  rows: list[dict] | None = None, episode: bool = False,
                  frames: bool = True) -> Path:
    d = root / name
    (d / "frames").mkdir(parents=True, exist_ok=True)
    if episode:
        _jsonl(d / "episode.jsonl", rows if rows is not None else _episode_rows(n))
    else:
        _jsonl(d / "dataset.jsonl", rows if rows is not None else _dataset_rows(n))
    if frames:
        base = 1 if episode else 0
        for k in range(base, base + n):
            _w(d / "frames" / f"{k:06d}.jpg", b"\xff\xd8fake-jpeg")
    return d


def _fake_radar(n_frame: int):
    """Deterministic radar.extract stand-in: ball drifts right, marker fixed."""
    return {"ok": True, "n": 24,
            "blobs": [
                {"x": 0.5, "y": 0.5, "area": 20, "r": 200, "g": 200, "b": 200,
                 "cls": "own"},
                {"x": 0.2, "y": 0.8, "area": 20, "r": 200, "g": 200, "b": 200,
                 "cls": "own"},
                {"x": 0.8, "y": 0.2, "area": 20, "r": 200, "g": 20, "b": 20,
                 "cls": "opp"},
                {"x": 0.3, "y": 0.3, "area": 30, "r": 230, "g": 170, "b": 0,
                 "cls": "marker"},
                {"x": 0.1 + n_frame * 0.01, "y": 0.4, "area": 9,
                 "r": 250, "g": 250, "b": 250, "cls": "own"}],
            "own": [], "opp": [],
            "ball": {"x": 0.1 + n_frame * 0.01, "y": 0.4, "area": 9,
                     "r": 250, "g": 250, "b": 250, "cls": "own"},
            "box": [0, 0, 1, 1]}


class _FakeFrames:
    """frame_loader stand-in: returns (bgr_sentinel, rgb ramp per frame)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, path: Path):
        k = self.calls
        self.calls += 1
        bgr = {"frame": path.name}
        rgb = np.full((256, 256, 3), k / 255.0, dtype=np.float32)
        return bgr, rgb


class _FakeEmbedder:
    """Returns the input's mean as a 4-d 'embedding'; records every stack."""
    batch = 4

    def __init__(self):
        self.stacks = []

    def embed_batch(self, stacks):
        self.stacks.extend(list(stacks))
        return np.asarray([[s.mean()] * 4 for s in stacks], dtype=np.float32)


def _build(d: Path, out: Path, n_frames: int, **kw):
    frames = _FakeFrames()
    embedder = kw.pop("embedder", None)
    calls = {"n": 0}

    def extract(_bgr):
        r = _fake_radar(calls["n"])
        calls["n"] += 1
        return r

    args = dict(session_dir=d, out_path=out, label_source="HUMAN",
                source_sha256=None, encoder_hash="enc_hash_x",
                fsh=fc.feature_schema_hash(fc.EMB_DIM), extract_fn=extract,
                embedder=embedder, frame_loader=frames,
                now="2026-11-02T00:00:00")
    args.update(kw)
    return fc.build_session_cache(**args)


def _meta(npz: Path) -> dict:
    with np.load(npz, allow_pickle=False) as z:
        return json.loads(str(z["_meta"]))


class TestRadarVec(unittest.TestCase):
    def test_vec_schema_and_determinism(self):
        res = _fake_radar(0)
        v1 = fc.radar_state_to_vec(res, None, 0.08)
        v2 = fc.radar_state_to_vec(res, None, 0.08)
        self.assertEqual(len(v1), fc.RADAR_DIM)
        self.assertEqual(v1, v2)
        names = fc.RADAR_FEATURE_NAMES
        d = dict(zip(names, v1))
        self.assertEqual(d["ok"], 1.0)
        self.assertEqual(d["ball_present"], 1.0)
        self.assertEqual(d["marker_present"], 1.0)
        self.assertAlmostEqual(d["ball_x"], 0.1, places=5)

    def test_vec_not_ok_neutral(self):
        v = dict(zip(fc.RADAR_FEATURE_NAMES,
                     fc.radar_state_to_vec({"ok": False}, None, None)))
        self.assertEqual(v["ok"], 0.0)
        self.assertEqual(v["ball_present"], 0.0)
        self.assertEqual(v["marker_ball_dist"], fc.MAX_DIST)

    def test_vec_velocity_from_prev(self):
        prev = {"ball": (0.1, 0.4), "marker": (0.3, 0.3)}
        v = dict(zip(fc.RADAR_FEATURE_NAMES,
                     fc.radar_state_to_vec(_fake_radar(2), prev, 0.1)))
        # ball moved +0.02 x over dt=0.1 -> +0.2 frac/s
        self.assertAlmostEqual(v["ball_vx"], 0.2, places=4)
        self.assertEqual(v["ball_vy"], 0.0)


class TestCacheBuild(unittest.TestCase):
    def test_metadata_completeness(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "s1", n=5)
            out = Path(td) / "c.npz"
            meta = _build(d, out, 5)
            for k in ("session_id", "created_at", "feature_schema_hash",
                      "encoder_hash", "normalizer_version", "source_sha256",
                      "label_source", "frames", "radar_features", "emb_dim",
                      "stack"):
                self.assertIn(k, meta, k)
            self.assertEqual(meta["session_id"], "s1")
            self.assertEqual(meta["label_source"], "HUMAN")
            self.assertEqual(meta["frames"], 5)
            persisted = _meta(out)
            self.assertEqual(persisted["feature_schema_hash"],
                             meta["feature_schema_hash"])
            with np.load(out) as z:
                self.assertEqual(z["radar_feat"].shape, (5, fc.RADAR_DIM))
                self.assertEqual(z["labels_buttons"].shape, (5, 21))
                self.assertNotIn("emb", z.files)

    def test_label_source_and_labels_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [{"t": k * 0.08, "file": f"frames/{k:06d}.jpg",
                     "buttons": ["SOUTH"], "lx": 0.5, "ly": -0.25,
                     "lt": 0, "rt": 1} for k in range(3)]
            d = _make_session(Path(td), "bot_round_t", episode=True, n=3,
                              rows=rows)
            out = Path(td) / "bot.npz"
            meta = _build(d, out, 3, label_source="bot_observation")
            self.assertEqual(meta["label_source"], "bot_observation")
            with np.load(out) as z:
                from nitrogen.shared import BUTTON_ACTION_TOKENS
                s_idx = BUTTON_ACTION_TOKENS.index("SOUTH")
                self.assertTrue((z["labels_buttons"][:, s_idx] == 1).all())
                np.testing.assert_allclose(z["labels_axes"][0],
                                           [0.5, -0.25, 0, 1])

    def test_keyboard_keys_map_to_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            # VK 83 = SOUTH (build_bc_dataset.VK_TO_TOKEN)
            d = _make_session(Path(td), "kb", n=3, rows=_dataset_rows(3, keys=[83]))
            out = Path(td) / "kb.npz"
            _build(d, out, 3)
            with np.load(out) as z:
                from nitrogen.shared import BUTTON_ACTION_TOKENS
                s_idx = BUTTON_ACTION_TOKENS.index("SOUTH")
                self.assertTrue((z["labels_buttons"][:, s_idx] == 1).all())

    def test_embeddings_align_and_clamp_at_session_start(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "s2", n=6)
            out = Path(td) / "e.npz"
            emb = _FakeEmbedder()
            meta = _build(d, out, 6, embedder=emb)
            self.assertEqual(meta["emb_dim"], 4)
            with np.load(out) as z:
                self.assertEqual(z["emb"].shape, (6, 4))
            # pos 0 stack: [img0, img0, img0] (train_bc clamp, j = i)
            s0 = emb.stacks[0]
            self.assertEqual(s0.shape, (256, 256, 9))
            np.testing.assert_allclose(s0[:, :, :3], 0.0)
            np.testing.assert_allclose(s0[:, :, 3:6], 0.0)
            np.testing.assert_allclose(s0[:, :, 6:9], 0.0)
            # pos 2 stack: [img0, img1, img2]
            s2 = emb.stacks[2]
            np.testing.assert_allclose(s2[:, :, :3], 0.0)
            np.testing.assert_allclose(s2[:, :, 3:6], 1 / 255.0, atol=1e-6)
            np.testing.assert_allclose(s2[:, :, 6:9], 2 / 255.0, atol=1e-6)

    def test_skipped_when_no_frames(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "empty", n=3, frames=False)
            out = Path(td) / "nope.npz"
            meta = _build(d, out, 3)
            self.assertEqual(meta["status"], "skipped")
            self.assertFalse(out.exists())

    def test_source_sha256_stability(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "sx", n=3)
            out = Path(td) / "c.npz"
            meta = _build(d, out, 3)
            self.assertEqual(meta["source_sha256"],
                             fc.sha256_file(d / "dataset.jsonl"))


class TestInvalidation(unittest.TestCase):
    def _mk(self, td: str, name="s1"):
        d = _make_session(Path(td), name, n=4)
        out = Path(td) / f"{name}.npz"
        meta = _build(d, out, 4)
        return d, out, meta

    def test_cache_valid_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            d, out, meta = self._mk(td)
            self.assertTrue(fc.cache_valid(
                out, session_id="s1",
                fsh=meta["feature_schema_hash"],
                encoder_hash=meta["encoder_hash"],
                source_sha256=meta["source_sha256"]))

    def test_invalidation_on_encoder_hash_change(self):
        """Any encoder/preprocessing change -> new hash -> stale cache is not
        reused."""
        with tempfile.TemporaryDirectory() as td:
            d, out, meta = self._mk(td)
            self.assertFalse(fc.cache_valid(
                out, session_id="s1",
                fsh=meta["feature_schema_hash"],
                encoder_hash="different_encoder",
                source_sha256=meta["source_sha256"]))

    def test_invalidation_on_schema_hash_change(self):
        with tempfile.TemporaryDirectory() as td:
            d, out, meta = self._mk(td)
            self.assertFalse(fc.cache_valid(
                out, session_id="s1", fsh="new_schema",
                encoder_hash=meta["encoder_hash"],
                source_sha256=meta["source_sha256"]))

    def test_invalidation_on_source_change(self):
        with tempfile.TemporaryDirectory() as td:
            d, out, meta = self._mk(td)
            self.assertFalse(fc.cache_valid(
                out, session_id="s1", fsh=meta["feature_schema_hash"],
                encoder_hash=meta["encoder_hash"],
                source_sha256="tampered"))

    def test_schema_hash_tracks_encoder_and_picker(self):
        h_full = fc.feature_schema_hash(fc.EMB_DIM, "ballpicker")
        h_noenc = fc.feature_schema_hash(None, "ballpicker")
        h_stateless = fc.feature_schema_hash(fc.EMB_DIM, "stateless")
        self.assertNotEqual(h_full, h_noenc)
        self.assertNotEqual(h_full, h_stateless)
        self.assertEqual(h_full, fc.feature_schema_hash(fc.EMB_DIM, "ballpicker"))


class TestBotIsolation(unittest.TestCase):
    def test_bot_round_cache_separate_path(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "bot_round_x"
            human = fc.cache_out_path(d, "s1", "HUMAN", Path(td) / "out")
            bot = fc.cache_out_path(d, "bot_round_x", "bot_observation",
                                    Path(td) / "out")
            self.assertIn("human", human.parts)
            self.assertIn("bot", bot.parts)
            self.assertNotEqual(human, bot)
            # default placement: distinct filename next to the source
            hd = fc.cache_out_path(d, "s1", "HUMAN")
            bd = fc.cache_out_path(d, "bot_round_x", "bot_observation")
            self.assertEqual(hd.name, "feature_cache.npz")
            self.assertIn("bot_observation", bd.name)
            self.assertNotEqual(hd, bd)


class TestManifestSelection(unittest.TestCase):
    def test_train_val_only_no_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            m = {"split": {"train_sessions": ["s1"],
                           "val_sessions": ["s2"],
                           "holdout_sessions": ["s3"]},
                 "sessions": [{"id": "s1", "dir": "/a"},
                              {"id": "s2", "dir": "/b"},
                              {"id": "s3", "dir": "/c"}]}
            p = Path(td) / "train_manifest_x.json"
            p.write_text(json.dumps(m))
            got = fc._sessions_from_manifest(p)
            self.assertEqual([s["id"] for s in got], ["s1", "s2"])


class TestDeltaLags(unittest.TestCase):
    def test_parse_delta_lags(self):
        self.assertEqual(fc.parse_delta_lags("1,2,4,8"), (1, 2, 4, 8))
        self.assertEqual(fc.parse_delta_lags("4,1,4"), (1, 4))
        self.assertEqual(fc.parse_delta_lags(""), ())
        self.assertEqual(fc.parse_delta_lags(None), ())
        self.assertEqual(fc.parse_delta_lags("none"), ())
        self.assertEqual(fc.parse_delta_lags("off"), ())
        self.assertEqual(fc.parse_delta_lags((2, 1)), (1, 2))
        self.assertEqual(fc.parse_delta_lags("0,-3,1"), (1,))

    def test_delta_block_math(self):
        feat = np.arange(5 * 3, dtype=np.float32).reshape(5, 3)
        t = np.arange(5, dtype=np.float64) * 0.08
        d1 = fc._delta_block(feat, t, 1, 1.0)
        np.testing.assert_allclose(d1[0], 0.0)
        np.testing.assert_allclose(d1[3], feat[3] - feat[2])
        d3 = fc._delta_block(feat, t, 3, 1.0)
        np.testing.assert_allclose(d3[:3], 0.0)
        np.testing.assert_allclose(d3[4], feat[4] - feat[1])

    def test_delta_block_gap_break(self):
        feat = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
        t = np.array([0.0, 0.08, 0.16, 5.0, 5.08, 5.16])
        d1 = fc._delta_block(feat, t, 1, 1.0)
        np.testing.assert_allclose(d1[3], 0.0)        # 5.0-0.16 > 1s gap
        np.testing.assert_allclose(d1[4], feat[4] - feat[3])
        d2 = fc._delta_block(feat, t, 2, 1.0)
        np.testing.assert_allclose(d2[3], 0.0)        # window spans the gap
        np.testing.assert_allclose(d2[4], 0.0)        # t4-t2 spans the gap
        np.testing.assert_allclose(d2[5], feat[5] - feat[3])

    def test_schema_hash_delta_participates(self):
        h_off = fc.feature_schema_hash(fc.EMB_DIM, "ballpicker")
        h_off2 = fc.feature_schema_hash(fc.EMB_DIM, "ballpicker",
                                        delta_lags=())
        h_d = fc.feature_schema_hash(fc.EMB_DIM, "ballpicker",
                                     delta_lags=(1, 2, 4, 8))
        self.assertEqual(h_off, h_off2)      # flag off -> identical schema
        self.assertNotEqual(h_off, h_d)      # delta cache never silently reused
        self.assertNotEqual(h_d, fc.feature_schema_hash(
            fc.EMB_DIM, "ballpicker", delta_lags=(1, 2)))
        self.assertNotEqual(h_d, fc.feature_schema_hash(
            fc.EMB_DIM, "ballpicker", delta_lags=(1, 2, 4, 8),
            delta_max_gap_s=0.5))

    def test_build_writes_delta_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "sd", n=6)
            out = Path(td) / "c.npz"
            meta = _build(d, out, 6, embedder=_FakeEmbedder(),
                          delta_lags=(1, 2))
            self.assertEqual(meta["delta_lags"], [1, 2])
            self.assertEqual(_meta(out)["delta_lags"], [1, 2])
            with np.load(out) as z:
                emb, d1, d2 = z["emb"], z["emb_delta1"], z["emb_delta2"]
                self.assertEqual(d1.shape, emb.shape)
                np.testing.assert_allclose(d1[0], 0.0)
                np.testing.assert_allclose(d1[3], emb[3] - emb[2])
                np.testing.assert_allclose(d2[:2], 0.0)
                np.testing.assert_allclose(d2[4], emb[4] - emb[2])
                self.assertIn("radar_delta1", z.files)
                self.assertIn("radar_delta2", z.files)
                r1 = z["radar_delta1"]
                np.testing.assert_allclose(r1[0], 0.0)
                np.testing.assert_allclose(r1[2],
                                           z["radar_feat"][2]
                                           - z["radar_feat"][1])

    def test_build_delta_gap_break(self):
        rows = [{"t": t, "file": f"frames/{k:06d}.jpg", "keys": []}
                for k, t in enumerate(
                    [0.0, 0.08, 0.16, 0.24, 5.0, 5.08, 5.16, 5.24])]
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "sg", n=8, rows=rows)
            out = Path(td) / "c.npz"
            _build(d, out, 8, embedder=_FakeEmbedder(), delta_lags=(1, 2))
            with np.load(out) as z:
                emb = z["emb"]
                np.testing.assert_allclose(z["emb_delta1"][4], 0.0)
                np.testing.assert_allclose(z["emb_delta2"][4], 0.0)
                np.testing.assert_allclose(z["emb_delta2"][5], 0.0)
                np.testing.assert_allclose(z["emb_delta1"][5],
                                           emb[5] - emb[4])
                np.testing.assert_allclose(z["emb_delta2"][6],
                                           emb[6] - emb[4])

    def test_no_delta_keys_when_off(self):
        """Flag off: npz carries exactly the pre-delta array set (byte-identical
        contract: a static cache stays a static cache)."""
        with tempfile.TemporaryDirectory() as td:
            d = _make_session(Path(td), "so", n=4)
            out = Path(td) / "c.npz"
            meta = _build(d, out, 4, embedder=_FakeEmbedder())
            self.assertNotIn("delta_lags", meta)
            with np.load(out) as z:
                self.assertEqual(sorted(z.files),
                                 ["_meta", "emb", "files", "i", "labels_axes",
                                  "labels_buttons", "radar_feat", "t"])


if __name__ == "__main__":
    unittest.main()
