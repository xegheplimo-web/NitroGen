"""Unit tests for agent/train_gru.py (job T-110). All synthetic: tiny fake
feature caches (npz written directly -- the GRU lane never opens JPEGs), small
tensors, epochs<=2, device forced cpu so the suite stays fast and GPU-free:

    .venv/Scripts/python.exe -m unittest agent.train_gru_test -v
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

from agent import train_gru as tg  # noqa: E402


def _write_cache(path: Path, n: int, *, emb_dim=8, radar_dim=4, buttons=None,
                 axes=None, t=None, sid="sess") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    meta = {"schema_version": 1, "kind": "feature_cache", "session_id": sid,
            "feature_schema_hash": "fsh_x", "encoder_hash": "enc",
            "normalizer_version": "raw_v1", "source_sha256": "src",
            "label_source": "HUMAN", "frames": n, "emb_dim": emb_dim,
            "stack": 3}
    if t is None:
        t = np.arange(n, dtype=np.float64) * 0.08
    if buttons is None:
        buttons = np.zeros((n, 21), np.float32)
        buttons[:, 5] = 1.0                      # EAST every frame
    if axes is None:
        axes = np.zeros((n, 4), np.float32)
    arrs = {"_meta": np.asarray(json.dumps(meta)),
            "radar_feat": rng.rand(n, radar_dim).astype(np.float32),
            "labels_buttons": buttons.astype(np.float32),
            "labels_axes": axes.astype(np.float32),
            "t": t, "i": np.arange(n),
            "files": np.asarray([f"frames/{k:06d}.jpg" for k in range(n)])}
    if emb_dim:
        arrs["emb"] = rng.rand(n, emb_dim).astype(np.float32)
    np.savez_compressed(path, **arrs)
    return path


def _manifest(path: Path, sessions: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "kind": "train_manifest", "split": {
            "train_sessions": [s["id"] for s in sessions if s["split"] == "train"],
            "val_sessions": [s["id"] for s in sessions if s["split"] == "val"],
            "holdout_sessions": [s["id"] for s in sessions if s["split"] == "holdout"]},
        "sessions": sessions}), encoding="utf-8")
    return path


def _cfg(tmp: Path, **over) -> object:
    args = ["--manifest", str(tmp / "manifest.json"),
            "--out", str(tmp / "g.pt"),
            "--cache-dir", str(tmp / "fcache"),
            "--device", "cpu", "--window", "4", "--hidden", "8",
            "--batch", "8", "--epochs", "2", "--lr", "1e-3",
            "--no-amp", "--features", "radar"]
    args += [str(x) for pair in over.pop("argv", []) for x in pair]
    ap = tg.build_parser()
    return ap.parse_args(args)


def _fake_ensure(sessions, cache_dir, **_kw):
    """Pretend the T-109 cache layer already ran: caches are the npz files the
    test wrote under <cache_dir>/human/<sid>.npz."""
    return [{"id": s["id"], "status": "reused",
             "cache": str(Path(cache_dir) / "human" / f"{s['id']}.npz")}
            for s in sessions]


class TestSegments(unittest.TestCase):
    def test_contiguous_single_run(self):
        t = np.arange(50) * 0.08
        segs = tg.contiguous_segments(t, None, max_gap_s=1.0)
        self.assertEqual(segs, [(0, 50)])

    def test_time_gap_splits(self):
        t = np.r_[np.arange(30) * 0.08, 100.0 + np.arange(20) * 0.08]
        segs = tg.contiguous_segments(t, None, max_gap_s=1.0)
        self.assertEqual(segs, [(0, 30), (30, 50)])

    def test_keep_index_gap_splits(self):
        # gap mode: kept rows 0..29 and 40..49 are contiguous in time but not
        # index-contiguous -> must split at the margin boundary.
        t = np.arange(50) * 0.08
        keep = list(range(30)) + list(range(40, 50))
        segs = tg.contiguous_segments(t, keep, max_gap_s=1.0)
        self.assertEqual(segs, [(0, 30), (40, 50)])

    def test_window_ends(self):
        self.assertEqual(tg.window_ends([(0, 10)], 4), list(range(3, 10)))
        self.assertEqual(tg.window_ends([(0, 3)], 4), [])
        self.assertEqual(tg.window_ends([(0, 4)], 4), [3])
        self.assertEqual(tg.window_ends([(2, 8), (10, 15)], 4),
                         [5, 6, 7, 13, 14])


class TestWeighting(unittest.TestCase):
    def test_noop_mask_means_no_button(self):
        b = np.zeros((4, 21), np.float32)
        b[1, 5] = 1.0
        b[2, 0] = 1.0
        b[3, 5] = 1.0
        np.testing.assert_array_equal(tg.noop_mask(b),
                                      [True, False, False, False])

    def test_rare_button_set(self):
        # 100 frames: button0 on 50, button1 on 3, button2 never.
        b = np.zeros((100, 21), np.float32)
        b[:50, 0] = 1.0
        b[50:53, 1] = 1.0
        rare = tg.rare_button_set(b, rare_rate=0.10)
        self.assertEqual(rare, {1})          # 3% < 10%; absent button2 not rare

    def test_rare_requires_positive(self):
        b = np.zeros((10, 21), np.float32)
        self.assertEqual(tg.rare_button_set(b, rare_rate=0.5), set())

    def test_oversample_duplicates_rare_once(self):
        rare_flags = np.array([False, True, False, True, False])
        idx = tg.oversampled_indices(5, rare_flags, factor=2.0)
        self.assertEqual(sorted(idx), [0, 1, 1, 2, 3, 3, 4])
        idx1 = tg.oversampled_indices(5, rare_flags, factor=1.0)
        self.assertEqual(sorted(idx1), [0, 1, 2, 3, 4])

    def test_oversample_cap(self):
        # factor>2 is still capped at one extra copy (spec: "tối đa 2x")
        rare_flags = np.array([True, False])
        idx = tg.oversampled_indices(2, rare_flags, factor=3.0)
        self.assertEqual(sorted(idx), [0, 0, 1])


class TestWeightedLoss(unittest.TestCase):
    def test_weight_shapes_and_value(self):
        import torch
        logits = torch.tensor([[0.0] * 21])
        b = torch.zeros((1, 21))
        pred = torch.zeros((1, 2))
        a = torch.zeros((1, 2))
        w = torch.tensor([0.35])
        bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        sl1 = torch.nn.SmoothL1Loss(reduction="none")
        got = tg.weighted_loss(logits, pred, b, a, w)
        # per-element BCE at logits 0 = ln2; mean over 21 -> ln2 * w
        exp = (bce(logits, b) * w[:, None]).mean() \
            + 0.5 * (sl1(pred, a) * w[:, None]).mean()
        self.assertAlmostEqual(got.item(), exp.item(), places=6)

    def test_zero_weight_rows_dont_move_loss(self):
        import torch
        logits = torch.tensor([[2.0] * 21, [0.0] * 21])
        b = torch.zeros((2, 21))
        pred = torch.zeros((2, 2))
        a = torch.ones((2, 2))
        w = torch.tensor([0.0, 1.0])
        got = tg.weighted_loss(logits, pred, b, a, w)
        # row0 contributes 0 -> total = row1 terms / 2
        self.assertGreater(got.item(), 0.0)


class TestFeatures(unittest.TestCase):
    def test_feature_matrix_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_cache(Path(td) / "c.npz", 6, emb_dim=8, radar_dim=4)
            c = tg.load_cache(p)
            self.assertEqual(tg.feature_matrix(c, "emb+radar").shape, (6, 12))
            self.assertEqual(tg.feature_matrix(c, "emb").shape, (6, 8))
            self.assertEqual(tg.feature_matrix(c, "radar").shape, (6, 4))
            np.testing.assert_allclose(
                tg.feature_matrix(c, "emb+radar")[:, :8], c["emb"])

    def test_missing_emb_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_cache(Path(td) / "c.npz", 6, emb_dim=0, radar_dim=4)
            c = tg.load_cache(p)
            self.assertEqual(tg.resolve_layout(c, "emb+radar"), "radar")
            self.assertEqual(tg.feature_matrix(c, "radar").shape, (6, 4))
            with self.assertRaises(KeyError):
                tg.feature_matrix(c, "emb")

    def test_fit_normalizer_train_only(self):
        rng = np.random.RandomState(1)
        tr = rng.rand(50, 4).astype(np.float32) * 10.0
        tr[:, 3] = 7.0                        # constant dim -> std clamped to 1
        mean, std = tg.fit_normalizer([tr])
        np.testing.assert_allclose(mean, tr.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(std[:3], tr.std(axis=0)[:3], atol=1e-5)
        self.assertEqual(std[3], 1.0)


class TestManifestSplit(unittest.TestCase):
    def _m(self, td: str):
        tmp = Path(td)
        _manifest(tmp / "manifest.json", [
            {"id": "s1", "dir": str(tmp / "s1"), "split": "train",
             "label_source": "HUMAN"},
            {"id": "kb", "dir": str(tmp / "kb"), "split": "val",
             "label_source": "HUMAN"},
            {"id": "h", "dir": str(tmp / "h"), "split": "holdout",
             "label_source": "HUMAN"}])
        return tmp

    def test_resolve_sessions_never_picks_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = self._m(td)
            m = tg.load_manifest(tmp / "manifest.json")
            res = tg.resolve_manifest_sessions(m)
            self.assertEqual([s["id"] for s in res["train"]], ["s1"])
            self.assertEqual([s["id"] for s in res["val"]], ["kb"])
            self.assertEqual(res["holdout"], ["h"])

    def test_holdout_id_rejected_as_input(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = self._m(td)
            m = tg.load_manifest(tmp / "manifest.json")
            res = tg.resolve_manifest_sessions(m)
            with self.assertRaises(ValueError):
                tg.guard_holdout(res["holdout"], ["h", "s1"])
            tg.guard_holdout(res["holdout"], ["s1", "kb"])   # no raise


class TestCacheEnsure(unittest.TestCase):
    def test_reuse_when_valid(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sess_dir = tmp / "s1"
            cache = _write_cache(tmp / "fcache" / "human" / "s1.npz", 6, sid="s1")
            calls = []

            def builder(**kw):
                calls.append(kw)
                return {"status": "built"}

            out = tg.ensure_caches(
                [{"id": "s1", "dir": str(sess_dir), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=True,
                valid_fn=lambda p, **kw: True, builder=builder)
            self.assertEqual(out[0]["cache"], str(cache))
            self.assertEqual(out[0]["status"], "reused")
            self.assertEqual(calls, [])

    def test_rebuild_when_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sess_dir = tmp / "s1"
            (sess_dir / "frames").mkdir(parents=True)
            (sess_dir / "dataset.jsonl").write_text(
                '{"t":0,"file":"frames/0.jpg","keys":[]}\n')
            cache = _write_cache(tmp / "fcache" / "human" / "s1.npz", 6, sid="s1")
            calls = []

            def builder(**kw):
                calls.append(kw)
                _write_cache(Path(kw["out_path"]), 6, sid="s1")
                return {"status": "built", "out": str(kw["out_path"])}

            out = tg.ensure_caches(
                [{"id": "s1", "dir": str(sess_dir), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=True,
                valid_fn=lambda p, **kw: False, builder=builder)
            self.assertEqual(len(calls), 1)
            self.assertEqual(out[0]["status"], "built")

    def test_no_reuse_forces_build(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sess_dir = tmp / "s1"
            _write_cache(tmp / "fcache" / "human" / "s1.npz", 6, sid="s1")
            calls = []

            def builder(**kw):
                calls.append(kw)
                _write_cache(Path(kw["out_path"]), 6, sid="s1")
                return {"status": "built"}

            out = tg.ensure_caches(
                [{"id": "s1", "dir": str(sess_dir), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=False,
                valid_fn=lambda p, **kw: True, builder=builder)
            self.assertEqual(len(calls), 1)
            self.assertEqual(out[0]["status"], "built")


class TestModel(unittest.TestCase):
    def test_forward_per_step_shapes(self):
        import torch
        m = tg.build_model(input_dim=12, hidden=8, layers=2, n_buttons=21)
        bl, ax = m(torch.zeros(3, 7, 12))
        self.assertEqual(tuple(bl.shape), (3, 7, 21))
        self.assertEqual(tuple(ax.shape), (3, 7, 2))
        self.assertTrue(bool((ax.abs() <= 1.0).all()))      # tanh bounds

    def test_normalization_applied_inside(self):
        import torch
        m = tg.build_model(input_dim=4, hidden=8, layers=2, n_buttons=21)
        m.feat_mean.data = torch.tensor([1.0, 2.0, 3.0, 4.0])
        m.feat_std.data = torch.tensor([1.0, 2.0, 1.0, 2.0])
        m.eval()
        x = torch.randn(2, 5, 4)
        with torch.no_grad():
            a = m(x)
            xn = (x - m.feat_mean) / m.feat_std
            h, _ = m.gru(xn)
            b = (m.btn(h), torch.tanh(m.axis(h)))
        self.assertTrue(torch.allclose(a[0], b[0]))
        self.assertTrue(torch.allclose(a[1], b[1]))

    def test_deterministic_init(self):
        import torch
        torch.manual_seed(7)
        m1 = tg.build_model(input_dim=4, hidden=8, layers=2, n_buttons=21)
        torch.manual_seed(7)
        m2 = tg.build_model(input_dim=4, hidden=8, layers=2, n_buttons=21)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p1, p2))


class TestEarlyStop(unittest.TestCase):
    def test_patience_counting(self):
        es = tg.EarlyStop(patience=2)
        self.assertFalse(es.step(1.0))
        self.assertFalse(es.step(0.9))
        self.assertFalse(es.step(1.1))
        self.assertTrue(es.step(1.2))        # 2 bad epochs -> stop
        self.assertAlmostEqual(es.best, 0.9)


class TestTrainEndToEnd(unittest.TestCase):
    def _data(self, td: str, n_train=64, n_val=48, gap_t=False):
        tmp = Path(td)
        t_tr = np.arange(n_train) * 0.08
        t_va = (np.arange(n_val) * 0.08) if not gap_t else \
            np.r_[np.arange(n_val // 2) * 0.08,
                  500.0 + np.arange(n_val - n_val // 2) * 0.08]
        rng = np.random.RandomState(3)
        bt = np.zeros((n_train, 21), np.float32)
        bt[:, 5] = (rng.rand(n_train) < 0.3)    # EAST ~30%
        bt[:, 18] = (rng.rand(n_train) < 0.02)  # SOUTH rare ~2%
        bv = np.zeros((n_val, 21), np.float32)
        bv[:, 5] = (np.arange(n_val) % 3 == 0)
        sess_tr = tmp / "sess_train"; sess_tr.mkdir(parents=True)
        sess_va = tmp / "sess_val"; sess_va.mkdir(parents=True)
        (sess_tr / "dataset.jsonl").write_text("{}\n")
        (sess_va / "dataset.jsonl").write_text("{}\n")
        _write_cache(tmp / "fcache" / "human" / "sess_train.npz", n_train,
                     emb_dim=0, radar_dim=6, buttons=bt, t=t_tr, sid="sess_train")
        _write_cache(tmp / "fcache" / "human" / "sess_val.npz", n_val,
                     emb_dim=0, radar_dim=6, buttons=bv, t=t_va, sid="sess_val")
        _manifest(tmp / "manifest.json", [
            {"id": "sess_train", "dir": str(sess_tr), "split": "train",
             "label_source": "HUMAN"},
            {"id": "sess_val", "dir": str(sess_va), "split": "val",
             "label_source": "HUMAN"},
            {"id": "sess_hold", "dir": str(tmp / "sess_hold"), "split": "holdout",
             "label_source": "HUMAN"}])
        return tmp

    def test_train_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            self._data(td)
            meta = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            self.assertEqual(meta["status"], "done")
            for suffix in (".pt", ".json", ".state.pt"):
                self.assertTrue((Path(td) / f"g{suffix}").exists(), suffix)
            self.assertEqual(len(meta["history"]), 2)
            self.assertEqual(meta["args"]["window"], 4)
            self.assertEqual(meta["split"]["method"], "manifest")
            self.assertEqual(meta["split"]["val"][0]["session_id"], "sess_val")
            import torch
            m = torch.jit.load(str(Path(td) / "g.pt"), map_location="cpu")
            bl, ax = m(torch.zeros(1, 5, meta["input_dim"]))
            self.assertEqual(tuple(bl.shape), (1, 5, 21))

    def test_deterministic_same_seed(self):
        with tempfile.TemporaryDirectory() as td:
            self._data(td)
            m1 = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            m2 = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            self.assertEqual(m1["best_val_loss"], m2["best_val_loss"])
            self.assertEqual(m1["history"], m2["history"])

    def test_resume_continues_epochs(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._data(td)
            cfg1 = _cfg(tmp, argv=[["--epochs", "1"]])
            tg.train(cfg1, _ensure_caches=_fake_ensure)
            cfg2 = _cfg(tmp, argv=[["--epochs", "3"],
                                   ["--resume", str(tmp / "g.state.pt")]])
            meta = tg.train(cfg2, _ensure_caches=_fake_ensure)
            self.assertEqual(meta["epochs_completed"], 3)
            self.assertEqual(len(meta["history"]), 3)

    def test_train_windows_and_oversample_reported(self):
        with tempfile.TemporaryDirectory() as td:
            self._data(td)
            meta = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            self.assertIn("train_windows", meta["data"])
            self.assertIn("oversampled", meta["data"])
            self.assertGreaterEqual(meta["data"]["oversampled"],
                                    meta["data"]["train_windows"])

    def test_gap_split_mode(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = self._data(td, n_train=64, n_val=48)
            cfg = _cfg(tmp, argv=[["--split", "gap"],
                                  ["--gap-s", "0.4"], ["--gap-frac", "0.25"],
                                  ["--gap-val-session", "sess_train"]])
            meta = tg.train(cfg, _ensure_caches=_fake_ensure)
            self.assertEqual(meta["split"]["method"], "gap")
            er = meta["split"]["eval_rows"]
            self.assertEqual(len(er), 1)
            self.assertEqual(er[0]["session_id"], "sess_train")
            self.assertTrue(meta["split"]["gap"]["proof"]["min_gap_s"] >= 0.4)

    def test_val_never_touches_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = self._data(td)
            meta = tg.train(_cfg(tmp), _ensure_caches=_fake_ensure)
            used = {r["session_id"] for r in meta["split"]["eval_rows"]}
            used |= {r["session_id"] for r in meta["split"]["train_rows"]}
            self.assertNotIn("sess_hold", used)


if __name__ == "__main__":
    unittest.main()
