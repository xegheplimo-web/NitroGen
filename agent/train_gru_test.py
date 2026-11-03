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
                 axes=None, t=None, sid="sess", observed_mask=None,
                 confidence=None, source_id=None, emb_delta=None,
                 radar_delta=None, fsh="fsh_x", enc_hash="enc",
                 source_sha="src") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    meta = {"schema_version": 1, "kind": "feature_cache", "session_id": sid,
            "feature_schema_hash": fsh, "encoder_hash": enc_hash,
            "normalizer_version": "raw_v1", "source_sha256": source_sha,
            "label_source": "HUMAN", "frames": n, "emb_dim": emb_dim,
            "stack": 3}
    if emb_delta or radar_delta:
        meta["delta_lags"] = sorted(
            set(emb_delta or {}) | set(radar_delta or {}))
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
    for k, v in (emb_delta or {}).items():
        arrs[f"emb_delta{k}"] = np.asarray(v, np.float32)
    for k, v in (radar_delta or {}).items():
        arrs[f"radar_delta{k}"] = np.asarray(v, np.float32)
    if observed_mask is not None:
        arrs["observed_mask"] = np.asarray(observed_mask)
    if confidence is not None:
        arrs["confidence"] = np.asarray(confidence, np.float32)
    if source_id is not None:
        arrs["source_id"] = np.asarray(source_id)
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
        # GPT item 8 (padlab consult): cap is 3x total appearances
        rare_flags = np.array([True, False])
        idx = tg.oversampled_indices(2, rare_flags, factor=3.0)
        self.assertEqual(sorted(idx), [0, 0, 0, 1])

    def test_oversample_never_exceeds_3x(self):
        rare_flags = np.array([True, False])
        idx = tg.oversampled_indices(2, rare_flags, factor=99.0)
        self.assertEqual(sorted(idx), [0, 0, 0, 1])
        self.assertEqual(tg.OVERSAMPLE, 3.0)


class TestMaskedLoss(unittest.TestCase):
    def test_mask_all_false_dim_contributes_zero(self):
        import torch
        logits = torch.tensor([[2.0] * 21])
        b = torch.zeros((1, 21))
        pred = torch.zeros((1, 2))
        a = torch.ones((1, 4))
        wb = torch.zeros((1, 21))
        wa = torch.zeros((1, 4))
        loss = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_only_observed_dims_count(self):
        import math
        import torch
        logits = torch.tensor([[0.0] + [5.0] * 20])
        b = torch.zeros((1, 21))
        pred = torch.zeros((1, 2))
        a = torch.zeros((1, 4))
        wb = torch.zeros((1, 21)); wb[0, 0] = 1.0
        wa = torch.zeros((1, 4))
        loss = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        # only dim0 observed: BCE(0->0) = ln2; the 5.0 logits are inert
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)

    def test_stick_masked_smoothl1(self):
        import torch
        logits = torch.zeros((1, 21))
        b = torch.zeros((1, 21))
        pred = torch.tensor([[0.0, 0.0]])
        a = torch.tensor([[1.0, -1.0, 9.0, 9.0]])
        wb = torch.zeros((1, 21))
        wa = torch.zeros((1, 4)); wa[0, 0] = 1.0     # only lx observed
        loss = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        # SmoothL1(0->1) = 0.5 * L_STICK; ly/lt/rt masked out entirely
        self.assertAlmostEqual(loss.item(), 0.5 * tg.L_STICK, places=5)
        wa_all = torch.ones((1, 4))
        loss2 = tg.masked_weighted_loss(logits, pred, b, a, wb, wa_all)
        # lx+ly observed (pred 0 vs +-1): sl1 = 0.5 each over 2 dims;
        # lt/rt are NOT model outputs -> their weight columns are inert
        self.assertAlmostEqual(loss2.item(), 0.5 * tg.L_STICK, places=5)

    def test_confidence_scales_loss(self):
        import math
        import torch
        logits = torch.zeros((2, 21))
        b = torch.ones((2, 21))
        pred = torch.zeros((2, 2))
        a = torch.zeros((2, 4))
        wb = torch.zeros((2, 21))
        wb[0, 0] = 1.0            # row0 conf 1.0, err = ln2
        wb[1, 0] = 0.5            # row1 conf 0.5, err = ln2 (same err)
        wa = torch.zeros((2, 4))
        loss = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        # asymmetric errors: row1 err = softplus(-2)
        logits[1, 0] = 2.0
        e0, e1 = math.log(2), math.log1p(math.exp(-2))
        exp = (1.0 * e0 + 0.5 * e1) / 1.5
        loss2 = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        self.assertAlmostEqual(loss2.item(), exp, places=5)
        unweighted = (e0 + e1) / 2
        self.assertNotAlmostEqual(loss2.item(), unweighted, places=4)

    def test_weighted_normalized_batch_mixed_sources(self):
        import math
        import torch
        # human row (w_src 1.0) + overlay row (w_src 0.8): the denominator
        # must normalize by sum(m*c*w) not by element count.
        logits = torch.zeros((2, 21))
        b = torch.zeros((2, 21))
        pred = torch.zeros((2, 2))
        a = torch.zeros((2, 4))
        wb = torch.zeros((2, 21))
        wb[0, :] = 1.0                                # human row all dims
        wb[1, :] = 0.8                                # overlay row all dims
        logits[0, 0] = 1.0                            # err e0 on dim0
        logits[1, 1] = -2.0                           # err e1 on dim1
        wa = torch.zeros((2, 4))
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        e0 = bce(torch.tensor(1.0), torch.tensor(0.0)).item()
        e1 = bce(torch.tensor(-2.0), torch.tensor(0.0)).item()
        ln2 = math.log(2)
        exp = ((21.0 - 1) * ln2 + e0 + 0.8 * ((21.0 - 1) * ln2 + e1)) \
            / (21.0 + 0.8 * 21.0)
        loss = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        self.assertAlmostEqual(loss.item(), exp, places=5)
        naive = ((21.0 - 2) * ln2 + e0 + e1) / 42.0
        self.assertNotAlmostEqual(loss.item(), naive, places=4)


class TestRowWeights(unittest.TestCase):
    def test_noop_only_when_fully_observed(self):
        b = np.zeros((3, 21), np.float32)
        b[2, 5] = 1.0
        mb = np.ones((3, 21), np.bool_)
        mb[1, 0] = False                     # partially observed -> not noop
        w_row, noop = tg.row_sample_weights(b, mb, np.ones(3), 0.35)
        np.testing.assert_array_equal(noop, [True, False, False])
        np.testing.assert_allclose(w_row, [0.35, 1.0, 1.0])

    def test_element_weights_combine(self):
        sw = tg.dc.load_source_weights()
        sw["buttons"]["SOUTH"] = 2.0
        mb = np.ones((2, 21), np.bool_)
        cb = np.ones((2, 21), np.float32); cb[1] = 0.5
        ma = np.ones((2, 4), np.bool_); ma[0, 2:] = False
        ca = np.ones((2, 4), np.float32)
        w_row = np.array([1.0, 0.8], np.float32)
        eb, ea = tg.element_weights(mb, cb, ma, ca, w_row, sw)
        j = tg.dc.OUTPUT_DIMS.index("SOUTH")
        self.assertAlmostEqual(eb[0, j], 2.0)
        self.assertAlmostEqual(eb[1, j], 2.0 * 0.5 * 0.8)
        self.assertAlmostEqual(eb[0, 0], 1.0)
        self.assertAlmostEqual(ea[0, 0], 1.0)
        self.assertAlmostEqual(ea[0, 2], 0.0)         # lt masked
        self.assertAlmostEqual(ea[1, 0], 0.8)

    def test_rare_set_uses_masked_train_rate(self):
        mb = np.zeros((100, 21), np.bool_)
        mb[:5, 0] = True                         # button observed 5 frames
        b = np.zeros((100, 21), np.float32)
        b[:5, 0] = 1.0                           # ...and pressed on all 5
        # unmasked rate 5/100 = 5% < 10% -> rare; masked rate 5/5 -> not
        self.assertEqual(tg.rare_button_set(b, 0.10), {0})
        self.assertEqual(tg.rare_button_set(b, 0.10, btn_mask=mb), set())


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
            h, _ = m.gru(xn[:, :, :m.static_dim])
            ax_in = torch.cat([h, xn[:, :, m.stick_lo:m.stick_hi]], dim=2)
            b = (m.btn(h), torch.tanh(m.axis(ax_in)))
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
            # wall-clock telemetry is not part of determinism (T-124 test flaked
            # on seconds 0.0 vs 0.1); compare the learning history only.
            def _strip(h):
                return [{k: v for k, v in row.items() if k != "seconds"}
                        for row in h]
            self.assertEqual(_strip(m1["history"]), _strip(m2["history"]))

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

    def _masked_data(self, td: str, n_train=64, n_val=48):
        """Two train sessions -- overlay_observed (partial button mask) and
        an unlicensed source -- plus a plain human val session."""
        tmp = Path(td)
        t_tr = np.arange(n_train) * 0.08
        bt = np.zeros((n_train, 21), np.float32)
        rng = np.random.RandomState(3)
        bt[:, 5] = (rng.rand(n_train) < 0.3)
        om = np.ones((n_train, tg.dc.N_DIMS), np.bool_)
        om[:, tg.dc.OUTPUT_DIMS.index("SOUTH")] = False      # SOUTH unobserved
        om[:, tg.dc.OUTPUT_DIMS.index("lx")] = False         # lx unobserved
        srcs = np.asarray(["overlay_observed"] * n_train)
        bv = np.zeros((n_val, 21), np.float32)
        bv[:, 5] = (np.arange(n_val) % 3 == 0)
        sess_tr = tmp / "sess_train"; sess_tr.mkdir(parents=True)
        sess_bl = tmp / "sess_block"; sess_bl.mkdir(parents=True)
        sess_va = tmp / "sess_val"; sess_va.mkdir(parents=True)
        _write_cache(tmp / "fcache" / "human" / "sess_train.npz", n_train,
                     emb_dim=0, radar_dim=6, buttons=bt, t=t_tr,
                     sid="sess_train", observed_mask=om,
                     confidence=np.ones((n_train, tg.dc.N_DIMS), np.float32),
                     source_id=srcs)
        _write_cache(tmp / "fcache" / "human" / "sess_block.npz", n_train,
                     emb_dim=0, radar_dim=6, buttons=bt, t=t_tr,
                     sid="sess_block",
                     source_id=np.asarray(["youtube_groupB"] * n_train))
        _write_cache(tmp / "fcache" / "human" / "sess_val.npz", n_val,
                     emb_dim=0, radar_dim=6, buttons=bv, sid="sess_val")
        _manifest(tmp / "manifest.json", [
            {"id": "sess_train", "dir": str(sess_tr), "split": "train",
             "label_source": "HUMAN"},
            {"id": "sess_block", "dir": str(sess_bl), "split": "train",
             "label_source": "HUMAN"},
            {"id": "sess_val", "dir": str(sess_va), "split": "val",
             "label_source": "HUMAN"}])
        return tmp

    def test_masked_cache_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = self._masked_data(td)
            meta = tg.train(_cfg(tmp), _ensure_caches=_fake_ensure)
            self.assertEqual(meta["status"], "done")
            contract = meta["contract"]
            self.assertEqual(contract["version"], tg.dc.CONTRACT_VERSION)
            st = contract["sessions"]["sess_train"]
            self.assertEqual(st["by_source"].get("overlay_observed"), 64)
            self.assertLess(st["observed_button_frac"], 1.0)
            sb = contract["sessions"]["sess_block"]
            self.assertEqual(sb["excluded"], 64)
            # unlicensed rows produced no windows: only sess_train's 61
            self.assertEqual(meta["data"]["excluded_rows"], 64)
            self.assertEqual(meta["data"]["train_windows"], 61)
            self.assertIn("weights_sha256", contract)

    def test_deterministic_masked_same_seed(self):
        with tempfile.TemporaryDirectory() as td:
            self._masked_data(td)
            m1 = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            m2 = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            self.assertEqual(m1["best_val_loss"], m2["best_val_loss"])
            self.assertEqual(m1["history"], m2["history"])


class TestDeltaLayouts(unittest.TestCase):
    def test_feature_matrix_delta_block_order(self):
        """Layout emb+radar+delta = [emb | radar | per-lag (emb_dk, radar_dk)]
        -- the same block order the kbd delta probe verified."""
        with tempfile.TemporaryDirectory() as td:
            p = _write_cache(
                Path(td) / "c.npz", 6, emb_dim=8, radar_dim=4,
                emb_delta={1: np.full((6, 8), 1.0), 2: np.full((6, 8), 2.0)},
                radar_delta={1: np.full((6, 4), 3.0), 2: np.full((6, 4), 4.0)})
            c = tg.load_cache(p)
            self.assertEqual(c["delta_lags"], (1, 2))
            F = tg.feature_matrix(c, "emb+radar+delta")
            self.assertEqual(F.shape, (6, 8 + 4 + 8 + 4 + 8 + 4))
            np.testing.assert_allclose(F[:, 0:8], c["emb"])
            np.testing.assert_allclose(F[:, 8:12], c["radar_feat"])
            np.testing.assert_allclose(F[:, 12:20], 1.0)   # emb_delta1
            np.testing.assert_allclose(F[:, 20:24], 3.0)   # radar_delta1
            np.testing.assert_allclose(F[:, 24:32], 2.0)   # emb_delta2
            np.testing.assert_allclose(F[:, 32:36], 4.0)   # radar_delta2

    def test_resolve_layout_strips_delta_when_absent(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_cache(Path(td) / "c.npz", 6, emb_dim=8, radar_dim=4)
            c = tg.load_cache(p)
            self.assertEqual(tg.resolve_layout(c, "emb+radar+delta"),
                             "emb+radar")
            self.assertEqual(tg.resolve_layout(c, "emb+delta"), "emb")
            self.assertEqual(tg.resolve_layout(c, "radar+delta"), "radar")

    def test_resolve_layout_delta_without_emb(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_cache(Path(td) / "d.npz", 6, emb_dim=0, radar_dim=4,
                             radar_delta={1: np.zeros((6, 4))})
            c = tg.load_cache(p)
            self.assertEqual(tg.resolve_layout(c, "emb+radar+delta"),
                             "radar+delta")
            self.assertEqual(tg.feature_matrix(c, "radar+delta").shape,
                             (6, 8))
            self.assertEqual(tg.resolve_layout(c, "emb+delta"),
                             "radar+delta")

    def test_stick_feature_mode_resolution(self):
        self.assertEqual(tg.stick_feature_mode("auto", True), "both")
        self.assertEqual(tg.stick_feature_mode("auto", False), "static")
        self.assertEqual(tg.stick_feature_mode("delta", False), "static")
        self.assertEqual(tg.stick_feature_mode("both", True), "both")
        self.assertEqual(tg.stick_feature_mode("static", True), "static")


class TestControlledStickLoss(unittest.TestCase):
    def test_controlled_rows_only_in_denominator(self):
        import torch
        logits = torch.zeros((2, 21))
        b = torch.zeros((2, 21))
        wb = torch.zeros((2, 21))
        # row0 controlled (true lx=1): pred 0 -> SL1 0.5; ly err 0.
        # row1 idle (true 0,0): pred 0.9/0.9 -> err but NOT controlled.
        pred = torch.tensor([[0.0, 0.0], [0.9, 0.9]])
        a = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        wa = torch.ones((2, 4))
        ctl = tg.masked_weighted_loss(logits, pred, b, a, wb, wa,
                                      stick_mode="controlled")
        # stick term = 0.5 / 2 observed ctrl dims * c_s
        self.assertAlmostEqual(ctl.item(), 0.25 * tg.L_STICK, places=5)
        allm = tg.masked_weighted_loss(logits, pred, b, a, wb, wa)
        # all-mode: (0.5 + 0 + 2*0.405) / 4 dims * c_s
        self.assertAlmostEqual(allm.item(),
                               (0.5 + 0.405 * 2) / 4 * tg.L_STICK, places=5)
        self.assertLess(ctl.item(), allm.item())

    def test_controlled_respects_observed_mask(self):
        import torch
        logits = torch.zeros((2, 21))
        b = torch.zeros((2, 21))
        wb = torch.zeros((2, 21))
        pred = torch.zeros((2, 2))
        a = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        wa = torch.ones((2, 4))
        wa[0, 0] = 0.0                       # lx unobserved on ctrl row
        ctl = tg.masked_weighted_loss(logits, pred, b, a, wb, wa,
                                      stick_mode="controlled")
        # only ly observed on the ctrl row: SL1(0->1)=0.5 / 1 dim * c_s
        self.assertAlmostEqual(ctl.item(), 0.5 * tg.L_STICK, places=5)

    def test_all_mode_is_default(self):
        import torch
        logits = torch.zeros((1, 21))
        b = torch.zeros((1, 21))
        pred = torch.zeros((1, 2))
        a = torch.zeros((1, 4))
        wb = torch.zeros((1, 21))
        wa = torch.ones((1, 4))
        self.assertAlmostEqual(
            tg.masked_weighted_loss(logits, pred, b, a, wb, wa).item(),
            tg.masked_weighted_loss(logits, pred, b, a, wb, wa,
                                    stick_mode="all").item())


class TestStickRouting(unittest.TestCase):
    def test_button_path_is_static_only(self):
        """Spec: the button head always uses static features -- perturbing
        delta columns must not change button logits, only the stick head."""
        import torch
        m = tg.build_model(input_dim=8, static_dim=4, stick_sel=(4, 8),
                           hidden=6, layers=1)
        m.eval()
        x = torch.randn(2, 5, 8)
        x2 = x.clone()
        x2[:, :, 4:] = torch.randn(2, 5, 4)
        with torch.no_grad():
            bl1, ax1 = m(x)
            bl2, ax2 = m(x2)
        self.assertTrue(torch.equal(bl1, bl2))
        self.assertFalse(torch.equal(ax1, ax2))
        self.assertEqual(m.gru.input_size, 4)
        self.assertEqual(m.axis.in_features, 6 + 4)

    def test_static_sel_ignores_delta_cols(self):
        import torch
        m = tg.build_model(input_dim=8, static_dim=4, stick_sel=(0, 4),
                           hidden=6, layers=1)
        m.eval()
        x = torch.randn(1, 3, 8)
        x2 = x.clone()
        x2[:, :, 4:] += 10.0
        with torch.no_grad():
            _, ax1 = m(x)
            _, ax2 = m(x2)
        self.assertTrue(torch.equal(ax1, ax2))

    def test_scriptable_delta_model(self):
        import torch
        m = tg.build_model(input_dim=10, static_dim=6, stick_sel=(6, 10),
                           hidden=8, layers=2, n_buttons=21)
        m.eval()
        s = torch.jit.script(m)
        bl, ax = s(torch.zeros(1, 7, 10))
        self.assertEqual(tuple(bl.shape), (1, 7, 21))
        self.assertEqual(tuple(ax.shape), (1, 7, 2))

    def test_stick_sel_of(self):
        # sel math shared by train + tests: static covers [0, F_s)
        self.assertEqual(tg.stick_sel("static", 12, 30), (0, 12))
        self.assertEqual(tg.stick_sel("delta", 12, 30), (12, 30))
        self.assertEqual(tg.stick_sel("both", 12, 30), (0, 30))


class TestEnsureCachesDelta(unittest.TestCase):
    def _sess(self, tmp: Path) -> Path:
        sess = tmp / "s1"
        (sess / "frames").mkdir(parents=True, exist_ok=True)
        (sess / "dataset.jsonl").write_text(
            '{"t":0,"file":"frames/0.jpg","keys":[]}\n')
        return sess

    def test_auto_accept_reuses_static_or_delta(self):
        """--stick-features auto: a valid cache is reused under EITHER the
        build schema (delta lags) or the plain static schema -- best
        available wins without a rebuild."""
        from agent import feature_cache as fc
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sess = self._sess(tmp)
            src_sha = fc.sha256_file(sess / "dataset.jsonl")
            # a static-schema cache already sitting in the cache dir
            _write_cache(
                tmp / "fcache" / "human" / "s1.npz", 6, sid="s1",
                fsh=fc.feature_schema_hash(None, "ballpicker"),
                enc_hash=None, source_sha=src_sha)
            calls = []

            def builder(**kw):
                calls.append(kw)
                return {"status": "built"}

            out = tg.ensure_caches(
                [{"id": "s1", "dir": str(sess), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=True, encoder_arg="none",
                delta_lags=(1, 2, 4, 8), accept_delta_lags=((),),
                builder=builder)
            self.assertEqual(out[0]["status"], "reused")
            self.assertEqual(calls, [])

            # strict delta request (no accept variants) -> rebuild
            out = tg.ensure_caches(
                [{"id": "s1", "dir": str(sess), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=True, encoder_arg="none",
                delta_lags=(1, 2, 4, 8),
                builder=builder)
            self.assertEqual(out[0]["status"], "built")
            self.assertEqual(calls[0]["delta_lags"], (1, 2, 4, 8))

    def test_builder_receives_delta_lags(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sess = self._sess(tmp)
            calls = []

            def builder(**kw):
                calls.append(kw)
                return {"status": "built"}

            tg.ensure_caches(
                [{"id": "s1", "dir": str(sess), "label_source": "HUMAN"}],
                tmp / "fcache", reuse=False, encoder_arg="none",
                delta_lags=(1, 4), builder=builder)
            self.assertEqual(calls[0]["delta_lags"], (1, 4))


class TestDeltaEndToEnd(unittest.TestCase):
    def _delta_data(self, td: str, n_train=64, n_val=48):
        tmp = Path(td)
        t_tr = np.arange(n_train) * 0.08
        t_va = np.arange(n_val) * 0.08
        rng = np.random.RandomState(3)
        bt = np.zeros((n_train, 21), np.float32)
        bt[:, 5] = (rng.rand(n_train) < 0.3)
        bv = np.zeros((n_val, 21), np.float32)
        bv[:, 5] = (np.arange(n_val) % 3 == 0)
        ax = np.zeros((n_train, 4), np.float32)
        ax[:, 0] = (np.arange(n_train) % 5 == 0)     # lx pulse
        axv = np.zeros((n_val, 4), np.float32)
        axv[:, 1] = (np.arange(n_val) % 4 == 0)      # ly pulse
        rd1_tr = np.full((n_train, 6), 0.5, np.float32)
        rd2_tr = np.full((n_train, 6), 0.25, np.float32)
        rd1_va = np.full((n_val, 6), 0.5, np.float32)
        rd2_va = np.full((n_val, 6), 0.25, np.float32)
        sess_tr = tmp / "sess_train"; sess_tr.mkdir(parents=True)
        sess_va = tmp / "sess_val"; sess_va.mkdir(parents=True)
        (sess_tr / "dataset.jsonl").write_text("{}\n")
        (sess_va / "dataset.jsonl").write_text("{}\n")
        _write_cache(tmp / "fcache" / "human" / "sess_train.npz", n_train,
                     emb_dim=0, radar_dim=6, buttons=bt, axes=ax, t=t_tr,
                     sid="sess_train",
                     radar_delta={1: rd1_tr, 2: rd2_tr})
        _write_cache(tmp / "fcache" / "human" / "sess_val.npz", n_val,
                     emb_dim=0, radar_dim=6, buttons=bv, axes=axv, t=t_va,
                     sid="sess_val",
                     radar_delta={1: rd1_va, 2: rd2_va})
        _manifest(tmp / "manifest.json", [
            {"id": "sess_train", "dir": str(sess_tr), "split": "train",
             "label_source": "HUMAN"},
            {"id": "sess_val", "dir": str(sess_va), "split": "val",
             "label_source": "HUMAN"}])
        return tmp

    def test_delta_stick_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            self._delta_data(td)
            meta = tg.train(
                _cfg(Path(td),
                     argv=[["--stick-features", "delta"],
                           ["--delta-lags", "1,2"]]),
                _ensure_caches=_fake_ensure)
            self.assertEqual(meta["status"], "done")
            self.assertEqual(meta["feature_layout"], "radar+delta")
            self.assertEqual(meta["input_dim"], 6 + 12)
            self.assertEqual(meta["stick"]["mode"], "delta")
            self.assertEqual(meta["stick"]["sel"], [6, 18])
            self.assertEqual(meta["stick"]["static_dim"], 6)
            self.assertEqual(meta["stick"]["loss"], "controlled")
            for k in ("stick_corr_lx", "stick_corr_ly", "stick_sign_lx",
                      "stick_mae_ctl", "stick_mpred_ctl_lx"):
                self.assertIn(k, meta["history"][-1], k)
            import torch
            m = torch.jit.load(str(Path(td) / "g.pt"), map_location="cpu")
            bl, ax = m(torch.zeros(1, 5, meta["input_dim"]))
            self.assertEqual(tuple(bl.shape), (1, 5, 21))
            self.assertEqual(tuple(ax.shape), (1, 5, 2))

    def test_auto_picks_static_without_delta_cache(self):
        with tempfile.TemporaryDirectory() as td:
            self._delta_data(td)
            # rebuild caches WITHOUT delta arrays -> auto degrades to static
            for sid, n in (("sess_train", 64), ("sess_val", 48)):
                _write_cache(Path(td) / "fcache" / "human" / f"{sid}.npz",
                             n, emb_dim=0, radar_dim=6, sid=sid)
            meta = tg.train(_cfg(Path(td)), _ensure_caches=_fake_ensure)
            self.assertEqual(meta["stick"]["mode"], "static")
            self.assertEqual(meta["feature_layout"], "radar")
            self.assertEqual(meta["input_dim"], 6)


if __name__ == "__main__":
    unittest.main()
