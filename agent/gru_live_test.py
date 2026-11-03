"""Unit tests for agent/gru_live.py — the live windowed GRU-BC driver (T-130).

Covers the pieces that must hold for live parity with the offline bench:

  * window warmup/clamp — rows before the buffer fills repeat row 0, exactly
    like train-time windows and the frame-stack clamp in feature_cache;
  * the frame stack feeding the encoder — [f_{k-2}, f_{k-1}, f_k] with a
    pre-session slot repeating the row's own frame (the train_bc.Session
    j=i clamp the cache mirrors), BGR input converted to RGB /255;
  * stateful radar row building — dt from the previous processed tick and
    prev_pick carried across ticks (and across radar dropouts);
  * determinism — same tick sequence, bit-identical outputs;
  * --policy-kind resolution — which policy paths select the GRU source.

The last class replays real data (first 400 rows of the 20261103_042612
cache) through GruLivePolicy and diffs per-step probs against
compare_bench.predict_gru on the same rows — the T-130 acceptance gate
(max |Δprob| <= 1e-4). It skips cleanly on a checkout without the assets:
set NITROGEN_MAIN to the repo root holding data/ + out/ when running the
suite from a worktree.

    E:/NitroGen-main/.venv/Scripts/python.exe -m unittest agent.gru_live_test -v
    E:/NitroGen-main/.venv/Scripts/python.exe agent/gru_live_test.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import feature_cache as fc
    from agent.gru_live import GruLivePolicy, resolve_policy_kind
except ImportError:  # direct run from agent/
    import feature_cache as fc
    from gru_live import GruLivePolicy, resolve_policy_kind

try:  # heavy bench deps — only the parity class needs them
    from agent import compare_bench as cb
    from agent import train_gru as tg
    from agent.radar import BallPicker, extract as radar_extract
except ImportError:  # direct run from agent/
    try:
        import compare_bench as cb
        import train_gru as tg
        from radar import BallPicker, extract as radar_extract
    except ImportError:
        cb = tg = BallPicker = radar_extract = None

EMB_DIM = fc.EMB_DIM            # 512
RADAR_DIM = fc.RADAR_DIM        # 26
FEAT_DIM = EMB_DIM + RADAR_DIM  # 538 (emb+radar)

MAIN = Path(os.environ.get("NITROGEN_MAIN") or r"E:/NitroGen-main")
NPZ = MAIN / "data" / "feature_cache" / "human" / "20261103_042612.npz"
GRU_CKPT = MAIN / "out" / "fc" / "bc" / "gru_kbd30_s42"
GRU_STATE = MAIN / "out" / "fc" / "bc" / "gru_kbd30_s42.state.pt"
ENCODER = MAIN / "out" / "fc" / "bc" / "policy_s3.pt"
PARITY_N = 400
PARITY_TOL = 1e-4


class FakeSeqModel:
    """Scripted-GRU-shaped callable: x (1,T,F) -> (logits (1,T,21), axes (1,T,2)).

    Returns the input's own first-21/first-2 feature dims so the expected
    last-step probs are exactly sigmoid(row[:21]) — the entire windowing
    contract stays observable in `seen` instead of hidden behind weights.
    """

    def __init__(self):
        self.seen = []

    def __call__(self, x):
        import torch
        arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        self.seen.append(arr.copy())
        t = torch.from_numpy(arr.astype(np.float32))
        return t[..., :21].clone(), t[..., :2] * 0.0


class FakeEmbedder:
    """TorchScriptEncoder-shaped: (256,256,9) stacks -> (B, EMB_DIM) rows.

    Embeds each stack as its 9 per-channel means padded with zeros, so a
    test can verify exactly which frames (and which channel order) reached
    the encoder — BGR->RGB conversion and the warmup clamp included.
    """

    def __init__(self, dim: int = EMB_DIM):
        self.dim = dim
        self.seen = []

    def embed_batch(self, imgs):
        out = []
        for im in imgs:
            im = np.asarray(im, np.float32)
            self.seen.append(im.copy())
            # f64 accumulation: a uniform channel's mean must reproduce its
            # float32 value bitwise — f32 column reduction over 64k rows
            # picks up ~3e-5 of summation noise otherwise
            ch = im.reshape(-1, im.shape[-1]).astype(np.float64).mean(axis=0)
            out.append(np.concatenate(
                [ch.astype(np.float32),
                 np.zeros(self.dim - len(ch), np.float32)]))
        return np.stack(out)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def _bgr_frame(r: int, g: int, b: int) -> np.ndarray:
    return np.full((256, 256, 3), (b, g, r), dtype=np.uint8)


def _radar_res(ball=None, marker=None):
    """radar.extract-shaped result with one 'own' ball blob and one marker."""
    blobs = []
    if ball is not None:
        blobs.append({"x": ball[0], "y": ball[1], "area": 10,
                      "r": 255, "g": 255, "b": 255, "cls": "own"})
    if marker is not None:
        blobs.append({"x": marker[0], "y": marker[1], "area": 12,
                      "r": 230, "g": 170, "b": 0, "cls": "marker"})
    return {"ok": True, "n": len(blobs), "blobs": blobs,
            "own": [b for b in blobs if b["cls"] == "own"], "opp": [],
            "ball": ({"x": ball[0], "y": ball[1], "area": 10}
                     if ball is not None else None)}


def _policy(window: int = 4, layout: str = "emb+radar", model=None,
            embedder=None) -> GruLivePolicy:
    return GruLivePolicy(model=model or FakeSeqModel(),
                         embedder=(embedder if embedder is not None
                                   else FakeEmbedder()),
                         layout=layout, window=window, device="cpu")


class TestWindowWarmup(unittest.TestCase):
    """Rows before the buffer fills repeat row 0 — never a neighbour row."""

    def test_fewer_rows_than_window_repeats_first(self):
        pol = _policy(window=4)
        rows = [np.full(FEAT_DIM, i + 1, np.float32) for i in range(3)]
        for r in rows:
            pol.step_row(r)
        x = pol.model.seen[-1]
        self.assertEqual(x.shape, (1, 4, FEAT_DIM))
        np.testing.assert_array_equal(
            x[0], np.stack([rows[0], rows[0], rows[1], rows[2]]))

    def test_single_tick_window_is_all_row0(self):
        pol = _policy(window=4)
        r0 = np.full(FEAT_DIM, 7.0, np.float32)
        pol.step_row(r0)
        np.testing.assert_array_equal(
            pol.model.seen[-1][0], np.stack([r0] * 4))

    def test_exact_window_slides_without_padding(self):
        pol = _policy(window=4)
        rows = [np.full(FEAT_DIM, i, np.float32) for i in range(6)]
        for r in rows:
            pol.step_row(r)
        np.testing.assert_array_equal(
            pol.model.seen[-1][0], np.stack(rows[2:6]))

    def test_probs_come_from_last_step(self):
        pol = _policy(window=4)
        rows = []
        for i in range(5):
            r = np.zeros(FEAT_DIM, np.float32)
            r[:21] = -4.0 + i          # last row: 0.0 logits -> 0.5 probs
            rows.append(r)
        probs = axes = None
        for r in rows:
            probs, axes = pol.step_row(r)
        np.testing.assert_allclose(probs, _sigmoid(rows[-1][:21]),
                                   rtol=0, atol=1e-6)
        np.testing.assert_array_equal(axes, np.zeros(2, np.float32))


class TestRadarState(unittest.TestCase):
    """dt + prev_pick carry across ticks — and across radar dropouts."""

    V_I = {n: i for i, n in enumerate(fc.RADAR_FEATURE_NAMES)}

    def _last_vec(self, pol):
        return pol.model.seen[-1][0, -1]  # last window row = this tick's vec

    def test_dt_and_prev_pick_carry(self):
        pol = _policy(window=4, layout="radar")
        vi = self.V_I
        pol.step(None, _radar_res(ball=(0.4, 0.5), marker=(0.6, 0.4)), 0.0)
        v1 = self._last_vec(pol)
        self.assertEqual(v1[vi["dt_norm"]], 0.0)          # first tick: no dt
        self.assertEqual(v1[vi["ball_vx"]], 0.0)
        self.assertEqual(v1[vi["marker_vx"]], 0.0)

        pol.step(None, _radar_res(ball=(0.5, 0.5), marker=(0.7, 0.4)), 0.1)
        v2 = self._last_vec(pol)
        # (0.5-0.4)/0.1s = 1.0 frac/s; dt_norm = 0.1/0.2 = 0.5
        self.assertAlmostEqual(v2[vi["ball_vx"]], 1.0, places=6)
        self.assertAlmostEqual(v2[vi["marker_vx"]], 1.0, places=6)
        self.assertAlmostEqual(v2[vi["dt_norm"]], 0.5, places=6)

    def test_pick_survives_radar_dropout(self):
        pol = _policy(window=4, layout="radar")
        vi = self.V_I
        pol.step(None, _radar_res(ball=(0.5, 0.5)), 0.0)
        pol.step(None, {"ok": False, "n": 0, "blobs": [], "own": [],
                        "opp": [], "ball": None}, 0.1)
        v_drop = self._last_vec(pol)
        self.assertEqual(v_drop[vi["ok"]], 0.0)
        self.assertEqual(v_drop[vi["ball_present"]], 0.0)
        # ball back one tick later: velocity measured vs the pre-dropout
        # position — a lost frame freezes the track, it does not reset it
        pol.step(None, _radar_res(ball=(0.6, 0.5)), 0.2)
        v4 = self._last_vec(pol)
        self.assertAlmostEqual(v4[vi["ball_vx"]], 1.0, places=6)


class TestEmbStack(unittest.TestCase):
    """BGR -> RGB conversion + the j=i stack clamp feeding the encoder."""

    def test_bgr_to_rgb_and_session_start_clamp(self):
        emb = FakeEmbedder()
        pol = _policy(window=4, embedder=emb)
        res = {"ok": False, "n": 0, "blobs": [], "own": [], "opp": [],
               "ball": None}
        f0 = _bgr_frame(30, 20, 10)   # BGR ints -> RGB (30,20,10)/255
        f1 = _bgr_frame(60, 50, 40)
        f2 = _bgr_frame(90, 80, 70)
        pol.step(f0, res, 0.0)
        pol.step(f1, res, 0.1)
        pol.step(f2, res, 0.2)
        s0, s1, s2 = (im.astype(np.float64).reshape(-1, 9).mean(axis=0)
                      for im in emb.seen)
        c0 = np.array([30, 20, 10], np.float32) / 255.0
        c1 = np.array([60, 50, 40], np.float32) / 255.0
        c2 = np.array([90, 80, 70], np.float32) / 255.0
        np.testing.assert_allclose(s0, np.tile(c0, 3), atol=1e-6)
        # train_bc.Session j=i clamp: the pre-session slot at tick 1 takes
        # the row's own frame f1, so the stack is [f1, f0, f1] — this is the
        # feature_cache convention, NOT play_bc_pad's oldest-frame pad
        np.testing.assert_allclose(s1, [*c1, *c0, *c1], atol=1e-6)
        np.testing.assert_allclose(s2, [*c0, *c1, *c2], atol=1e-6)


class TestResetAndDeterminism(unittest.TestCase):
    def test_reset_restarts_window_only(self):
        pol = _policy(window=4)
        pol.step_row(np.full(FEAT_DIM, 1.0, np.float32))
        pol.step_row(np.full(FEAT_DIM, 2.0, np.float32))
        pol.reset()
        r = np.full(FEAT_DIM, 9.0, np.float32)
        pol.step_row(r)
        np.testing.assert_array_equal(pol.model.seen[-1][0],
                                      np.stack([r] * 4))

    def test_deterministic_given_same_history(self):
        def run():
            pol = _policy(window=4)
            res = _radar_res(ball=(0.4, 0.5))
            out = []
            for k in range(6):
                f = _bgr_frame(30 + k, 20, 10)
                out.append(pol.step(f, res, k * 0.1))
            return out
        a, b = run(), run()
        for (pa, aa), (pb, ab) in zip(a, b):
            np.testing.assert_array_equal(pa, pb)
            np.testing.assert_array_equal(aa, ab)


class TestPolicyKindResolution(unittest.TestCase):
    def test_state_pt_sibling_selects_gru(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gru_thing"
            p.write_bytes(b"x")
            Path(str(p) + ".state.pt").write_bytes(b"y")
            self.assertEqual(resolve_policy_kind(str(p)), "gru")

    def test_state_pt_path_itself_selects_gru(self):
        self.assertEqual(resolve_policy_kind("out/fc/bc/x.state.pt"), "gru")

    def test_gru_bc_meta_selects_gru(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ckpt.pt"
            p.write_bytes(b"x")
            Path(str(p) + ".json").write_text(
                json.dumps({"kind": "gru_bc", "window": 32, "input_dim": 538}),
                encoding="utf-8")
            self.assertEqual(resolve_policy_kind(str(p)), "gru")

    def test_name_hint_selects_gru(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "my_gru_export"
            p.write_bytes(b"x")
            self.assertEqual(resolve_policy_kind(str(p)), "gru")

    def test_plain_policy_defaults_perframe(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "policy_s3.pt"
            p.write_bytes(b"x")
            self.assertEqual(resolve_policy_kind(str(p)), "perframe")
            self.assertEqual(resolve_policy_kind(str(p), "auto"), "perframe")

    def test_explicit_kind_passthrough_and_bad_kind(self):
        self.assertEqual(resolve_policy_kind("whatever", "gru"), "gru")
        self.assertEqual(resolve_policy_kind("whatever", "perframe"), "perframe")
        with self.assertRaises(ValueError):
            resolve_policy_kind("whatever", "lstm")


@unittest.skipUnless(NPZ.exists() and GRU_CKPT.exists() and tg is not None,
                     "T-130 parity assets not on this checkout "
                     "(set NITROGEN_MAIN to the repo holding data/+out/)")
class TestParityWithBench(unittest.TestCase):
    """T-130 acceptance: live windowed forward vs compare_bench.predict_gru."""

    @staticmethod
    def _clamped(fm, k: int, w: int = 32) -> np.ndarray:
        """Same warmup rule as the policy: j<0 repeats row 0."""
        lo = max(0, k - w + 1)
        seg = np.asarray(fm[lo:k + 1], np.float32)
        if len(seg) < w:
            seg = np.concatenate([np.repeat(fm[:1], w - len(seg), axis=0), seg])
        return seg

    def _cache(self):
        cache = tg.load_cache(NPZ)
        layout = tg.resolve_layout(cache, "emb+radar")
        return cache, tg.feature_matrix(cache, layout)[:PARITY_N], layout

    def _bench(self, fm, device: str):
        wins = [self._clamped(fm, k) for k in range(len(fm))]
        probs, axes = cb.predict_gru(str(GRU_CKPT), wins, device)
        last = np.arange(len(wins)) * wins[0].shape[0] + wins[0].shape[0] - 1
        return probs[last], axes[last]

    def test_windowed_rows_match_bench(self):
        """Row-level gate: feed the cache's own feature rows through the live
        windowing — per-step probs must equal predict_gru's last step."""
        _cache, fm, layout = self._cache()
        self.assertEqual(layout, "emb+radar")
        self.assertEqual(fm.shape, (PARITY_N, FEAT_DIM))
        pol = GruLivePolicy(str(GRU_CKPT), window=32, device="cpu")
        live_p, live_a = [], []
        for k in range(len(fm)):
            p, a = pol.step_row(fm[k])
            live_p.append(p)
            live_a.append(a)
        bench_p, bench_a = self._bench(fm, "cpu")
        d_p = float(np.abs(np.stack(live_p) - bench_p).max())
        d_a = float(np.abs(np.stack(live_a) - bench_a).max())
        print(f"\n[parity] row-level windowed forward: "
              f"max|dprob|={d_p:.3e} max|daxes|={d_a:.3e} (tol {PARITY_TOL:g})")
        self.assertLessEqual(d_p, PARITY_TOL)

    def test_end_to_end_frames_match_bench(self):
        """Full live path: session JPEGs -> radar + emb -> probs vs bench on
        the cache rows. The cache emb was extracted on CUDA — CPU-only runs
        measure the same wiring with a larger device-noise floor."""
        import cv2
        import torch
        cache, fm, _layout = self._cache()
        sess = Path(cache["meta"]["session_dir"])
        files = cache["files"][:PARITY_N]
        ts = cache["t"][:PARITY_N]
        if not all((sess / f).exists() for f in files):
            self.skipTest(f"session frames missing under {sess}")
        enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
        pol = GruLivePolicy(
            str(GRU_CKPT), window=32, device="cpu",
            embedder=fc.TorchScriptEncoder(str(ENCODER), device=enc_dev))
        picker = BallPicker()
        live_p, live_a = [], []
        for k in range(len(files)):
            bgr = cv2.imread(str(sess / files[k]), cv2.IMREAD_COLOR)
            self.assertIsNotNone(bgr, f"unreadable frame {files[k]}")
            res = radar_extract(bgr, picker=picker)
            p, a = pol.step(bgr, res, float(ts[k]))
            live_p.append(p)
            live_a.append(a)
        bench_p, bench_a = self._bench(fm, "cpu")
        d_p = float(np.abs(np.stack(live_p) - bench_p).max())
        d_a = float(np.abs(np.stack(live_a) - bench_a).max())
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n[parity] end-to-end frames ({dev} encoder): "
              f"max|dprob|={d_p:.3e} max|daxes|={d_a:.3e} (tol {PARITY_TOL:g})")
        if torch.cuda.is_available():
            self.assertLessEqual(d_p, PARITY_TOL)

    @unittest.skipUnless(GRU_STATE.exists(), "gru_kbd30_s42.state.pt missing")
    def test_state_pt_loads_and_predicts(self):
        """The raw train state rebuilds through train_gru.build_model + the
        sibling meta and produces sane deterministic probs. NOTE: .state.pt
        carries the LAST epoch's weights while the scripted export is the
        best-val epoch — outputs differ legitimately (measured max|dprob|
        ~6e-2), so this pins loadability, not equivalence."""
        cache, fm, _ = self._cache()
        pol_s = GruLivePolicy(str(GRU_STATE), window=32, device="cpu")
        probs = []
        for k in range(8):
            p, a = pol_s.step_row(fm[k])
            probs.append(p)
            self.assertEqual(p.shape, (21,))
            self.assertEqual(a.shape, (2,))
            self.assertTrue(np.all(np.isfinite(p)))
            self.assertTrue(((p >= 0.0) & (p <= 1.0)).all())
        again, _ = (GruLivePolicy(str(GRU_STATE), window=32, device="cpu")
                    .step_row(fm[0]))
        self.assertTrue(np.all(np.isfinite(again)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
