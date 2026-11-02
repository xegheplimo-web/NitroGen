"""Unit tests for agent/compare_bench.py (job T-110). All synthetic: tiny
session dirs with real-but-fake JPEGs, stub scripted checkpoints, hand-computed
expected metrics. CPU only:

    .venv/Scripts/python.exe -m unittest agent.compare_bench_test -v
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

from agent import compare_bench as cb  # noqa: E402
from agent import train_gru as tg      # noqa: E402


def _write_cache(path: Path, n: int, *, buttons, axes, t, sid="sess",
                 radar_dim=4, observed_mask=None, source_id=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(1)
    meta = {"kind": "feature_cache", "session_id": sid,
            "feature_schema_hash": "f", "encoder_hash": None,
            "normalizer_version": "raw_v1", "source_sha256": "s",
            "label_source": "HUMAN", "frames": n, "emb_dim": None, "stack": 3}
    arrs = {"_meta": np.asarray(json.dumps(meta)),
            "radar_feat": rng.rand(n, radar_dim).astype(np.float32),
            "labels_buttons": buttons.astype(np.float32),
            "labels_axes": axes.astype(np.float32),
            "t": np.asarray(t, np.float64),
            "i": np.arange(n),
            "files": np.asarray([f"frames/{k:06d}.jpg" for k in range(n)])}
    if observed_mask is not None:
        arrs["observed_mask"] = np.asarray(observed_mask)
    if source_id is not None:
        arrs["source_id"] = np.asarray(source_id)
    np.savez_compressed(path, **arrs)
    return path


def _session_with_frames(root: Path, sid: str, n: int):
    import cv2
    d = root / sid
    (d / "frames").mkdir(parents=True, exist_ok=True)
    img = np.full((256, 256, 3), 90, np.uint8)
    img[:, :, 1] = 140
    for k in range(n):
        assert cv2.imwrite(str(d / "frames" / f"{k:06d}.jpg"), img)
    return d


def _scripted_champion(path: Path):
    """A TorchScript stub with the champion's surface: .backbone.conv1 gives
    _stack_of() its 3, forward(x)->(logits, axes) like train_bc.Net."""
    import torch
    import torch.nn as nn

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(9, 4, 1)

        def forward(self, x):
            return x[:, :4].mean(dim=(2, 3))

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()
            self.btn = nn.Linear(4, 21)
            self.axis = nn.Linear(4, 2)
            with torch.no_grad():
                self.btn.weight.zero_()
                self.btn.bias.fill_(-4.0)
                self.btn.bias[5] = 4.0          # always predicts button 5
                self.axis.weight.zero_()
                self.axis.bias.zero_()

        def forward(self, x):
            f = self.backbone(x)
            return self.btn(f), torch.tanh(self.axis(f))

    torch.jit.script(Stub().eval()).save(str(path))
    return path


def _scripted_gru(path: Path, input_dim=4, predict_btn=5):
    import torch
    m = tg.build_model(input_dim=input_dim, hidden=8, layers=2, n_buttons=21)
    with torch.no_grad():
        for prm in m.btn.parameters():
            prm.zero_()
        m.btn.bias.fill_(-3.0)
        m.btn.bias[predict_btn] = 3.0
        for prm in m.axis.parameters():
            prm.zero_()
    torch.jit.script(m.eval()).save(str(path))
    return path


def _manifest(path: Path, sessions: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "kind": "train_manifest",
        "split": {
            "train_sessions": [s["id"] for s in sessions if s["split"] == "train"],
            "val_sessions": [s["id"] for s in sessions if s["split"] == "val"],
            "holdout_sessions": [s["id"] for s in sessions
                                 if s["split"] == "holdout"]},
        "sessions": sessions}), encoding="utf-8")
    return path


class TestEvents(unittest.TestCase):
    def test_events_from_binary_runs(self):
        f = np.array([0, 1, 1, 1, 0, 1, 0, 0, 1, 1])
        t = np.arange(10, dtype=np.float64)
        ev = cb._events_from_binary(f, t, gap_s=0.0)
        self.assertEqual([(e[0], e[1]) for e in ev], [(1, 3), (5, 5), (8, 9)])

    def test_events_merge_within_gap(self):
        f = np.array([0, 1, 0, 0, 1, 0])
        t = np.array([0.0, 1.0, 1.4, 1.8, 2.0, 5.0])
        ev = cb._events_from_binary(f, t, gap_s=1.5)
        self.assertEqual([(e[0], e[1]) for e in ev], [(1, 4)])

    def test_event_pr_overlap_semantics(self):
        # truth: two press events; pred: one wide event spanning both
        tt = np.array([0, 1, 1, 0, 0, 1, 1, 0])
        pp = np.array([0, 1, 1, 1, 1, 1, 0, 0])
        t = np.arange(8, dtype=np.float64)
        pr = cb.event_pr(pp, tt, t)
        self.assertAlmostEqual(pr["precision"], 1.0)   # 1 pred event, it hit
        self.assertAlmostEqual(pr["recall"], 1.0)      # both true events hit
        self.assertEqual(pr["pred_events"], 1)
        self.assertEqual(pr["true_events"], 2)

    def test_event_pr_false_positive(self):
        tt = np.array([0, 1, 0, 0])
        pp = np.array([1, 0, 0, 1])
        t = np.arange(4, dtype=np.float64)
        pr = cb.event_pr(pp, tt, t)
        self.assertAlmostEqual(pr["precision"], 0.0)
        self.assertAlmostEqual(pr["recall"], 0.0)


class TestMetricsCalc(unittest.TestCase):
    def _blocks(self):
        # one block, 6 rows, 2 buttons used (5 and 18), t spacing 0.1
        probs = np.zeros((6, 21), np.float32)
        probs[:, 5] = 0.9                  # always predicts btn5 on
        probs[0, 18] = 0.8                 # plus btn18 on row0
        truth = np.zeros((6, 21), np.float32)
        truth[:, 5] = 1.0                  # btn5 truly on all rows
        truth[3, 18] = 1.0                 # btn18 truly on row3 only
        pa = np.zeros((6, 2), np.float32)
        ta = np.zeros((6, 2), np.float32)
        pa[1] = [0.6, 0.0]
        ta[1] = [1.0, 0.0]                 # 0.4 err on one lx
        ta[2] = [-1.0, 0.0]
        t = np.arange(6, dtype=np.float64) * 0.1
        return [{"probs": probs, "axes_pred": pa, "truth_b": truth,
                 "truth_a": ta, "t": t}]

    def test_frame_metrics_hand_computed(self):
        m = cb.evaluate_blocks(self._blocks(), window=3, stick_eps=0.15,
                               event_gap_s=0.0)
        # per-element acc: btn5 -> 6/6 correct; btn18 -> pred on row0 (fp) and
        # row3 truth missed; others all correct.
        # errors: row0 btn18 fp, row3 btn18 fn -> 2 wrong of 126 elements
        self.assertAlmostEqual(m["button_acc"], 124 / 126, places=4)
        p = m["per_button"]["EAST"]
        self.assertEqual(p["support"], 6)
        self.assertAlmostEqual(p["precision"], 1.0)
        self.assertAlmostEqual(m["per_button"]["SOUTH"]["recall"], 0.0)
        # macro-F1 over support>=20 only -> nothing qualifies
        self.assertEqual(m["macro_f1"], 0.0)
        # exact match (button-set + stick bins): row0 extra btn, row2 stick
        # bin -1 vs 0, row3 btn18 fn -> rows 1,4,5 exact = 3/6
        self.assertAlmostEqual(m["exact_action_match"], 3 / 6, places=4)
        # mae over all rows: |0.4| + |1.0|(row2 ly? no -> row2 pred 0 vs -1 ->1.0)
        # row1: |0.6-1|=0.4 ; row2: |0-(-1)|=1.0 -> total 1.4 over 12 cells
        self.assertAlmostEqual(m["stick_mae"], 1.4 / 12, places=4)
        # controlled rows (|true|>eps): rows 1,2 -> errs 0.4 and 1.0 over 4
        self.assertAlmostEqual(m["stick_mae_controlled"], 1.4 / 4, places=4)
        # windows of 3 ending at rows 3,4,5; exact-per-row flags
        # [F,T,T,F,T,T] -> no full window -> rate 0
        self.assertAlmostEqual(m["window_exact_match"], 0.0, places=4)
        # event: btn5 truth one event [0..5], pred one event [0..5] -> 1/1
        ev = m["event_per_button"]["EAST"]
        self.assertAlmostEqual(ev["precision"], 1.0)
        self.assertAlmostEqual(ev["recall"], 1.0)

    def test_window_exact_match_all_ok(self):
        b = self._blocks()
        b[0]["probs"] = np.zeros((6, 21), np.float32)
        b[0]["probs"][:, 5] = 0.9          # predictions exactly match buttons
        b[0]["probs"][3, 18] = 0.8         # ... including the row3 press
        b[0]["axes_pred"] = np.array([[0, 0]] * 6, np.float32)
        b[0]["axes_pred"][1] = [0.9, 0.0]
        b[0]["axes_pred"][2] = [-0.9, 0.0]  # stick bins match too
        m = cb.evaluate_blocks(b, window=3, stick_eps=0.15, event_gap_s=0.0)
        self.assertAlmostEqual(m["exact_action_match"], 1.0, places=4)
        self.assertAlmostEqual(m["window_exact_match"], 1.0, places=4)
        self.assertAlmostEqual(m["button_acc"], 1.0, places=4)


class TestMaskedMetrics(unittest.TestCase):
    def test_masked_dims_contribute_nothing(self):
        # Same fixture as the unmasked hand-computed test but with button dim
        # 18 fully masked: its fp/fn must drop out of every metric.
        probs = np.zeros((6, 21), np.float32)
        probs[:, 5] = 0.9
        probs[0, 18] = 0.8                 # fp on a masked dim -> inert
        truth = np.zeros((6, 21), np.float32)
        truth[:, 5] = 1.0
        truth[3, 18] = 1.0                 # fn on a masked dim -> inert
        mb = np.ones((6, 21), np.bool_)
        mb[:, 18] = False
        t = np.arange(6, dtype=np.float64) * 0.1
        blk = [{"probs": probs, "axes_pred": np.zeros((6, 2), np.float32),
                "truth_b": truth, "truth_a": np.zeros((6, 2), np.float32),
                "t": t, "mask_b": mb}]
        m = cb.evaluate_blocks(blk, window=3, stick_eps=0.15,
                               event_gap_s=0.0)
        self.assertAlmostEqual(m["button_acc"], 1.0, places=4)
        self.assertNotIn("SOUTH", m["per_button"])
        # exact match: row0's fp is on a masked dim -> all rows exact
        self.assertAlmostEqual(m["exact_action_match"], 1.0, places=4)

    def test_fully_masked_row_contributes_nothing(self):
        probs = np.zeros((4, 21), np.float32)
        probs[:, 5] = 0.9
        truth = np.zeros((4, 21), np.float32)
        truth[:, 5] = 1.0
        truth[2, 0] = 1.0                  # would be a fn if counted
        probs[2, 0] = 0.0
        probs[2, 1] = 0.9                  # would be an fp if counted
        mb = np.ones((4, 21), np.bool_)
        mb[2, :] = False                   # whole row unobserved
        t = np.arange(4, dtype=np.float64) * 0.1
        blk = [{"probs": probs, "axes_pred": np.zeros((4, 2), np.float32),
                "truth_b": truth, "truth_a": np.zeros((4, 2), np.float32),
                "t": t, "mask_b": mb}]
        m = cb.evaluate_blocks(blk, window=2, stick_eps=0.15,
                               event_gap_s=0.0)
        # 63 observed elements, all correct -- NOT 4x21 minus errors
        self.assertAlmostEqual(m["button_acc"], 1.0, places=4)
        # the masked row is not counted as an exact row either
        self.assertAlmostEqual(m["exact_action_match"], 1.0, places=4)

    def test_masked_axis_contributes_nothing(self):
        probs = np.zeros((3, 21), np.float32)
        truth = np.zeros((3, 21), np.float32)
        pa = np.zeros((3, 2), np.float32)
        ta = np.zeros((3, 2), np.float32)
        pa[:, 1] = 1.0                     # ly pred wrong everywhere
        ta[:, 1] = -1.0                    # ly truth far
        ma = np.ones((3, 4), np.bool_)
        ma[:, 1] = False                   # ly unobserved
        mb = np.ones((3, 21), np.bool_)
        t = np.arange(3, dtype=np.float64) * 0.1
        blk = [{"probs": probs, "axes_pred": pa, "truth_b": truth,
                "truth_a": ta, "t": t, "mask_b": mb, "mask_a": ma}]
        m = cb.evaluate_blocks(blk, window=2, stick_eps=0.15,
                               event_gap_s=0.0)
        self.assertAlmostEqual(m["stick_mae"], 0.0, places=4)

    def test_noop_compliance_partial_rows_not_counted(self):
        # A frame is only 'no-op' when every button dim is observed; partial
        # masks never count as idle evidence.
        probs = np.zeros((4, 21), np.float32)
        truth = np.zeros((4, 21), np.float32)
        mb = np.ones((4, 21), np.bool_)
        mb[1, 0] = False                   # row1 partially observed
        mb[2, :] = False                   # row2 fully unobserved
        t = np.arange(4, dtype=np.float64) * 0.1
        blk = [{"probs": probs, "axes_pred": np.zeros((4, 2), np.float32),
                "truth_b": truth, "truth_a": np.zeros((4, 2), np.float32),
                "t": t, "mask_b": mb}]
        m = cb.evaluate_blocks(blk, window=2, stick_eps=0.15,
                               event_gap_s=0.0)
        noop = m["noop"]
        self.assertEqual(noop["fully_observed_rows"], 2)     # rows 0,3 only
        self.assertEqual(noop["true_noop"], 2)               # rows 0,3
        self.assertEqual(noop["partial_observed_rows"], 2)   # rows 1,2

    def test_per_source_breakdown(self):
        # Two rows from two sources: the breakdown separates their metrics
        # and a fully-masked source still shows up with inert metrics.
        probs = np.zeros((2, 21), np.float32)
        probs[:, 5] = 0.9
        truth = np.zeros((2, 21), np.float32)
        truth[:, 5] = 1.0
        truth[1, 7] = 1.0                    # miss on the overlay row only
        mb = np.ones((2, 21), np.bool_)
        t = np.arange(2, dtype=np.float64) * 0.1
        blk = [{"probs": probs, "axes_pred": np.zeros((2, 2), np.float32),
                "truth_b": truth, "truth_a": np.zeros((2, 2), np.float32),
                "t": t, "mask_b": mb,
                "src": np.asarray(["human_demo", "overlay_observed"])}]
        m_of = lambda b: cb.evaluate_blocks(b, window=2, stick_eps=0.15,
                                            event_gap_s=0.0)
        per = cb.per_source_metrics(blk, m_of)
        self.assertIn("human_demo", per)
        self.assertIn("overlay_observed", per)
        self.assertEqual(per["human_demo"]["frames"], 1)
        self.assertEqual(per["overlay_observed"]["frames"], 1)
        self.assertAlmostEqual(per["human_demo"]["button_acc"], 1.0)
        self.assertAlmostEqual(per["overlay_observed"]["button_acc"],
                               20 / 21, places=3)


class TestPredictors(unittest.TestCase):
    def test_predict_gru_runs_scripted(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            ck = _scripted_gru(Path(td) / "g.pt", input_dim=4)
            feats = np.random.RandomState(0).rand(7, 4).astype(np.float32)
            probs, axes = cb.predict_gru(str(ck), [feats], "cpu")
            self.assertEqual(probs.shape, (7, 21))
            self.assertEqual(axes.shape, (7, 2))
            self.assertTrue((probs[:, 5] > 0.9).all())
            self.assertTrue((probs[:, 0] < 0.1).all())

    def test_predict_champion_uses_session_stack(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            d = _session_with_frames(tmp, "s", 6)
            ck = _scripted_champion(tmp / "c.pt")
            rows = [{"files": [str(d / "frames" / f"{k:06d}.jpg")
                               for k in range(6)]}]
            probs, axes = cb.predict_champion(str(ck), rows, "cpu", batch=4)
            self.assertEqual(probs.shape, (6, 21))
            self.assertTrue((probs[:, 5] > 0.9).all())
            self.assertTrue((probs[:, 1] < 0.1).all())


class TestBenchRun(unittest.TestCase):
    def _fixture(self, td: str, n=12):
        tmp = Path(td)
        rng = np.random.RandomState(0)
        t = np.arange(n) * 0.1
        bv = np.zeros((n, 21), np.float32)
        bv[:, 5] = 1.0
        av = np.zeros((n, 4), np.float32)
        d_tr = _session_with_frames(tmp, "tr", n)
        d_va = _session_with_frames(tmp, "va", n)
        _write_cache(tmp / "fc" / "human" / "tr.npz", n, buttons=bv, axes=av,
                     t=t, sid="tr")
        _write_cache(tmp / "fc" / "human" / "va.npz", n, buttons=bv, axes=av,
                     t=t, sid="va")
        _manifest(tmp / "manifest.json", [
            {"id": "tr", "dir": str(d_tr), "split": "train",
             "label_source": "HUMAN"},
            {"id": "va", "dir": str(d_va), "split": "val",
             "label_source": "HUMAN"},
            {"id": "hd", "dir": str(tmp / "hd"), "split": "holdout",
             "label_source": "HUMAN"}])
        champ = _scripted_champion(tmp / "champ.pt")
        gru = _scripted_gru(tmp / "gru.pt", input_dim=4)
        (tmp / "gru.json").write_text(json.dumps({
            "seed": 42, "feature_layout": "radar", "input_dim": 4,
            "split": {"method": "manifest",
                      "eval_rows": [{"session_id": "va",
                                     "cache": str(tmp / "fc" / "human" / "va.npz"),
                                     "row_start": 0, "row_end": n}]}}))
        return tmp, champ, gru

    def _cfg(self, tmp: Path, champ, gru, **kw):
        args = ["--manifest", str(tmp / "manifest.json"),
                "--cache-dir", str(tmp / "fc"),
                "--champion", str(champ), "--gru", str(gru),
                "--out", str(tmp / "bench.json"), "--device", "cpu"]
        args += [str(x) for pair in kw.pop("argv", []) for x in pair]
        return cb.build_parser().parse_args(args)

    def test_run_writes_report(self):
        with tempfile.TemporaryDirectory() as td:
            tmp, champ, gru = self._fixture(td)
            rep = cb.run_bench(self._cfg(tmp, champ, gru))
            self.assertTrue((tmp / "bench.json").exists())
            self.assertIn("champion", rep["results"])
            self.assertIn("gru_seed42", rep["results"])
            self.assertEqual(rep["results"]["champion"]["button_acc"], 1.0)
            self.assertAlmostEqual(
                rep["results"]["gru_seed42"]["button_acc"], 1.0, places=4)
            self.assertEqual(rep["inputs"]["eval_source"], "split_spec")
            self.assertIn("manifest_sha256", rep["inputs"])
            self.assertIn("va", rep["inputs"]["cache_sha256"])
            # T-118 masked metrics + per-source breakdown at run level
            gm = rep["results"]["gru_seed42"]
            self.assertTrue(rep["inputs"]["metric_conventions"]["masked"])
            self.assertIn("per_source", gm)
            self.assertIn("human_demo", gm["per_source"])
            self.assertEqual(gm["per_source"]["human_demo"]["frames"], 12)
            self.assertIn("per_source", rep["results"]["champion"])
            noop = gm["noop"]
            self.assertEqual(noop["fully_observed_rows"], 12)
            self.assertEqual(noop["partial_observed_rows"], 0)

    def test_manifest_eval_rows_when_no_spec(self):
        with tempfile.TemporaryDirectory() as td:
            tmp, champ, gru = self._fixture(td)
            cfg = self._cfg(tmp, champ, gru,
                            argv=[["--no-split-spec"]])
            rep = cb.run_bench(cfg)
            self.assertEqual(rep["inputs"]["eval_source"], "manifest")
            self.assertEqual(rep["results"]["champion"]["frames"], 12)

    def test_holdout_session_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp, champ, gru = self._fixture(td)
            rows = [{"session_id": "hd", "dir": str(tmp / "hd"),
                     "cache": "x", "row_start": 0, "row_end": 5}]
            with self.assertRaises(ValueError):
                tg.guard_holdout(["hd"], [r["session_id"] for r in rows])

    def test_verdict_thresholds(self):
        v = cb.offline_verdict({"button_acc": 0.95, "macro_f1": 0.80,
                                "stick_mae_controlled": 0.10},
                               champion=None, skill_drops=[])
        self.assertEqual(v["offline_gate"], "PASS")
        v2 = cb.offline_verdict({"button_acc": 0.90, "macro_f1": 0.80,
                                 "stick_mae_controlled": 0.10},
                                champion=None, skill_drops=[])
        self.assertEqual(v2["offline_gate"], "FAIL")
        self.assertIn("button_acc", v2["failed"])
        v3 = cb.offline_verdict({"button_acc": 0.95, "macro_f1": 0.80,
                                 "stick_mae_controlled": 0.10},
                                champion=None,
                                skill_drops=[{"skill": "pass", "delta": -0.05}])
        self.assertEqual(v3["offline_gate"], "FAIL")
        self.assertIn("skill_regression", v3["failed"])

    def test_skill_tags_group_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            tmp, champ, gru = self._fixture(td, n=24)
            tag_file = tmp / "tags.jsonl"
            tag_file.write_text(
                json.dumps({"session": "va", "skill_tag": "switch", "i0": 0,
                            "i1": 23, "t0": 0.0, "t1": 99.0, "evidence": {},
                            "reason": None}) + "\n")
            cfg = self._cfg(tmp, champ, gru,
                            argv=[["--skill-tags", str(tag_file)]])
            rep = cb.run_bench(cfg)
            per = rep["results"]["gru_seed42"].get("per_skill") or {}
            self.assertIn("switch", per)
            self.assertEqual(per["switch"]["frames"], 24)


if __name__ == "__main__":
    unittest.main()
