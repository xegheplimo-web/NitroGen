"""Unit tests for agent/dataset_contract.py (job T-118). All synthetic: hand-
written episode.jsonl/dataset.jsonl rows, in-memory cache dicts and a tiny
dataset dir per test. CPU only, no game stack:

    .venv/Scripts/python.exe -m unittest agent.dataset_contract_test -v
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

from agent import dataset_contract as dc  # noqa: E402

BUTTON_MAP = {b: "UNKNOWN" for b in
              ("A", "B", "X", "Y", "LB", "RB", "LT", "RT", "DPAD_UP",
               "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "L3", "R3", "BACK",
               "START", "GUIDE")}
BUTTON_MAP.update({"A": "SOUTH", "B": "EAST", "LT": "LEFT_TRIGGER",
                   "RT": "RIGHT_TRIGGER"})

HUMAN_CTX = {"label_source": "HUMAN", "source_id": None,
             "button_map": BUTTON_MAP}
OVERLAY_CTX = {"label_source": "overlay_observed", "source_id": None,
               "button_map": BUTTON_MAP}


def _human_row(i=0, t=0.0, buttons=None, **kw):
    r = {"i": i, "t": t, "file": f"frames/{i:06d}.jpg",
         "buttons": list(buttons or []), "lx": 0.0, "ly": 0.0,
         "lt": 0.0, "rt": 0.0}
    r.update(kw)
    return r


def _overlay_row(i=0, t=0.0, *, buttons=None, token_valid=None,
                 button_states=None, validity=None, conf=None, **kw):
    states = {b: "UNKNOWN" for b in BUTTON_MAP}
    states.update(button_states or {})
    vm = {b: False for b in BUTTON_MAP}
    vm.update({a: False for a in ("left_stick_x", "left_stick_y",
                                  "right_stick_x", "right_stick_y",
                                  "left_trigger", "right_trigger")})
    vm.update(validity or {})
    r = {"i": i, "t": t, "timestamp_ms": t * 1000.0,
         "file": f"frames/{i:06d}.jpg",
         "buttons": list(buttons or []), "held": [],
         "lx": None, "ly": None, "lt": None, "rt": None,
         "button_states": states, "validity_mask": vm,
         "token_valid": dict(token_valid or {}),
         "field_confidence": dict(conf or {}),
         "label_source": "overlay_observed",
         "episode_type": "overlay_observed",
         "video_id": "vid1", "video_sha256": "ab" * 32}
    r.update(kw)
    return r


def _cache(n, *, i=None):
    return {"labels_buttons": np.zeros((n, 21), np.float32),
            "labels_axes": np.zeros((n, 4), np.float32),
            "t": np.arange(n, dtype=np.float64) * 0.08,
            "i": (np.arange(n) if i is None else np.asarray(i)),
            "files": np.asarray([f"frames/{k:06d}.jpg" for k in range(n)]),
            "meta": {}}


class TestContractRow(unittest.TestCase):
    def test_human_row_fully_observed(self):
        r = dc.contract_row(_human_row(buttons=["SOUTH"], ly=-0.5),
                            ctx=HUMAN_CTX)
        self.assertIsNone(r["excluded"])
        self.assertEqual(r["source_id"], "human_demo")
        self.assertAlmostEqual(r["source_weight"], 1.0)
        self.assertTrue(r["mask"].all())                  # all 25 dims
        self.assertTrue((r["conf"] == 1.0).all())
        i_south = dc.OUTPUT_DIMS.index("SOUTH")
        self.assertEqual(r["label_b"][i_south], 1.0)
        self.assertEqual(r["label_a"][1], -0.5)

    def test_missing_label_source_excludes(self):
        r = dc.contract_row({"i": 0, "t": 0.0, "buttons": []}, ctx={})
        self.assertEqual(r["excluded"], "missing_label_source")
        self.assertEqual(r["source_weight"], 0.0)
        self.assertFalse(r["mask"].any())

    def test_unlicensed_source_excluded(self):
        ctx = dict(HUMAN_CTX, source_id="handcam_unlicensed")
        r = dc.contract_row(_human_row(), ctx=ctx)
        self.assertTrue(r["excluded"].startswith("unlicensed_source"))
        self.assertEqual(r["source_weight"], 0.0)
        self.assertFalse(r["mask"].any())

    def test_bot_observation_excluded(self):
        ctx = dict(HUMAN_CTX, label_source="bot_observation")
        r = dc.contract_row(_human_row(), ctx=ctx)
        self.assertIsNotNone(r["excluded"])
        self.assertEqual(r["source_weight"], 0.0)

    def test_overlay_partial_masks(self):
        row = _overlay_row(
            buttons=["EAST"],
            token_valid={"EAST": True, "SOUTH": False},
            validity={"left_stick_x": True, "left_trigger": True},
            lx=0.25, lt=200)
        r = dc.contract_row(row, ctx=OVERLAY_CTX)
        self.assertIsNone(r["excluded"])
        self.assertAlmostEqual(r["source_weight"], 0.8)
        m = {d: bool(r["mask"][k]) for k, d in enumerate(dc.OUTPUT_DIMS)}
        self.assertTrue(m["EAST"])
        self.assertFalse(m["SOUTH"])         # UNKNOWN -> never a 0 label
        self.assertFalse(m["WEST"])          # no observation evidence
        self.assertTrue(m["lx"])
        self.assertFalse(m["ly"])            # not observed
        self.assertTrue(m["lt"])
        self.assertFalse(m["rt"])

    def test_unknown_button_never_label0(self):
        # A mapped button whose extractor state is UNKNOWN keeps mask False so
        # the emitted 0 label is inert downstream.
        row = _overlay_row(buttons=[], token_valid={"SOUTH": False},
                           button_states={"A": "UNKNOWN"})
        r = dc.contract_row(row, ctx=OVERLAY_CTX)
        j = dc.OUTPUT_DIMS.index("SOUTH")
        self.assertFalse(r["mask"][j])
        self.assertEqual(r["label_b"][j], 0.0)

    def test_mask_true_on_unknown_button_raises(self):
        row = _overlay_row(buttons=None, token_valid={"SOUTH": True},
                           button_states={"A": "UNKNOWN"})
        row.pop("buttons")                   # no label evidence at all
        row["observed_mask"] = {"SOUTH": True}
        with self.assertRaises(dc.ContractError):
            dc.contract_row(row, ctx=OVERLAY_CTX)

    def test_mask_true_on_none_axis_raises(self):
        row = _overlay_row(buttons=[], observed_mask={"lx": True}, lx=None)
        with self.assertRaises(dc.ContractError):
            dc.contract_row(row, ctx=OVERLAY_CTX)

    def test_explicit_mask_bad_dim_raises(self):
        with self.assertRaises(dc.ContractError):
            dc.contract_row(_human_row(observed_mask={"NOPE": True}),
                            ctx=HUMAN_CTX)

    def test_confidence_per_dim(self):
        row = _overlay_row(buttons=["EAST"], token_valid={"EAST": True},
                           conf={"B": 0.5})
        r = dc.contract_row(row, ctx=OVERLAY_CTX)
        j = dc.OUTPUT_DIMS.index("EAST")
        self.assertAlmostEqual(float(r["conf"][j]), 0.5)
        j2 = dc.OUTPUT_DIMS.index("SOUTH")
        self.assertEqual(float(r["conf"][j2]), 0.0)      # unobserved -> 0

    def test_source_alias_table(self):
        for label_source, want_w in (("HUMAN", 1.0), ("human_pilot", 1.0),
                                     ("overlay_observed", 0.8),
                                     ("handcam_licensed", 0.3)):
            ctx = {"label_source": label_source, "button_map": BUTTON_MAP}
            r = dc.contract_row(_human_row(), ctx=ctx)
            self.assertIsNone(r["excluded"], label_source)
            self.assertAlmostEqual(r["source_weight"], want_w, msg=label_source)


class TestSourceWeightsFile(unittest.TestCase):
    def test_repo_file_loads(self):
        w = dc.load_source_weights()
        self.assertAlmostEqual(w["sources"]["overlay_observed"], 0.8)
        self.assertAlmostEqual(w["heads"]["stick"], 0.5)
        self.assertAlmostEqual(w["heads"]["trigger"], 0.25)

    def test_per_button_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w.yaml"
            p.write_text("sources:\n  human_demo: 1.0\n"
                         "buttons:\n  SOUTH: 2.0\n", encoding="utf-8")
            w = dc.load_source_weights(p)
            self.assertAlmostEqual(w["buttons"]["SOUTH"], 2.0)
            self.assertAlmostEqual(w["buttons"]["EAST"], 1.0)
            self.assertAlmostEqual(w["axes"]["lx"], 1.0)
            self.assertAlmostEqual(w["aliases"]["HUMAN"], "human_demo")

    def test_unlisted_source_weight_zero(self):
        w = dc.load_source_weights()
        self.assertEqual(dc.source_weight("youtube_groupB", w), 0.0)
        self.assertEqual(dc.source_weight(None, w), 0.0)


class TestSessionArrays(unittest.TestCase):
    def test_npz_mask_precedence(self):
        n = 5
        c = _cache(n)
        m25 = np.ones((n, dc.N_DIMS), np.bool_)
        m25[:, dc.OUTPUT_DIMS.index("SOUTH")] = False
        c["observed_mask"] = m25
        c["confidence"] = np.full((n, dc.N_DIMS), 0.9, np.float32)
        c["source_id"] = np.asarray(["overlay_observed"] * n)
        out = dc.session_label_arrays(c, None, ctx=OVERLAY_CTX)
        j = dc.OUTPUT_DIMS.index("SOUTH")
        self.assertFalse(out["mask_b"][:, j].any())
        self.assertTrue(out["mask_b"][:, dc.OUTPUT_DIMS.index("EAST")].all())
        np.testing.assert_allclose(out["conf_b"], 0.9)
        self.assertTrue((out["w_src"] == 0.8).all())
        self.assertEqual(out["stats"]["mode"], "npz")

    def test_label_row_alignment_by_i(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = [_overlay_row(0, 0.0, token_valid={"EAST": True}),
                    _overlay_row(2, 0.16, token_valid={"SOUTH": True},
                                 buttons=["SOUTH"],
                                 button_states={"A": "PRESSED"},
                                 validity={"A": True})]
            (d / "episode.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8")
            c = _cache(3, i=[0, 2, 5])     # i=5 has no label row
            ctx = dict(OVERLAY_CTX)
            # overlay ctx: missing label row -> strict error
            with self.assertRaises(dc.ContractError):
                dc.session_label_arrays(c, d, ctx=ctx)
            # human ctx: missing label row -> defaulted fully-observed
            out = dc.session_label_arrays(c, d, ctx=dict(HUMAN_CTX))
            self.assertEqual(out["stats"]["defaulted"], 1)
            self.assertTrue(out["mask_b"][2].all())

    def test_overlay_mask_from_label_rows(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = [_overlay_row(0, 0.0, token_valid={"EAST": True}),
                    _overlay_row(1, 0.08, token_valid={"SOUTH": False})]
            (d / "episode.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8")
            out = dc.session_label_arrays(_cache(2), d, ctx=OVERLAY_CTX)
            self.assertEqual(out["stats"]["mode"], "labels")
            j = dc.OUTPUT_DIMS.index("EAST")
            self.assertTrue(out["mask_b"][0, j])
            self.assertFalse(out["mask_b"][1, j])
            self.assertTrue((out["w_src"] == 0.8).all())

    def test_excluded_ctx_short_circuits(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "episode.jsonl").write_text("{}\n", encoding="utf-8")
            out = dc.session_label_arrays(
                _cache(4), d, ctx={"label_source": "bot_observation"})
            self.assertFalse(out["mask_b"].any())
            self.assertTrue((out["w_src"] == 0.0).all())
            self.assertEqual(out["stats"]["excluded"], 4)


class TestGate(unittest.TestCase):
    def _session(self, root: Path, name: str, rows: list[dict],
                 fname="episode.jsonl") -> Path:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8")
        return d

    def test_gate_pass_clean_human(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._session(root, "s1", [_human_row(i, i * 0.08)
                                           for i in range(8)],
                              fname="dataset.jsonl")
            (root / "manifest.json").write_text(json.dumps({
                "kind": "train_manifest",
                "split": {"train_sessions": ["s1"], "val_sessions": [],
                          "holdout_sessions": ["h"]},
                "sessions": [{"id": "s1", "dir": str(d),
                              "label_source": "HUMAN"},
                             {"id": "h", "dir": str(root / "h"),
                              "label_source": "HUMAN"}]}), encoding="utf-8")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "PASS", rep)
            names = {c["name"] for c in rep["checks"]}
            self.assertIn("timestamp_monotonic", names)
            self.assertIn("provenance", names)
            self.assertIn("leakage", names)

    def test_gate_fail_nonmonotonic(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [_human_row(i, i * 0.08) for i in range(8)]
            rows[5]["t"] = 0.0
            self._session(root, "s1", rows, fname="dataset.jsonl")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"]
                 if c["name"] == "timestamp_monotonic"][0]
            self.assertEqual(c["status"], "FAIL")
            self.assertIn("s1", c["reason"])

    def test_gate_fail_stick_range(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [_human_row(i, i * 0.08) for i in range(6)]
            rows[2]["lx"] = 1.7
            self._session(root, "s1", rows, fname="dataset.jsonl")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"] if c["name"] == "stick_range"][0]
            self.assertEqual(c["status"], "FAIL")
            self.assertIn("lx", c["reason"])

    def test_gate_fail_unmapped_pressed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            row = _overlay_row(0, 0.0, button_states={"X": "PRESSED"},
                               validity={"X": True})
            self._session(root, "ov", [row])
            rep = dc.run_gate(root, profile={
                "button_map": BUTTON_MAP, "export": {}})
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"]
                 if c["name"] == "button_mapping"][0]
            self.assertEqual(c["status"], "FAIL")
            self.assertIn("X", c["reason"])

    def test_gate_fail_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._session(root, "s1", [_human_row(i, i * 0.08)
                                           for i in range(4)],
                              fname="dataset.jsonl")
            (root / "manifest.json").write_text(json.dumps({
                "kind": "train_manifest",
                "split": {"train_sessions": ["s1"], "val_sessions": ["s1"],
                          "holdout_sessions": []},
                "sessions": [{"id": "s1", "dir": str(d),
                              "label_source": "HUMAN"}]}), encoding="utf-8")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"] if c["name"] == "leakage"][0]
            self.assertEqual(c["status"], "FAIL")
            self.assertIn("s1", c["reason"])

    def test_gate_fail_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [_overlay_row(i, i * 0.08) for i in range(4)]
            for r in rows:
                r.pop("video_sha256"); r.pop("label_source")
                r.pop("source_id", None)
            self._session(root, "np", rows)
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"] if c["name"] == "provenance"][0]
            self.assertEqual(c["status"], "FAIL")

    def test_gate_overlay_mapped_passes_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [_overlay_row(i, i * 0.08, buttons=["EAST"],
                                 button_states={"B": "PRESSED"},
                                 validity={"B": True},
                                 token_valid={"EAST": True})
                    for i in range(4)]
            self._session(root, "ov", rows)
            rep = dc.run_gate(root, profile={
                "button_map": BUTTON_MAP, "export": {}})
            mapping = [c for c in rep["checks"]
                       if c["name"] == "button_mapping"][0]
            self.assertEqual(mapping["status"], "PASS", rep)

    def test_gate_manifest_scopes_sessions(self):
        # A manifest defines the dataset: stray dirs are SKIP-flagged, not
        # gated (their failures can't block the baseline); a missing train
        # session is a coverage FAIL.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._session(root, "s1", [_human_row(i, i * 0.08)
                                           for i in range(4)],
                              fname="dataset.jsonl")
            bad = [_human_row(0, 0.0)]      # provenance-less stray dir
            self._session(root, "stray_np", bad)
            (root / "manifest.json").write_text(json.dumps({
                "kind": "train_manifest",
                "split": {"train_sessions": ["s1"], "val_sessions": [],
                          "holdout_sessions": []},
                "sessions": [{"id": "s1", "dir": str(d),
                              "label_source": "HUMAN"}]}), encoding="utf-8")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "PASS", rep)
            scope = [c for c in rep["checks"] if c["name"] == "scope"][0]
            self.assertEqual(scope["status"], "SKIP")
            self.assertIn("stray_np", scope["reason"])
            gated = {c.get("session") for c in rep["checks"]
                     if c.get("session")}
            self.assertEqual(gated, {"s1"})

    def test_gate_missing_train_session_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._session(root, "s1", [_human_row(i, i * 0.08)
                                           for i in range(4)],
                              fname="dataset.jsonl")
            (root / "manifest.json").write_text(json.dumps({
                "kind": "train_manifest",
                "split": {"train_sessions": ["s1", "ghost"],
                          "val_sessions": [], "holdout_sessions": []},
                "sessions": [{"id": "s1", "dir": str(d),
                              "label_source": "HUMAN"},
                             {"id": "ghost", "dir": str(root / "ghost"),
                              "label_source": "HUMAN"}]}), encoding="utf-8")
            rep = dc.run_gate(root)
            self.assertEqual(rep["gate"], "FAIL")
            c = [c for c in rep["checks"]
                 if c["name"] == "manifest_coverage"][0]
            self.assertEqual(c["status"], "FAIL")
            self.assertIn("ghost", c["reason"])


if __name__ == "__main__":
    unittest.main()
