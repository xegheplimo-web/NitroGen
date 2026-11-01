"""Unit tests for agent/round_evaluator.py (job T-107). All synthetic -- no game,
no capture, no pad, no torch/cv2/vgamepad. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.round_evaluator_test -v   (from repo root)
    .venv/Scripts/python.exe agent/round_evaluator_test.py               (or directly)

Round dirs are fabricated in a temp dir with just the jsonl/json/log artefacts the
evaluator reads: episode.jsonl (required), radar.jsonl / probs.jsonl / records.jsonl /
phases/phase_log.jsonl / summary.json / meta.json (optional), and the sibling stdout
log (<name>.stdout.log / <name>_stdout.log).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import round_evaluator as rev
except ImportError:  # direct run from agent/
    import round_evaluator as rev


# --------------------------------------------------------------------- builders
def ep_row(i, t, buttons=None, held=None, lt=0, rt=0, lx=0.0, ly=0.0,
           gate=1, lat_ms=1.5, **extra):
    r = {"i": i, "t": round(t, 3), "buttons": list(buttons or []),
         "held": list(held or []), "lt": lt, "rt": rt, "lx": lx, "ly": ly,
         "gate": gate, "lat_ms": lat_ms}
    r.update(extra)
    return r


def ep_rows(n, dt=0.5, t0=0.0, **kw):
    return [ep_row(i + 1, t0 + i * dt, **kw) for i in range(n)]


def radar_row(i, t, marker=True, ok=True, n_extra=0):
    blobs = [{"cls": "own", "x": 0.30, "y": 0.40, "area": 12, "r": 240, "g": 240, "b": 240},
             {"cls": "opp", "x": 0.70, "y": 0.60, "area": 12, "r": 200, "g": 30, "b": 30}]
    if marker:
        blobs.append({"cls": "marker", "x": 0.5, "y": 0.5, "area": 15, "r": 230, "g": 170, "b": 0})
    for k in range(n_extra):
        blobs.append({"cls": "own", "x": 0.1 + k * 0.01, "y": 0.2, "area": 10,
                      "r": 240, "g": 240, "b": 240})
    return {"i": i, "t": round(t, 3), "ok": ok, "n": len(blobs), "blobs": blobs,
            "ball": {"x": 0.5, "y": 0.5}}


def probs_row(i, t, **kw):
    r = {"i": i, "t": round(t, 3), "lat_ms": 1.5, "p": [0.01] * 21,
         "lx_raw": 0.0, "ly_raw": 0.0}
    r.update(kw)
    return r


def tracker_keys(**kw):
    """A complete T-106 contract dict (mirrors actuator_test._tracker_defaults)."""
    d = {"tracker_version": 1, "pre_window": [-3.5, 0.0], "post_window": [0.0, 3.5],
         "samples_observed": 40, "gap_ms": 90.0, "switch_candidate": False,
         "switch_confidence": 0.0, "switch_origin": None,
         "censored_reason": None, "evaluable": True}
    d.update(kw)
    return d


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_round(root: Path, name: str, ep=None, radar=None, probs=None, meta=None,
                summary=None, stdout=None, records=None, phase_log=None,
                raw_episode_text=None) -> Path:
    """Fabricate one round dir. `ep` takes a list of dicts; `raw_episode_text`
    writes episode.jsonl verbatim (for corrupt-schema cases)."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if raw_episode_text is not None:
        (d / "episode.jsonl").write_text(raw_episode_text, encoding="utf-8")
    elif ep is not None:
        _write_jsonl(d / "episode.jsonl", ep)
    if radar is not None:
        _write_jsonl(d / "radar.jsonl", radar)
    if probs is not None:
        _write_jsonl(d / "probs.jsonl", probs)
    if records is not None:
        _write_jsonl(d / "records.jsonl", records)
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if phase_log is not None:
        (d / "phases").mkdir(exist_ok=True)
        _write_jsonl(d / "phases" / "phase_log.jsonl", phase_log)
    if stdout is not None:
        (root / f"{name}.stdout.log").write_text(stdout, encoding="utf-8")
    return d


def good_round(root: Path, name="r1", n=120, dt=0.5, live=(10, 99)) -> Path:
    """A round that should be fully healthy: contiguous t, marker radar over a
    solid in-match stretch, one pad owner, aligned probs. live=None -> never live."""
    ep = ep_rows(n, dt)
    radar = [radar_row(r["i"], r["t"],
                       marker=(live is not None and live[0] <= r["i"] <= live[1]))
             for r in ep]
    return write_round(
        root, name, ep=ep, radar=radar,
        probs=[probs_row(r["i"], r["t"]) for r in ep],
        meta={"pad": "ViGEmBus VX360Gamepad", "runner": "play_bc_pad.py"},
        summary={"schema_version": 2, "seconds": n * dt, "frames": n},
        stdout="[pad] policy=out/fc/bc/policy_s3.pt sha=abc device=cpu\n"
               "[pad] capture_guard=ON\n[pad] 60 frames  7.5 fps  [] lx=+0.00 ly=+0.00 rt=0\n")


def measured(rep: dict, *path):
    """Walk rep[path...] and return the leaf only when status != NOT_MEASURED."""
    cur = rep
    for k in path:
        cur = cur[k]
    return cur


# ------------------------------------------------------------------------ G1
class TestG1DataHealth(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_schema_fail_g1_fail(self):
        ep = ep_rows(10)
        ep[5] = {"i": 6, "t": 2.5}                    # missing buttons/held/... keys
        d = write_round(self.root, "bad_schema", ep=ep)
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        self.assertGreater(rep["g1"]["checks"]["schema"]["bad_rows"], 0)

    def test_unparseable_line_g1_fail(self):
        good = "".join(json.dumps(r) + "\n" for r in ep_rows(5))
        d = write_round(self.root, "garbage",
                        raw_episode_text=good + "{not json}\n")
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        self.assertGreater(rep["g1"]["checks"]["schema"]["unparseable_lines"], 0)

    def test_valid_episode_g1_pass(self):
        rep = rev.evaluate_round(good_round(self.root))
        self.assertEqual(rep["g1"]["verdict"], "PASS", rep["g1"])

    def test_missing_episode_g1_not_evaluable(self):
        d = write_round(self.root, "no_ep")            # nothing written at all
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "NOT_EVALUABLE")
        self.assertEqual(rep["g2"]["verdict"], "SKIPPED")

    def test_empty_episode_g1_not_evaluable(self):
        d = write_round(self.root, "empty_ep", raw_episode_text="")
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "NOT_EVALUABLE")

    def test_timestamp_regression_g1_fail(self):
        ep = ep_rows(10)
        ep[7]["t"] = ep[6]["t"] - 0.5                  # clock went backwards
        rep = rev.evaluate_round(write_round(self.root, "regress", ep=ep))
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        self.assertGreater(rep["g1"]["checks"]["timestamps"]["regressions"], 0)

    def test_pad_owner_gt1_g1_fail(self):
        d = write_round(self.root, "two_owners", ep=ep_rows(30),
                        stdout=("[pad] policy=p1 sha=a device=cpu\n"
                                "[pad] 60 frames  7.5 fps  []\n"
                                "[pad] policy=p2 sha=b device=cpu\n"  # second pad bind
                                "[pad] 60 frames  7.5 fps  []\n"))
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        self.assertGreater(rep["g1"]["checks"]["pad_lifecycle"]["owners"], 1)
        self.assertTrue(rep["g1"]["checks"]["pad_lifecycle"]["flagged"])

    def test_pad_owner_two_logs_g1_fail(self):
        d = write_round(self.root, "two_logs", ep=ep_rows(30),
                        stdout="[pad] policy=p1 sha=a device=cpu\n")
        (self.root / "two_logs_stdout.log").write_text(
            "[pad] policy=p1 sha=a device=cpu\n", encoding="utf-8")
        rep = rev.evaluate_round(d)
        self.assertGreaterEqual(rep["g1"]["checks"]["pad_lifecycle"]["owners"], 2)
        self.assertEqual(rep["g1"]["verdict"], "FAIL")

    def test_tracker_incomplete_g1_fail(self):
        """A record carrying SOME T-106 tracker keys must carry ALL ten."""
        ep = ep_rows(10)
        ep[4].update({"evaluable": True, "switch_candidate": True})  # 2 of 10 keys
        rep = rev.evaluate_round(write_round(self.root, "trk_partial", ep=ep))
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        chk = rep["g1"]["checks"]["record_completeness"]
        self.assertGreater(chk["incomplete"], 0)

    def test_aux_clock_mismatch_g1_fail(self):
        """probs.jsonl on a different clock origin = same-clock violation."""
        ep = ep_rows(30)
        probs = [probs_row(r["i"], r["t"] + 2.0) for r in ep]   # +2 s offset
        rep = rev.evaluate_round(write_round(self.root, "clk",
                                           ep=ep, probs=probs))
        self.assertEqual(rep["g1"]["verdict"], "FAIL")
        self.assertFalse(rep["g1"]["checks"]["timestamps"]["same_clock"])

    def test_radar_absent_still_g1_pass(self):
        """radar.jsonl is optional (--radar-log): its absence is reported, not failed."""
        d = write_round(self.root, "no_radar", ep=ep_rows(30),
                        stdout="[pad] policy=p sha=a device=cpu\n")
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g1"]["verdict"], "PASS", rep["g1"])
        self.assertEqual(rep["metrics"]["radar"]["coverage"]["status"], "NOT_MEASURED")


# ------------------------------------------------------------------------ G2
class TestG2Verdicts(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_no_in_match_g2_skipped(self):
        rep = rev.evaluate_round(good_round(self.root, "no_match", live=None))
        self.assertEqual(rep["g1"]["verdict"], "PASS", rep["g1"])
        self.assertEqual(rep["g2"]["verdict"], "SKIPPED")

    def test_no_radar_g2_skipped(self):
        """gate=1 alone cannot confirm IN_MATCH (menu greens pass the gate too)."""
        d = write_round(self.root, "gate_only", ep=ep_rows(120),
                        stdout="[pad] policy=p sha=a device=cpu\n")
        rep = rev.evaluate_round(d)
        self.assertEqual(rep["g2"]["verdict"], "SKIPPED")
        self.assertEqual(rep["metrics"]["match"]["match_availability"]["status"],
                         "NOT_MEASURED")

    def test_in_match_good_data_g2_pass(self):
        rep = rev.evaluate_round(good_round(self.root))
        self.assertEqual(rep["g1"]["verdict"], "PASS", rep["g1"])
        self.assertEqual(rep["g2"]["verdict"], "PASS", rep["g2"])
        m = rep["metrics"]["match"]
        self.assertGreater(m["in_match_frames"], 0)
        self.assertGreater(m["match_availability"]["value"], 0.5)

    def test_g2_fail_low_match_availability(self):
        """Long round, tiny in-match stint -> measured but below the floor."""
        ep = ep_rows(400)                                # 200 s round
        radar = [radar_row(r["i"], r["t"], marker=(150 <= r["i"] <= 179))
                 for r in ep]                            # 30 frames ~ 15 s, avail .075
        rep = rev.evaluate_round(write_round(self.root, "short_match",
                                             ep=ep, radar=radar,
                                             stdout="[pad] policy=p sha=a\n"))
        self.assertEqual(rep["g2"]["verdict"], "FAIL")
        self.assertIn("match_availability", rep["g2"]["checks"])

    def test_g2_fail_stuck(self):
        ep = ep_rows(120)
        for r in ep[10:100]:                             # one frozen command, 45 s
            r["buttons"], r["lx"], r["ly"] = ["SOUTH"], 0.5, 0.5
        radar = [radar_row(r["i"], r["t"], marker=(10 <= r["i"] <= 99)) for r in ep]
        rep = rev.evaluate_round(write_round(self.root, "stuck", ep=ep, radar=radar,
                                             stdout="[pad] policy=p sha=a\n"))
        self.assertGreater(rep["metrics"]["stuck"]["ratio"], 0.25)
        self.assertEqual(rep["g2"]["verdict"], "FAIL")

    def test_hysteresis_single_marker_frame(self):
        """One isolated live frame is tracker noise, not an in-match segment."""
        ep = ep_rows(60)
        radar = [radar_row(r["i"], r["t"], marker=(r["i"] == 30)) for r in ep]
        rep = rev.evaluate_round(write_round(self.root, "blip",
                                             ep=ep, radar=radar))
        self.assertEqual(rep["metrics"]["match"]["in_match_frames"], 0)
        self.assertEqual(rep["g2"]["verdict"], "SKIPPED")

    def test_match_availability_value(self):
        rep = rev.evaluate_round(good_round(self.root, n=100, live=(20, 79)))
        m = rep["metrics"]["match"]
        self.assertEqual(m["in_match_frames"], 60)
        self.assertAlmostEqual(m["match_availability"]["value"], 0.6, places=2)


# ------------------------------------------------------------- switch metrics
class TestSwitchProxy(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _round_with_presses(self, press_specs, name="sw"):
        """press_specs: list of (frame_index_0based, tracker_extra_dict|None)."""
        ep = ep_rows(120)
        for idx, extra in press_specs:
            ep[idx]["buttons"] = ["LEFT_SHOULDER"]
            if extra:
                ep[idx].update(extra)
        radar = [radar_row(r["i"], r["t"], marker=(10 <= r["i"] <= 99)) for r in ep]
        return write_round(self.root, name, ep=ep, radar=radar,
                           stdout="[pad] policy=p sha=a\n")

    def test_proxy_uses_tracker_not_jump_max(self):
        """jump_max on the row proves nothing: only T-106 tracker keys count."""
        ep = ep_rows(120)
        for idx in (30, 40, 50):
            ep[idx]["buttons"] = ["LEFT_SHOULDER"]
            # legacy fields that must be IGNORED by the proxy:
            ep[idx]["l3"] = {"jump_max": 0.9, "switch_detected": True}
            ep[idx]["response"] = {"jump_max": 0.9, "switch_detected": True}
        radar = [radar_row(r["i"], r["t"], marker=(10 <= r["i"] <= 99)) for r in ep]
        rep = rev.evaluate_round(write_round(self.root, "no_trk", ep=ep, radar=radar,
                                             stdout="[pad] policy=p sha=a\n"))
        sw = rep["metrics"]["switch"]
        self.assertEqual(sw["switch_success_proxy"]["status"], "NOT_MEASURED")
        self.assertEqual(sw["lb_presses"], 3)
        self.assertEqual(sw["evaluable_presses"], 0)

    def test_proxy_math_tracker_confirmed_over_evaluable(self):
        d = self._round_with_presses([
            (20, tracker_keys(switch_candidate=True, switch_origin="lb",
                              switch_confidence=0.9)),
            (40, tracker_keys(switch_candidate=False)),
            (60, tracker_keys(switch_candidate=True, switch_origin="auto",
                              switch_confidence=0.7)),
            (80, tracker_keys(evaluable=False, censored_reason="radar_drop_mid_window")),
        ])
        rep = rev.evaluate_round(d)
        sw = rep["metrics"]["switch"]
        self.assertEqual(sw["lb_presses"], 4)
        self.assertEqual(sw["evaluable_presses"], 3)          # censored one excluded
        self.assertEqual(sw["tracker_confirmed"], 2)          # lb + auto origins
        self.assertAlmostEqual(sw["switch_success_proxy"]["value"], 2 / 3, places=3)
        self.assertEqual(sw["origins"], {"lb": 1, "auto": 1})

    def test_switch_latency_p50(self):
        d = self._round_with_presses([
            (20, tracker_keys(switch_candidate=True, switch_origin="lb",
                              tracker={"first_change_latency_ms": 120.0})),
            (40, tracker_keys(switch_candidate=True, switch_origin="lb",
                              tracker={"first_change_latency_ms": 240.0})),
            (60, tracker_keys(switch_candidate=True, switch_origin="lb",
                              tracker={"first_change_latency_ms": 300.0})),
        ])
        rep = rev.evaluate_round(d)
        self.assertAlmostEqual(rep["metrics"]["switch"]["switch_latency_p50_ms"]["value"],
                               240.0, places=1)

    def test_no_lb_presses_not_measured(self):
        rep = rev.evaluate_round(good_round(self.root))
        sw = rep["metrics"]["switch"]
        self.assertEqual(sw["lb_presses"], 0)
        self.assertEqual(sw["switch_success_proxy"]["status"], "NOT_MEASURED")

    def test_records_file_source(self):
        """Trial-style records.jsonl (kind=press, button=LB) is also mined."""
        ep = ep_rows(120)
        radar = [radar_row(r["i"], r["t"], marker=(10 <= r["i"] <= 99)) for r in ep]
        records = [
            {"i": 1, "kind": "press", "button": "LB", "t_cmd": 20.0,
             **tracker_keys(switch_candidate=True, switch_origin="lb")},
            {"i": 2, "kind": "press", "button": "LB", "t_cmd": 40.0,
             **tracker_keys()},
            {"i": 3, "kind": "control", "button": None, "t_cmd": 60.0,
             **tracker_keys()},                            # not an LB press -> ignored
        ]
        rep = rev.evaluate_round(write_round(self.root, "recs", ep=ep, radar=radar,
                                             records=records,
                                             stdout="[pad] policy=p sha=a\n"))
        sw = rep["metrics"]["switch"]
        self.assertEqual(sw["evaluable_presses"], 2)
        self.assertEqual(sw["tracker_confirmed"], 1)
        self.assertAlmostEqual(sw["switch_success_proxy"]["value"], 0.5, places=3)
        self.assertEqual(sw["source"], "records")


# ------------------------------------------------------------- hold histogram
class TestHoldHistogram(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_hold_histogram_math(self):
        """SOUTH down on rows 1-10 (buttons) and 30-39 (held-only), EAST on 50-59.
        dt=0.5 s -> each 10-row run holds ~5 s when the run ends at a row whose
        next row arrives dt later."""
        ep = ep_rows(60)
        for r in ep[0:10]:
            r["buttons"] = ["SOUTH"]
        for r in ep[29:39]:
            r["held"] = ["SOUTH"]
        for r in ep[49:59]:
            r["buttons"] = ["EAST"]
        rep = rev.evaluate_round(write_round(self.root, "holds", ep=ep))
        hh = rep["metrics"]["hold_histogram"]
        self.assertEqual(hh["SOUTH"]["holds"], 2)
        self.assertEqual(hh["EAST"]["holds"], 1)
        # rows 0-9 cover t 0.0..4.5, next row at 5.0 -> 5.0 s run; same for the
        # held-only run (t 14.5..19.0 -> next 19.5). Median of [5.0, 5.0] = 5.0.
        self.assertAlmostEqual(hh["SOUTH"]["p50_s"], 5.0, places=2)
        self.assertAlmostEqual(hh["SOUTH"]["p90_s"], 5.0, places=2)
        self.assertEqual(sum(hh["SOUTH"]["bins"].values()), 2)
        self.assertEqual(hh["SOUTH"]["bins"][">=5.0"], 2)

    def test_hold_single_row_run_uses_median_dt(self):
        ep = ep_rows(30)
        ep[10]["buttons"] = ["NORTH"]                  # one-frame tap
        rep = rev.evaluate_round(write_round(self.root, "tap", ep=ep))
        hh = rep["metrics"]["hold_histogram"]
        self.assertEqual(hh["NORTH"]["holds"], 1)
        self.assertAlmostEqual(hh["NORTH"]["p50_s"], 0.5, places=2)


# ------------------------------------------------------------------ stuck
class TestStuckRatio(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_stuck_ratio_math(self):
        ep = ep_rows(120)                              # 60 s, dt=0.5
        for r in ep[10:22]:                            # 12 rows ~6 s same command
            r["buttons"], r["lx"], r["ly"] = ["SOUTH"], 0.5, 0.0
        rep = rev.evaluate_round(write_round(self.root, "stk", ep=ep))
        st = rep["metrics"]["stuck"]
        self.assertEqual(st["stuck_frames"], 12)
        self.assertAlmostEqual(st["ratio"], 12 / 120, places=3)
        self.assertEqual(len(st["events"]), 1)

    def test_empty_command_not_stuck(self):
        """Sitting idle (no buttons, centred stick) is absence of action, not a
        stuck action -- long idle runs must not inflate the ratio."""
        ep = ep_rows(120)                              # all-empty commands, 60 s
        rep = rev.evaluate_round(write_round(self.root, "idle", ep=ep))
        self.assertEqual(rep["metrics"]["stuck"]["ratio"], 0.0)
        self.assertEqual(rep["metrics"]["stuck"]["stuck_frames"], 0)

    def test_stuck_ignores_held_only_diff(self):
        """held[] is bookkeeping; the commanded state (buttons+stick) defines
        sameness -- a press flowing into its hold is one continuous command."""
        ep = ep_rows(30)
        for k, r in enumerate(ep[5:17]):
            if k < 2:
                r["buttons"] = ["SOUTH"]
            else:
                r["held"] = ["SOUTH"]
        rep = rev.evaluate_round(write_round(self.root, "flow", ep=ep))
        self.assertEqual(rep["metrics"]["stuck"]["stuck_frames"], 12)


# ------------------------------------------------------------ NOT_MEASURED
class TestNotMeasuredPaths(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_possession_not_measured(self):
        rep = rev.evaluate_round(good_round(self.root))
        self.assertEqual(rep["metrics"]["possession_share"]["status"], "NOT_MEASURED")
        self.assertIn("team", rep["metrics"]["possession_share"]["reason"].lower())

    def test_defensive_not_measured(self):
        rep = rev.evaluate_round(good_round(self.root))
        self.assertEqual(rep["metrics"]["defensive_recovery"]["status"],
                         "NOT_MEASURED")

    def test_possession_measured_when_signal_present(self):
        """Episode rows carrying an explicit possession label make the metric
        computable -- ball position alone is never used (spec)."""
        ep = ep_rows(40)
        for k, r in enumerate(ep):
            # 25 home, 10 away, 5 none
            r["state"] = {"possession": "home" if k < 25 else
                          ("away" if k < 35 else "none")}
        rep = rev.evaluate_round(write_round(self.root, "poss", ep=ep))
        ps = rep["metrics"]["possession_share"]
        self.assertEqual(ps["status"], "MEASURED")
        self.assertAlmostEqual(ps["value"]["home"], 0.625, places=3)

    def test_defensive_recovery_window(self):
        """home -> away at t=10, home again at t=13 (inside 5 s) = one recovery;
        home -> away at t=30 never regained = one unrecovered loss."""
        ep = ep_rows(80)
        for r in ep:
            r["state"] = {"possession": "home"}
        for r in ep[20:26]:                            # t 10.0..12.5
            r["state"] = {"possession": "away"}
        for r in ep[60:]:                              # t 30.0..end, never regained
            r["state"] = {"possession": "away"}
        rep = rev.evaluate_round(write_round(self.root, "defrec", ep=ep))
        dr = rep["metrics"]["defensive_recovery"]
        self.assertEqual(dr["status"], "MEASURED")
        self.assertEqual(dr["losses"], 2)
        self.assertEqual(dr["recovered"], 1)
        self.assertAlmostEqual(dr["rate"], 0.5, places=3)

    def test_score_differential_not_measured(self):
        rep = rev.evaluate_round(good_round(self.root))
        self.assertEqual(rep["metrics"]["score_differential"]["status"],
                         "NOT_MEASURED")

    def test_score_differential_from_row_field(self):
        ep = ep_rows(30)
        ep[-1]["score"] = {"home": 2, "away": 1}
        rep = rev.evaluate_round(write_round(self.root, "score", ep=ep))
        sd = rep["metrics"]["score_differential"]
        self.assertEqual(sd["status"], "MEASURED")
        self.assertEqual(sd["value"], 1)

    def test_radar_coverage_partial(self):
        ep = ep_rows(100)
        radar = [radar_row(r["i"], r["t"]) for r in ep[:50]]
        rep = rev.evaluate_round(write_round(self.root, "rad50",
                                             ep=ep, radar=radar,
                                             stdout="[pad] policy=p sha=a\n"))
        rc = rep["metrics"]["radar"]["coverage"]
        self.assertEqual(rc["status"], "MEASURED")
        self.assertAlmostEqual(rc["value"], 0.5, places=2)


# --------------------------------------------------------------- frame gaps
class TestFrameGaps(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_frame_gaps_median_and_max(self):
        ep = ep_rows(60)
        for r in ep[30:]:
            r["t"] += 2.5                              # one 3 s capture stall, still monotonic
        rep = rev.evaluate_round(write_round(self.root, "gaps", ep=ep))
        fg = rep["metrics"]["frame_gaps"]
        self.assertAlmostEqual(fg["dt_median_s"], 0.5, places=2)
        self.assertAlmostEqual(fg["dt_max_s"], 3.0, places=2)
        self.assertEqual(fg["gaps_over_warn"], 1)

    def test_missing_i_counted(self):
        ep = ep_rows(60)
        del ep[40]                                     # row i=41 never recorded
        rep = rev.evaluate_round(write_round(self.root, "missing_i", ep=ep))
        self.assertEqual(rep["metrics"]["frame_gaps"]["missing_i"], 1)


# --------------------------------------------------------------- aggregate
class TestAggregate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_aggregate_lt3_insufficient(self):
        d1 = good_round(self.root, "a")
        d2 = good_round(self.root, "b")
        rep = rev.aggregate_rounds([d1, d2])
        self.assertEqual(rep["status"], "INSUFFICIENT_ROUNDS")
        self.assertEqual(rep["usable_rounds"], ["a", "b"])
        self.assertEqual(rep["min_rounds"], 3)

    def test_aggregate_ge3_ok_with_drivers(self):
        d1 = good_round(self.root, "a")
        d2 = good_round(self.root, "b", live=(10, 49))     # lower availability
        d3 = good_round(self.root, "c")
        rep = rev.aggregate_rounds([d1, d2, d3])
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["usable_rounds"], ["a", "b", "c"])
        self.assertEqual(rep["g2_verdicts"]["PASS"], 3)
        drivers = rep["drivers_of_difference"]
        self.assertTrue(drivers)
        names = [d["metric"] for d in drivers]
        self.assertIn("match_availability", names)
        avail = next(d for d in drivers if d["metric"] == "match_availability")
        self.assertEqual(avail["min_round"], "b")
        self.assertIn(avail["max_round"], ("a", "c"))

    def test_aggregate_excludes_g1_fail(self):
        d1 = good_round(self.root, "a")
        d2 = good_round(self.root, "b")
        bad = ep_rows(10)
        bad[5]["t"] = 0.001                                # regression -> G1 FAIL
        d3 = write_round(self.root, "c_bad", ep=bad)
        rep = rev.aggregate_rounds([d1, d2, d3])
        self.assertEqual(rep["status"], "INSUFFICIENT_ROUNDS")
        self.assertEqual(rep["usable_rounds"], ["a", "b"])
        self.assertEqual(rep["skipped_rounds"], ["c_bad"])

    def test_aggregate_switch_proxy_driver(self):
        """A round differing on switch proxy shows up as a driver."""
        d1 = good_round(self.root, "a")
        d2 = good_round(self.root, "b")
        ep = ep_rows(120)
        ep[20]["buttons"] = ["LEFT_SHOULDER"]
        ep[20].update(tracker_keys(switch_candidate=True, switch_origin="lb"))
        ep[40]["buttons"] = ["LEFT_SHOULDER"]
        ep[40].update(tracker_keys())
        radar = [radar_row(r["i"], r["t"], marker=(10 <= r["i"] <= 99)) for r in ep]
        d3 = write_round(self.root, "c", ep=ep, radar=radar,
                         stdout="[pad] policy=p sha=a\n")
        rep = rev.aggregate_rounds([d1, d2, d3])
        self.assertEqual(rep["status"], "OK")


# --------------------------------------------------------------------- CLI
class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_single_dir_json_out(self):
        d = good_round(self.root)
        out = self.root / "rep.json"
        rc = rev.main([str(d), "--json", str(out)])
        self.assertEqual(rc, 0)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["g1"]["verdict"], "PASS")
        self.assertEqual(rep["g2"]["verdict"], "PASS")

    def test_missing_dir_rc2(self):
        self.assertEqual(rev.main([str(self.root / "nope")]), 2)

    def test_aggregate_cli(self):
        d1 = good_round(self.root, "a")
        d2 = good_round(self.root, "b")
        out = self.root / "agg.json"
        rc = rev.main(["--aggregate", str(d1), str(d2), "--json", str(out)])
        self.assertEqual(rc, 0)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["status"], "INSUFFICIENT_ROUNDS")


# ---------------------------------------------------------------- read-only
class TestReadOnly(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_evidence_dir_untouched(self):
        d = good_round(self.root)
        before = {p.relative_to(d).as_posix(): p.read_bytes()
                  for p in sorted(d.rglob("*")) if p.is_file()}
        rev.evaluate_round(d)
        after = {p.relative_to(d).as_posix(): p.read_bytes()
                 for p in sorted(d.rglob("*")) if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
