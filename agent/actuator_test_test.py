"""Unit tests for agent/actuator_test.py (job fcp0). Stdlib unittest only — the module's
analysis core is pure stdlib so these run without Windows/cv2/vgamepad:

    .venv/Scripts/python.exe -m unittest agent.actuator_test_test -v   (from repo root)
    .venv/Scripts/python.exe agent/actuator_test_test.py               (or directly)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import actuator_test as at
except ImportError:  # direct run from agent/
    import actuator_test as at


def marker_blob(x, y):
    return {"cls": "marker", "x": x, "y": y, "area": 20, "r": 230, "g": 170, "b": 0}


def sample(t, mx=None, my=None, ball=True, ok=True):
    """One radar sample dict in the shape the harness stores."""
    return {"t": t, "ok": ok,
            "marker": ({"x": mx, "y": my} if mx is not None else None),
            "ball": ({"x": 0.5, "y": 0.5} if ball else None),
            "own": []}


def dsample(t, mx=0.5, my=0.5, bx=0.3, by=0.5, side="left", ok=True,
            has_ball=True, has_marker=True, has_own=True):
    """Defense-gate sample: own blobs pinned near `side` goal (the keeper),
    ball at (bx,by), marker at (mx,my)."""
    own = [{"x": 0.03, "y": 0.5}, {"x": 0.06, "y": 0.55}] if side == "left" \
        else [{"x": 0.97, "y": 0.5}, {"x": 0.94, "y": 0.55}]
    return {"t": t, "ok": ok,
            "marker": ({"x": mx, "y": my} if has_marker else None),
            "ball": ({"x": bx, "y": by} if has_ball else None),
            "own": own if has_own else []}


def dwindow(t_now, n=8, **kw):
    """n samples spread across the defense-context window ending at t_now."""
    return [dsample(t_now - 0.7 + k * 0.1, **kw) for k in range(n)]


class TestPickMarker(unittest.TestCase):
    def test_picks_nearest_ball(self):
        blobs = [marker_blob(0.1, 0.1), marker_blob(0.9, 0.9), {"cls": "own", "x": 0.5, "y": 0.5}]
        m = at.pick_marker(blobs, ball={"x": 0.85, "y": 0.85})
        self.assertEqual((m["x"], m["y"]), (0.9, 0.9))

    def test_no_marker_none(self):
        self.assertIsNone(at.pick_marker([{"cls": "own", "x": 0.5, "y": 0.5}]))
        self.assertIsNone(at.pick_marker([], ball={"x": 0.5, "y": 0.5}))
        self.assertIsNone(at.pick_marker(None))

    def test_no_ball_takes_first(self):
        m = at.pick_marker([marker_blob(0.3, 0.4), marker_blob(0.9, 0.9)], ball=None)
        self.assertEqual((m["x"], m["y"]), (0.3, 0.4))


class TestWindowMedian(unittest.TestCase):
    def test_median_of_window(self):
        samples = [sample(0.0, 0.50, 0.50), sample(0.1, 0.52, 0.50), sample(0.2, 0.48, 0.50)]
        med = at.window_median(samples, 1.2, (-1.3, -0.3))  # covers t in [-0.1, 0.9]
        self.assertIsNotNone(med)
        self.assertAlmostEqual(med["x"], 0.50, places=4)

    def test_empty_window_none(self):
        med = at.window_median([sample(0.0, 0.5, 0.5)], 10.0, (-1.3, -0.3))
        self.assertIsNone(med)

    def test_marker_less_samples_ignored(self):
        """Marker-less samples are filtered out; median counts marked ones only.
        D-38: Fail-Closed n>=min_n(3) -- median-of-1/2 is rejected as unreliable."""
        # 3 marked + 2 marker-less -> median comes only from the marked ones
        samples = [sample(0.0, None),
                   sample(0.05, 0.4, 0.4),
                   sample(0.10, None),
                   sample(0.15, 0.4, 0.4),
                   sample(0.20, 0.4, 0.4)]
        med = at.window_median(samples, 1.0, (-1.3, -0.3))
        self.assertIsNotNone(med)
        assert med is not None  # pyright narrow
        self.assertEqual((med["x"], med["y"]), (0.4, 0.4))
        self.assertEqual(med["n"], 3)

        # 1 marked + 1 marker-less -> below min_n -> None (Fail-Closed, D-38)
        samples_small = [sample(0.0, None), sample(0.05, 0.4, 0.4)]
        self.assertIsNone(at.window_median(samples_small, 1.0, (-1.3, -0.3)))


class TestL3Evaluate(unittest.TestCase):
    def _samples(self, before_xy, after_xy, t_cmd=10.0, n=20):
        """Synthetic track: marker sits at before_xy until t_cmd, then jumps to after_xy."""
        out = []
        for k in range(n):
            t = t_cmd - 1.5 + k * (4.0 / (n - 1))  # -1.5 .. +2.5 around t_cmd
            xy = before_xy if t < t_cmd else after_xy
            out.append(sample(t, xy[0], xy[1]))
        return out

    def test_clear_switch_responds(self):
        l3 = at.l3_evaluate(self._samples((0.2, 0.5), (0.8, 0.5)), t_cmd=10.0)
        self.assertTrue(l3["responded"])
        self.assertGreater(l3["jump"], at.JUMP_THRESH)

    def test_small_drift_no_response(self):
        l3 = at.l3_evaluate(self._samples((0.4, 0.5), (0.45, 0.52)), t_cmd=10.0)
        self.assertFalse(l3["responded"])

    def test_single_flicker_ignored(self):
        """One displaced sample inside the after window must not pass the median."""
        s = self._samples((0.3, 0.5), (0.32, 0.5))
        s[14]["marker"] = {"x": 0.95, "y": 0.9}  # one flicker far away
        l3 = at.l3_evaluate(s, t_cmd=10.0)
        self.assertFalse(l3["responded"])

    def test_missing_marker_unevaluable(self):
        s = [sample(t, None) for t in (8.7, 9.0, 10.7, 11.0, 12.0)]
        l3 = at.l3_evaluate(s, t_cmd=10.0)
        self.assertIsNone(l3["responded"])
        self.assertEqual(l3["evaluable"], False)


class TestDefenseContext(unittest.TestCase):
    """The --condition defense gate (T1-r2): press only when the ball sits on
    our own half AND the cursor is off the ball (dist > 0.15), so a real switch
    must teleport the marker (audit: on-ball cursor shows nothing even if LB
    works -- the game auto-switch already owns the ball-nearest defender)."""

    def test_defense_ok_when_ball_own_half_and_cursor_off_ball(self):
        ctx = at.defense_context(dwindow(10.0, mx=0.8, bx=0.3), t_now=10.0)
        self.assertTrue(ctx["ok"])
        self.assertEqual(ctx["phase"], "DEFENSE")
        self.assertEqual(ctx["goal_side"], "left")
        self.assertEqual(ctx["reason"], "ok")
        self.assertAlmostEqual(ctx["dist_marker_ball"], 0.5, places=2)
        self.assertGreater(ctx["n"], 0)

    def test_attack_half_refused(self):
        ctx = at.defense_context(dwindow(10.0, mx=0.8, bx=0.7), t_now=10.0)
        self.assertFalse(ctx["ok"])
        self.assertEqual(ctx["phase"], "ATTACK")
        self.assertEqual(ctx["reason"], "attack_phase")

    def test_marker_on_ball_refused(self):
        # cursor already on the ball: a switch shows no teleport -> no evidence
        ctx = at.defense_context(dwindow(10.0, mx=0.32, bx=0.30), t_now=10.0)
        self.assertFalse(ctx["ok"])
        self.assertEqual(ctx["phase"], "DEFENSE")
        self.assertEqual(ctx["reason"], "marker_on_ball")
        self.assertLessEqual(ctx["dist_marker_ball"], at.DEF_MIN_DIST)

    def test_right_goal_ball_on_right_half_is_defense(self):
        ctx = at.defense_context(dwindow(10.0, mx=0.2, bx=0.7, side="right"),
                                 t_now=10.0)
        self.assertTrue(ctx["ok"])
        self.assertEqual(ctx["goal_side"], "right")
        self.assertEqual(ctx["phase"], "DEFENSE")

    def test_no_valid_radar(self):
        self.assertEqual(at.defense_context([], t_now=10.0)["reason"],
                         "no_valid_radar")
        self.assertEqual(at.defense_context(
            [dsample(9.9, ok=False) for _ in range(5)], t_now=10.0)["reason"],
            "no_valid_radar")
        self.assertEqual(at.defense_context(
            dwindow(10.0, has_ball=False), t_now=10.0)["reason"],
            "no_valid_radar")
        self.assertEqual(at.defense_context(
            dwindow(10.0, has_own=False), t_now=10.0)["reason"],
            "no_valid_radar")
        self.assertEqual(at.defense_context(
            dwindow(10.0, has_marker=False), t_now=10.0)["reason"],
            "no_valid_radar")

    def test_stale_samples_outside_window_ignored(self):
        # a perfect defense context 5 s ago must not license a press now
        old = dwindow(5.0, mx=0.8, bx=0.3)
        ctx = at.defense_context(old, t_now=20.0)
        self.assertFalse(ctx["ok"])
        self.assertEqual(ctx["reason"], "no_valid_radar")

    def test_ball_flicker_median_stays_defense(self):
        """One ball sample flicked to the attack half must not flip the phase
        (audit caveat: pick_ball locks pitch-mark artifacts -- median-of-window
        shrugs off a single bad candidate)."""
        s = dwindow(10.0, mx=0.8, bx=0.3)
        s[3]["ball"] = {"x": 0.95, "y": 0.9}
        ctx = at.defense_context(s, t_now=10.0)
        self.assertEqual(ctx["phase"], "DEFENSE")
        self.assertTrue(ctx["ok"])


class TestTrialContaminated(unittest.TestCase):
    """A key event in [t_cmd-1s, t_cmd+3s] marks the trial contaminated
    (excluded from rates, still reported)."""

    def test_key_inside_window(self):
        self.assertTrue(at.trial_contaminated([{"t": 10.5, "vk": 65}], 10.0))
        self.assertTrue(at.trial_contaminated([{"t": 9.5, "vk": 65}], 10.0))

    def test_boundaries_inclusive(self):
        self.assertTrue(at.trial_contaminated([{"t": 9.0, "vk": 1}], 10.0))   # t_cmd-1
        self.assertTrue(at.trial_contaminated([{"t": 13.0, "vk": 1}], 10.0))  # t_cmd+3

    def test_outside_window_clean(self):
        ev = [{"t": 8.9, "vk": 65}, {"t": 13.1, "vk": 66}]
        self.assertFalse(at.trial_contaminated(ev, 10.0))

    def test_empty_and_none(self):
        self.assertFalse(at.trial_contaminated([], 10.0))
        self.assertFalse(at.trial_contaminated(None, 10.0))

    def test_one_bad_among_many(self):
        ev = [{"t": 1.0, "vk": 1}, {"t": 11.0, "vk": 32}, {"t": 50.0, "vk": 9}]
        self.assertTrue(at.trial_contaminated(ev, 10.0))


class TestKbMonitor(unittest.TestCase):
    def test_events_written_to_kb_log_jsonl(self):
        """start()/_run()/stop() seam: logged rows land in kb_log.jsonl as
        {t, wall, vk} lines. _poll_once is stubbed so no Win32 is needed."""
        import json
        import tempfile
        import time
        with tempfile.TemporaryDirectory() as td:
            mon = at.KbMonitor(Path(td) / "kb_log.jsonl", t0=0.0)
            mon._poll_once = lambda: mon.events.append(
                {"t": 1.25, "wall": "00:00:01", "vk": 65})
            mon.start()
            time.sleep(0.15)
            mon.stop()
            rows = [json.loads(l) for l in
                    (Path(td) / "kb_log.jsonl")
                    .read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertTrue(rows)
            self.assertTrue(all({"t", "wall", "vk"} <= set(r) for r in rows))
            self.assertIn({"t": 1.25, "wall": "00:00:01", "vk": 65}, rows)


class TestSchedule(unittest.TestCase):
    def test_counts_and_interleave(self):
        sch = at.build_schedule(holds=(200, 300, 500), reps=10, n_controls=15)
        presses = [s for s in sch if s["kind"] == "press"]
        controls = [s for s in sch if s["kind"] == "control"]
        self.assertEqual(len(presses), 30)
        self.assertEqual(len(controls), 15)
        for h in (200, 300, 500):
            self.assertEqual(sum(1 for p in presses if p["hold_ms"] == h), 10)
        # controls are interleaved (not a tail block): first 6 trials contain a control
        self.assertIn("control", [s["kind"] for s in sch[:6]])

    def test_deterministic(self):
        self.assertEqual(at.build_schedule(), at.build_schedule())


class TestScheduleAlt(unittest.TestCase):
    """--alt-button RB (T1-r2): extra press trials on the second shoulder
    button, same L3 eval, interleaved so they see the same match phases."""

    def test_alt_trials_interleaved_and_tagged(self):
        sch = at.build_schedule(holds=(200, 300, 500), reps=10, n_controls=15,
                                alt_button="RB", alt_reps=5)
        presses = [s for s in sch if s["kind"] == "press"]
        lb = [s for s in presses if s.get("button") == "LB"]
        rb = [s for s in presses if s.get("button") == "RB"]
        self.assertEqual(len(lb), 30)
        self.assertEqual(len(rb), 5)
        self.assertEqual(len([s for s in sch if s["kind"] == "control"]), 15)
        self.assertTrue(all(s.get("button") for s in presses))
        # default alt hold = middle of --holds (sorted)
        self.assertTrue(all(s["hold_ms"] == 300 for s in rb))
        # spread across the run, not appended as a tail block
        first_rb = next(i for i, s in enumerate(sch) if s.get("button") == "RB")
        self.assertLess(first_rb, 15)

    def test_alt_hold_override(self):
        sch = at.build_schedule(alt_button="RB", alt_reps=3, alt_hold=450)
        self.assertTrue(all(s["hold_ms"] == 450
                            for s in sch if s.get("button") == "RB"))

    def test_deterministic_with_alt(self):
        self.assertEqual(at.build_schedule(alt_button="RB", alt_reps=5),
                         at.build_schedule(alt_button="RB", alt_reps=5))

    def test_presses_default_lb(self):
        sch = at.build_schedule()
        self.assertTrue(all(s.get("button") == "LB"
                            for s in sch if s["kind"] == "press"))


class TestBotProcesses(unittest.TestCase):
    ROWS = [
        {"ProcessId": 100, "CommandLine": "python -u agent\\play_bc_pad.py --policy x.pt"},
        {"ProcessId": 200, "CommandLine": "python -m agent.auto_train --poll 600"},
        {"ProcessId": 300, "CommandLine": "powershell Get-CimInstance Win32_Process auto_train"},  # the probe itself
        {"ProcessId": 400, "CommandLine": "python agent\\actuator_test.py"},                       # self
        {"ProcessId": 500, "CommandLine": "C:\\git\\bash.exe -c ls"},
    ]

    def test_flags_bot_loops(self):
        hits = at._bot_processes(self.ROWS, self_pid=400)
        pids = {h["ProcessId"] for h in hits}
        self.assertIn(100, pids)
        self.assertIn(200, pids)

    def test_ignores_self_and_probe(self):
        hits = at._bot_processes(self.ROWS, self_pid=400)
        pids = {h["ProcessId"] for h in hits}
        self.assertNotIn(400, pids)   # own pid
        self.assertNotIn(300, pids)   # the probe cmdline mentioning a pattern
        self.assertNotIn(500, pids)


class TestSummarize(unittest.TestCase):
    def _rec(self, kind="press", hold=200, l2=True, responded=True, jump=0.5):
        return {"kind": kind, "hold_ms": hold,
                "l1_command_issued": True,
                "l2_vigem_submitted": (l2 if kind == "press" else None),
                "l3": {"responded": responded, "evaluable": responded is not None,
                       "jump": jump}}

    def test_all_pass(self):
        recs = [self._rec(hold=h) for h in (200, 300, 500)] * 10
        recs += [self._rec(kind="control", hold=None, responded=False, jump=0.02) for _ in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "PASS")
        self.assertEqual(s["response_rate"], 1.0)
        self.assertEqual(s["control_rate"], 0.0)
        self.assertEqual(s["best_hold_ms"], 200)

    def test_l2_failure_fails_layer2(self):
        recs = [self._rec(l2=False, responded=None, jump=None) for _ in range(30)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "FAIL_L2")
        self.assertEqual(s["layer_broken"], "L2")

    def test_background_equal_fails_l3(self):
        """Press response ~= control rate -> game not responding (layer 3)."""
        recs = [self._rec(responded=(k % 5 == 0)) for k in range(30)]
        recs += [self._rec(kind="control", hold=None, responded=(k % 5 == 0), jump=0.4)
                 for k in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "FAIL_L3")
        self.assertEqual(s["layer_broken"], "L3")

    def test_partial(self):
        recs = [self._rec(responded=(k % 3 == 0)) for k in range(30)]  # ~33%
        recs += [self._rec(kind="control", hold=None, responded=False, jump=0.01)
                 for _ in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["verdict"], "PARTIAL")

    def test_unevaluable_excluded(self):
        recs = [self._rec(responded=True) for _ in range(25)]
        recs += [self._rec(responded=None, jump=None) for _ in range(5)]
        s = at.summarize(recs)
        self.assertEqual(s["evaluable_press"], 25)
        self.assertEqual(s["verdict"], "PASS")

    def test_per_hold_table(self):
        recs = [self._rec(hold=200, responded=False, jump=0.01) for _ in range(10)]
        recs += [self._rec(hold=300, responded=True) for _ in range(10)]
        recs += [self._rec(hold=500, responded=True) for _ in range(10)]
        s = at.summarize(recs)
        self.assertEqual(s["per_hold"]["200"]["rate"], 0.0)
        self.assertEqual(s["per_hold"]["500"]["rate"], 1.0)


class TestSummarizeR2(unittest.TestCase):
    """T1-r2 separation: skipped trials never enter the rates, contaminated
    trials are excluded but counted, RB probes get their own rate."""

    def _rec(self, kind="press", button="LB", hold=200, l2=True, responded=True,
             jump=0.5, contaminated=None, skipped=False):
        rec = {"kind": kind, "hold_ms": hold, "button": button,
               "l1_command_issued": kind == "press",
               "l2_vigem_submitted": (l2 if kind == "press" else None),
               "l3": (None if skipped else
                      {"responded": responded,
                       "evaluable": responded is not None, "jump": jump})}
        if contaminated is not None:
            rec["contaminated"] = contaminated
        if skipped:
            rec["skipped"] = True
            rec["skip_reason"] = "condition_timeout:attack_phase"
        return rec

    def test_contaminated_press_excluded_from_rate(self):
        recs = [self._rec(responded=True) for _ in range(25)]
        recs += [self._rec(responded=True, contaminated=True) for _ in range(5)]
        s = at.summarize(recs)
        self.assertEqual(s["evaluable_press"], 25)
        self.assertEqual(s["response_rate"], 1.0)
        self.assertEqual(s["contaminated_trials"], 5)
        self.assertEqual(s["contaminated_responded"], 5)

    def test_contaminated_control_excluded(self):
        recs = [self._rec(responded=True) for _ in range(30)]
        recs += [self._rec(kind="control", button=None, hold=None,
                           responded=False, jump=0.01) for _ in range(14)]
        recs += [self._rec(kind="control", button=None, hold=None,
                           responded=True, jump=0.4, contaminated=True)]
        s = at.summarize(recs)
        self.assertEqual(s["evaluable_control"], 14)
        self.assertEqual(s["control_rate"], 0.0)
        self.assertEqual(s["contaminated_trials"], 1)

    def test_skipped_press_not_counted(self):
        recs = [self._rec(responded=True) for _ in range(28)]
        recs += [self._rec(skipped=True) for _ in range(2)]
        s = at.summarize(recs)
        self.assertEqual(s["press_trials"], 28)
        self.assertEqual(s["skipped_trials"], 2)
        self.assertEqual(s["skip_reasons"],
                         {"condition_timeout:attack_phase": 2})
        self.assertEqual(s["verdict"], "PASS")

    def test_alt_button_separated(self):
        recs = [self._rec(responded=False, jump=0.01) for _ in range(30)]
        recs += [self._rec(button="RB", hold=300, responded=True, jump=0.4)
                 for _ in range(5)]
        recs += [self._rec(kind="control", button=None, hold=None,
                           responded=False, jump=0.01) for _ in range(15)]
        s = at.summarize(recs)
        self.assertEqual(s["press_trials"], 30)          # LB only
        self.assertEqual(s["alt_trials"], 5)
        self.assertEqual(s["alt_button"], "RB")
        self.assertEqual(s["alt_evaluable"], 5)
        self.assertEqual(s["alt_responded"], 5)
        self.assertEqual(s["alt_rate"], 1.0)
        # verdict is driven by LB vs control, never by the alt probe
        self.assertEqual(s["verdict"], "FAIL_L3")
        self.assertEqual(s["alt_note"], "alt_above_press")

    def test_alt_matches_background_note(self):
        recs = [self._rec(responded=False, jump=0.01) for _ in range(30)]
        recs += [self._rec(button="RB", responded=False, jump=0.01)
                 for _ in range(5)]
        recs += [self._rec(kind="control", button=None, hold=None,
                           responded=(k == 0), jump=0.4) for k in range(10)]
        s = at.summarize(recs)
        # ctrl 1/10=0.1, alt 0/5=0.0 -> alt within background band -> nghi (e)
        self.assertEqual(s["control_rate"], 0.1)
        self.assertEqual(s["alt_note"], "alt_matches_background")

    def test_alt_contaminated_excluded(self):
        recs = [self._rec(responded=True) for _ in range(30)]
        recs += [self._rec(button="RB", responded=True) for _ in range(3)]
        recs += [self._rec(button="RB", responded=False, jump=0.01,
                           contaminated=True) for _ in range(2)]
        s = at.summarize(recs)
        self.assertEqual(s["alt_evaluable"], 3)
        self.assertEqual(s["alt_rate"], 1.0)
        self.assertEqual(s["contaminated_trials"], 2)


class TestReportIO(unittest.TestCase):
    def test_writes_json_and_md(self):
        import json
        import tempfile
        recs = [{"kind": "press", "hold_ms": 200, "l1_command_issued": True,
                 "l2_vigem_submitted": True, "l3": {"responded": True, "evaluable": True, "jump": 0.5}}]
        with tempfile.TemporaryDirectory() as td:
            pj, pm = at.write_report(Path(td), {"note": "t"}, recs, at.summarize(recs))
            self.assertTrue(pj.exists() and pm.exists())
            data = json.loads(pj.read_text(encoding="utf-8"))
            self.assertEqual(len(data["records"]), 1)
            self.assertIn("verdict", data["summary"])
            self.assertIn("200", pm.read_text(encoding="utf-8"))

    def test_report_shows_button_context_flags(self):
        """G-T1r2: report.md separates buttons + shows defense_context,
        contamination and skip state per record."""
        import json
        import tempfile
        recs = [{"i": 1, "kind": "press", "button": "LB", "hold_ms": 200,
                 "l1_command_issued": True, "l2_vigem_submitted": True,
                 "defense_context": {"ok": True, "phase": "DEFENSE",
                                     "dist_marker_ball": 0.42, "reason": "ok"},
                 "contaminated": False,
                 "l3": {"responded": True, "evaluable": True, "jump": 0.5}},
                {"i": 2, "kind": "press", "button": "RB", "hold_ms": 300,
                 "l1_command_issued": True, "l2_vigem_submitted": True,
                 "contaminated": True,
                 "l3": {"responded": False, "evaluable": True, "jump": 0.01}},
                {"i": 3, "kind": "press", "button": "LB", "hold_ms": 200,
                 "skipped": True, "t_cmd": None,
                 "skip_reason": "condition_timeout:attack_phase", "l3": None}]
        with tempfile.TemporaryDirectory() as td:
            pj, pm = at.write_report(Path(td), {"condition": "defense",
                                               "alt_button": "RB"},
                                     recs, at.summarize(recs))
            md = pm.read_text(encoding="utf-8")
            self.assertIn("RB", md)
            self.assertIn("contaminated", md)
            self.assertIn("condition_timeout", md)
            self.assertIn("DEFENSE", md)
            data = json.loads(pj.read_text(encoding="utf-8"))
            self.assertIn("alt_rate", data["summary"])
            self.assertIn("skipped_trials", data["summary"])
            self.assertIn("contaminated_trials", data["summary"])


class TestFactorialSchedule(unittest.TestCase):
    """T1-r6 (D-44): 2x2 factorial {gate-recheck x hold} + control arm.
    A={decide-gate,hold0} B={recheck@keydown,hold0} C={decide-gate,hold1}
    D={recheck@keydown,hold1}; 10/arm + 5 controls, seeded interleave."""

    def test_arm_counts_and_total(self):
        sch = at.build_factorial_schedule(seed=104)
        self.assertEqual(len(sch), 45)
        arms = {}
        for s in sch:
            arms[s["arm"]] = arms.get(s["arm"], 0) + 1
        self.assertEqual(arms, {"A": 10, "B": 10, "C": 10, "D": 10, "CONTROL": 5})

    def test_arm_factor_mapping(self):
        want = {"A": (200, False), "B": (200, True),
                "C": (400, False), "D": (400, True)}
        for s in at.build_factorial_schedule(seed=104):
            if s["kind"] == "press":
                h, rc = want[s["arm"]]
                self.assertEqual(s["hold_ms"], h)
                self.assertEqual(s["recheck"], rc)
                self.assertEqual(s["button"], "LB")
            else:
                self.assertEqual(s["kind"], "control")
                self.assertIsNone(s["hold_ms"])

    def test_interleaved_no_blocked_subsequences(self):
        sch = at.build_factorial_schedule(seed=104)
        run, prev = 0, None
        for s in sch:
            run = run + 1 if s["arm"] == prev else 1
            prev = s["arm"]
            self.assertLessEqual(run, 2, "contiguous same-arm block")
        self.assertFalse(any(a["arm"] == "CONTROL" == b["arm"]
                             for a, b in zip(sch, sch[1:])),
                         "adjacent controls")
        self.assertIn("CONTROL", [s["arm"] for s in sch[:9]])

    def test_seeded_determinism(self):
        self.assertEqual(at.build_factorial_schedule(seed=7),
                         at.build_factorial_schedule(seed=7))
        self.assertNotEqual(
            [s["arm"] for s in at.build_factorial_schedule(seed=1)],
            [s["arm"] for s in at.build_factorial_schedule(seed=2)])


class TestRecheckArm(unittest.TestCase):
    """Recheck gate at t_keydown (arms B/D): a failed re-evaluation vetoes the
    press with the same fail-closed reason family as the decide-time gate."""

    def test_recheck_skip_reason_failclosed(self):
        self.assertEqual(
            at.recheck_skip_reason({"ok": False, "reason": "ball_static"}),
            "condition_timeout:ball_static")
        self.assertEqual(
            at.recheck_skip_reason({"ok": False, "reason": "no_ball_motion_data"}),
            "condition_timeout:no_ball_motion_data")
        self.assertIsNone(at.recheck_skip_reason({"ok": True, "reason": "ok"}))
        self.assertIsNone(at.recheck_skip_reason(None))

    def test_gate_changed(self):
        d = {"ok": True, "phase": "DEFENSE", "reason": "ok"}
        self.assertFalse(at.gate_changed(d, dict(d)))
        self.assertTrue(at.gate_changed(
            d, {"ok": False, "phase": "DEFENSE", "reason": "ball_static"}))
        self.assertTrue(at.gate_changed(d, {"ok": True, "phase": "ATTACK",
                                            "reason": "attack_phase"}))
        self.assertIsNone(at.gate_changed(d, None))
        self.assertIsNone(at.gate_changed(None, d))


class TestYMotionGate(unittest.TestCase):
    """Audit #2: ball motion measured on x alone rejects a purely vertical
    byline cross — ball counts as moving when EITHER axis range >= thresh."""

    def _moving_window(self, t_now=10.0, dx=0.0, dy=0.0, n=8, **kw):
        return [dsample(t_now - 0.7 + k * 0.1, bx=0.30 + dx * k,
                        by=0.40 + dy * k, **kw) for k in range(n)]

    def test_y_only_motion_accepted(self):
        s = self._moving_window(dy=0.02)   # y p90-p10 ~0.12 >= 0.05, x flat
        ctx = at.defense_context(s, t_now=10.0, ball_zone_x_max=0.35,
                                 min_ball_velocity=0.05)
        self.assertLess(ctx["ball_x_range"], 0.05)
        self.assertGreaterEqual(ctx["ball_y_range"], 0.05)
        self.assertTrue(ctx["ok"], ctx["reason"])

    def test_both_axes_static_still_fail_closed(self):
        s = self._moving_window()          # x and y both flat
        ctx = at.defense_context(s, t_now=10.0, ball_zone_x_max=0.35,
                                 min_ball_velocity=0.05)
        self.assertFalse(ctx["ok"])
        self.assertEqual(ctx["reason"], "ball_static")

    def test_sparse_motion_window_still_fail_closed(self):
        # D-37 unchanged: <5 valid samples -> no measurement -> FAIL
        s = self._moving_window(n=3)
        ctx = at.defense_context(s, t_now=10.0, min_ball_velocity=0.05)
        self.assertFalse(ctx["ok"])
        self.assertEqual(ctx["reason"], "no_ball_motion_data")


class TestAfter3Fallback(unittest.TestCase):
    """Audit #6: ~2.5-3.5 s window rescues trials whose +1/+2 s marker
    windows are too sparse (min_n=3 floor preserved)."""

    def test_after3_rescues_sparse_after_windows(self):
        samples = [sample(8.8 + k * 0.2, 0.2, 0.5) for k in range(5)]   # before
        samples += [sample(12.6 + k * 0.2, 0.8, 0.5) for k in range(5)]  # after3
        l3 = at.l3_evaluate(samples, 10.0)
        self.assertTrue(l3["evaluable"])
        self.assertIsNone(l3["jump1"])
        self.assertIsNotNone(l3["jump3"])
        self.assertTrue(l3["responded"])
        self.assertTrue(l3["switch_detected"])
        self.assertEqual(l3["reason"], "ok")

    def test_after3_not_used_when_earlier_windows_dense(self):
        """A late-window jump must not fire while after1/after2 carry data —
        after3 is a sparsity fallback, not a third response vote."""
        s = TestL3Evaluate()._samples((0.2, 0.5), (0.22, 0.5))
        s += [sample(12.6 + k * 0.2, 0.9, 0.5) for k in range(5)]  # far jump at +3s
        l3 = at.l3_evaluate(s, 10.0)
        self.assertIsNotNone(l3["jump3"])
        self.assertFalse(l3["responded"])   # judged on after1/after2 only

    def test_non_evaluable_reason_populated(self):
        s = [sample(8.7, 0.2, 0.5), sample(9.0, 0.2, 0.5)]  # <min_n before
        l3 = at.l3_evaluate(s, 10.0)
        self.assertFalse(l3["evaluable"])
        self.assertIsNone(l3["responded"])
        self.assertEqual(l3["reason"], "marker_before_sparse")


class TestT1R6Instrumentation(unittest.TestCase):
    """D-44 record schema: timings, gate snapshots, kinematics, response."""

    def test_new_record_has_all_d44_keys(self):
        rec = at.new_record(1, {"kind": "press", "arm": "B", "hold_ms": 200,
                                "recheck": True, "button": "LB"})
        for k in ("t_decide", "t_gate", "t_keydown", "t_keyup",
                  "t_frame_capture", "t_response_first", "gate_at_decide",
                  "gate_at_keydown", "gate_changed", "hold_ms", "reason",
                  "response", "arm", "t_cmd", "l3"):
            self.assertIn(k, rec)
        self.assertEqual((rec["arm"], rec["hold_ms"], rec["recheck"]),
                         ("B", 200, True))

    def test_ball_kinematics_keys_and_velocity(self):
        s = [dsample(9.3 + k * 0.1, bx=0.30 + 0.01 * k, by=0.5)
             for k in range(8)]
        kin = at.ball_kinematics(s, t_now=10.0)
        for k in ("bx", "by", "vx", "vy", "speed", "zone", "conf", "n"):
            self.assertIn(k, kin)
        self.assertGreater(kin["vx"], 0.0)          # +x drift ~0.1 frac/s
        self.assertAlmostEqual(kin["vy"], 0.0, places=3)
        self.assertAlmostEqual(kin["conf"], 1.0, places=2)
        self.assertAlmostEqual(kin["zone"], kin["bx"], places=3)  # left goal

    def test_finalize_populates_response_and_reason(self):
        samples = [sample(8.8 + k * 0.2, 0.2, 0.5) for k in range(5)]
        samples += [sample(10.7 + k * 0.1, 0.8, 0.5) for k in range(6)]
        rec = at.new_record(1, {"kind": "press", "arm": "A", "hold_ms": 200})
        rec["l3"] = at.l3_evaluate(samples, 10.0)
        at.finalize_trial(rec)
        resp = rec["response"]
        for k in ("jump_max", "jump_time_ms", "switch_detected",
                  "switch_latency_ms", "actor_before", "actor_after",
                  "track_conf"):
            self.assertIn(k, resp)
        self.assertTrue(resp["switch_detected"])
        self.assertIsNotNone(resp["switch_latency_ms"])
        self.assertIsNotNone(rec["t_response_first"])
        self.assertEqual(rec["reason"], "ok")
        import json
        json.dumps(rec)   # the full record must stay JSONL-serializable

    def test_finalize_skipped_keeps_reason(self):
        rec = at.new_record(1, {"kind": "press", "arm": "B", "hold_ms": 200,
                                "recheck": True})
        rec["skipped"] = True
        rec["skip_reason"] = "condition_timeout:ball_static"
        at.finalize_trial(rec)
        self.assertEqual(rec["reason"], "condition_timeout:ball_static")
        self.assertTrue(all(v is None for v in rec["response"].values()))

    def test_finalize_non_evaluable_reason(self):
        rec = at.new_record(1, {"kind": "control", "arm": "CONTROL",
                                "hold_ms": None})
        rec["l3"] = at.l3_evaluate([sample(8.7, 0.2, 0.5)], 10.0)
        at.finalize_trial(rec)
        self.assertEqual(rec["reason"], "marker_before_sparse")
        self.assertIsNone(rec["response"]["switch_detected"])


class TestSummarizeR6(unittest.TestCase):
    """D-44 summary: response_rate, evaluable_rate, switch_latency p50/p90,
    false_switch_rate and the per-arm breakdown (A|B|C|D|CONTROL)."""

    def _rec(self, arm="A", kind="press", responded=True, lat=200.0,
             evaluable=True, skipped=False, gate_changed=False):
        rec = {"kind": kind, "arm": arm,
               "hold_ms": 200 if kind == "press" else None,
               "skipped": skipped, "gate_changed": gate_changed,
               "l3": (None if skipped else
                      {"responded": responded, "evaluable": evaluable,
                       "jump": 0.5 if responded else 0.01,
                       "switch_latency_ms": lat if responded else None}),
               "response": ({"switch_latency_ms": lat, "switch_detected": True}
                            if responded and evaluable and not skipped else None)}
        if skipped:
            rec["skip_reason"] = "condition_timeout:ball_static"
        return rec

    def test_d44_summary_fields(self):
        recs = []
        for arm, resp in (("A", True), ("B", True), ("C", False), ("D", True)):
            recs += [self._rec(arm=arm, responded=resp, lat=100.0 + 50 * i)
                     for i in range(10)]
        recs += [self._rec(arm="CONTROL", kind="control", responded=(i == 0),
                           lat=300.0) for i in range(5)]
        s = at.summarize(recs)
        for k in ("response_rate", "evaluable_rate", "false_switch_rate",
                  "switch_latency", "per_arm"):
            self.assertIn(k, s)
        self.assertEqual(s["false_switch_rate"], s["control_rate"])
        self.assertEqual(s["false_switch_rate"], 0.2)
        self.assertIn("p50_ms", s["switch_latency"])
        self.assertIn("p90_ms", s["switch_latency"])
        for a in ("A", "B", "C", "D", "CONTROL"):
            self.assertIn(a, s["per_arm"])
        self.assertEqual(s["per_arm"]["A"]["responded"], 10)
        self.assertEqual(s["per_arm"]["C"]["response_rate"], 0.0)
        self.assertEqual(s["per_arm"]["CONTROL"]["responded"], 1)

    def test_evaluable_rate_and_latency_percentiles(self):
        recs = [self._rec(lat=l) for l in (100, 200, 300, 400)]
        recs += [self._rec(evaluable=False, responded=False) for _ in range(6)]
        s = at.summarize(recs)
        self.assertEqual(s["evaluable_rate"], 0.4)
        self.assertEqual(s["switch_latency"]["p50_ms"], 250.0)
        self.assertEqual(s["switch_latency"]["p90_ms"], 300.0)
        self.assertEqual(s["switch_latency"]["n"], 4)

    def test_skipped_arm_trials_counted_not_rated(self):
        recs = [self._rec(arm="B") for _ in range(8)]
        recs += [self._rec(arm="B", skipped=True) for _ in range(2)]
        s = at.summarize(recs)
        self.assertEqual(s["per_arm"]["B"]["trials"], 10)
        self.assertEqual(s["per_arm"]["B"]["skipped"], 2)
        self.assertEqual(s["per_arm"]["B"]["fired"], 8)
        self.assertEqual(s["per_arm"]["B"]["response_rate"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
