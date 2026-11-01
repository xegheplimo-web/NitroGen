"""Unit tests for agent/setpiece_controller.py (task T-113). Stdlib unittest only,
synthetic radar observations -- no game, no pad, no cv2/torch.

    .venv/Scripts/python.exe -m unittest agent.setpiece_controller_test -v   (repo root)
    .venv/Scripts/python.exe agent/setpiece_controller_test.py               (direct)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent.setpiece_controller import (
        AttackingPlanner, DEMO_EVENT_FIELDS, SetPieceConfig, SetPieceController,
        ShootingController, demo_event_row)
except ImportError:  # direct run from agent/
    from setpiece_controller import (
        AttackingPlanner, DEMO_EVENT_FIELDS, SetPieceConfig, SetPieceController,
        ShootingController, demo_event_row)

DT = 0.1  # synthetic frame step (s)


def blob(cls, x, y, **kw):
    # default rgb: bright enough for the ball-pool floor (95) but below the
    # saturated-white tier (165) so teammates are never mistaken for the ball
    d = {"cls": cls, "x": x, "y": y, "area": 12, "r": 150, "g": 160, "b": 140}
    d.update(kw)
    return d


def obs(blobs, ball, ui=None, attack_dir=1, ok=True, pitch_gate=True):
    return {"ok": ok, "blobs": blobs, "ball": ball, "ui": ui or {},
            "attack_dir": attack_dir, "pitch_gate": pitch_gate}


def ball(x, y):
    return {"x": x, "y": y}


def team(*specs):
    return [blob(cls, x, y) for cls, x, y in specs]


def healthy_blobs():
    """5 own + 3 opp in mid-field -> pitch_geometry_confidence == 1.0."""
    return team(("own", .4, .4), ("own", .45, .6), ("own", .55, .3), ("own", .6, .55),
                ("own", .5, .7), ("opp", .65, .4), ("opp", .7, .6), ("opp", .3, .5))


def drive(ctl, frames):
    """frames = list of (obs_dict, t) -> list of decisions."""
    return [ctl.step(o, t) for o, t in frames]


def seq(o, t0=0.0, n=1, dt=DT):
    return [(o, t0 + i * dt) for i in range(n)]


def cal_shooter():
    return ShootingController({200: 0.2, 600: 0.5, 1200: 0.8, 1800: 1.0})


class TestThrowIn(unittest.TestCase):
    def setUp(self):
        self.ctl = SetPieceController()

    def _throw_in_obs(self):
        # ball parked on the top touchline mid-pitch; a throw-in UI cue is up.
        # (.45,.40) is the clear inward man; (.52,.10) stands on the line.
        blobs = team(("own", .45, .40), ("own", .52, .10), ("own", .2, .3),
                     ("own", .2, .5), ("own", .2, .7), ("opp", .3, .5),
                     ("opp", .65, .4), ("opp", .7, .6))
        return obs(blobs, ball(.5, .02), ui={"throw_in": True})

    # 1. safe candidate selection: inward, low-pressure teammate wins; SOUTH tap, aimed inward
    def test_throw_in_safe_candidate(self):
        frames = seq(self._throw_in_obs(), n=6)
        decs = drive(self.ctl, frames)
        fired = [d for d in decs if d["action"] == "short_pass"]
        self.assertEqual(len(fired), 1)
        d = fired[0]
        self.assertEqual(d["buttons"], ["SOUTH"])
        self.assertLessEqual(d["hold_ms"], 2000)
        self.assertEqual(d["phase"], "THROW_IN")
        self.assertIsNotNone(d["aim"])
        self.assertGreater(d["aim"][1], 0)          # aimed off the touchline, inward
        tgt = d["detail"]["plan"]["target"]
        self.assertAlmostEqual(tgt["x"], .45)        # the clear inward man, not the
        self.assertAlmostEqual(tgt["y"], .40)        # one standing on the line

    # 2. a single signal can never arm a phase (needs >=2 independent)
    def test_throw_in_requires_two_signals(self):
        # UI overlay alone, ball live and moving mid-field -> only 'ui:throw_in'.
        blobs = healthy_blobs()
        frames = [(obs(blobs, ball(.45 + .02 * i, .5), ui={"throw_in": True}), i * DT)
                  for i in range(10)]
        decs = drive(self.ctl, frames)
        self.assertTrue(all(d["action"] == "none" for d in decs))
        self.assertTrue(all(d["phase"] == "IN_MATCH" for d in decs))

    # 3. stability: candidate must persist stable_frames consecutive steps
    def test_stable_frames_required(self):
        o = self._throw_in_obs()
        # 2 candidate frames (< 3), then the ball rolls back into play.
        live = obs(healthy_blobs(), ball(.5, .5))
        frames = seq(o, n=2) + seq(live, t0=0.2, n=8)
        decs = drive(self.ctl, frames)
        self.assertTrue(all(d["action"] == "none" for d in decs))


class TestCorner(unittest.TestCase):
    def setUp(self):
        self.ctl = SetPieceController()

    def _corner_obs(self, ui=True):
        blobs = (healthy_blobs() + [blob("own", .90, .10),       # short-corner outlet
                                    blob("own", .88, .5),       # man in the box
                                    blob("opp", .87, .48)])     # tight on him -> no space
        return obs(blobs, ball(.97, .03), ui={"corner": ui})

    # 4. default = short corner; cross is never taken while mapping is unverified
    def test_corner_defaults_short(self):
        decs = drive(self.ctl, seq(self._corner_obs(), n=6))
        fired = [d for d in decs if d["action"] != "none"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["action"], "short_pass")
        self.assertEqual(fired[0]["buttons"], ["SOUTH"])
        self.assertNotEqual(fired[0]["buttons"], ["WEST"])

    # 5. verified mapping + receiver in box + space -> cross allowed
    def test_corner_cross_when_verified(self):
        cfg = SetPieceConfig(cross_mapping_verified=True)
        ctl = SetPieceController(cfg)
        blobs = healthy_blobs() + [blob("own", .88, .5)]   # receiver, nobody near
        decs = drive(ctl, seq(obs(blobs, ball(.97, .03), ui={"corner": True}), n=6))
        fired = [d for d in decs if d["action"] == "cross"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["buttons"], ["WEST"])


class TestFreeKick(unittest.TestCase):
    # 6. >22m heuristic -> always short pass, even with a verified goal frame
    def test_free_kick_far_short_pass(self):
        ctl = SetPieceController(shooter=cal_shooter())
        o = obs(healthy_blobs(), ball(.6, .45), ui={"free_kick": True})
        fired = [d for d in drive(ctl, seq(o, n=6)) if d["action"] != "none"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["action"], "short_pass")
        self.assertEqual(fired[0]["buttons"], ["SOUTH"])

    # 7. <22m but goal unverified (attack_dir unknown) -> short pass
    def test_free_kick_close_unverified_short_pass(self):
        ctl = SetPieceController(shooter=cal_shooter())
        o = obs(healthy_blobs(), ball(.82, .45), ui={"free_kick": True}, attack_dir=0)
        fired = [d for d in drive(ctl, seq(o, n=6)) if d["action"] != "none"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["action"], "short_pass")
        self.assertEqual(fired[0]["buttons"], ["SOUTH"])

    # 8. <22m + verified geometry + calibrated shooter -> direct EAST shot, calibrated hold
    def test_free_kick_close_verified_shoots(self):
        ctl = SetPieceController(shooter=cal_shooter())
        o = obs(healthy_blobs(), ball(.82, .45), ui={"free_kick": True}, attack_dir=1)
        fired = [d for d in drive(ctl, seq(o, n=6)) if d["action"] == "shoot"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["buttons"], ["EAST"])
        self.assertGreater(fired[0]["hold_ms"], 0)
        self.assertLessEqual(fired[0]["hold_ms"], 2000)
        # hold comes from the calibration table, not a hard-coded 0.8-1.2 s band
        expected = ctl.shooter.hold_for(0.187, 15.5)
        self.assertIsNotNone(expected)
        self.assertAlmostEqual(fired[0]["hold_ms"], expected, delta=60)

    # 9. uncalibrated shooter: even a verified <22m picture falls back to short pass
    def test_free_kick_uncalibrated_shooter_short_pass(self):
        ctl = SetPieceController(shooter=ShootingController())
        o = obs(healthy_blobs(), ball(.82, .45), ui={"free_kick": True}, attack_dir=1)
        fired = [d for d in drive(ctl, seq(o, n=6)) if d["action"] != "none"]
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["action"], "short_pass")
        self.assertTrue(fired[0]["flags"]["uncalibrated_shot"])


class TestSafetyAndFSM(unittest.TestCase):
    def _throw_in_obs(self):
        return TestThrowIn._throw_in_obs(self)

    # 10. conflicting accepted candidates -> ambiguity -> NO input, UNKNOWN phase
    def test_phase_ambiguity_no_input(self):
        ctl = SetPieceController()
        # corner geometry (kills radar:touchline) but BOTH ui cues up:
        #   CORNER: near_corner+stationary+ui:corner = 3
        #   THROW_IN: stationary+ui:throw_in        = 2  -> conflict
        o = obs(healthy_blobs(), ball(.97, .03),
                ui={"corner": True, "throw_in": True})
        decs = drive(ctl, seq(o, n=30))
        self.assertTrue(all(d["action"] == "none" for d in decs))
        self.assertTrue(all(not d["buttons"] for d in decs))
        self.assertTrue(any(d["phase"] == "UNKNOWN_SET_PIECE" for d in decs))
        self.assertTrue(any(d["flags"]["owner_notification"] for d in decs))

    # 11. radar loss while the episode is in flight -> park (empty buttons)
    def test_radar_loss_during_verify_parks(self):
        ctl = SetPieceController()
        decs = drive(ctl, seq(self._throw_in_obs(), n=5))
        self.assertEqual(decs[-1]["action"], "short_pass")        # fired on frame 5
        lost = obs([], None, ok=False)
        decs2 = drive(ctl, seq(lost, t0=0.5, n=30))
        self.assertTrue(all(d["buttons"] == [] for d in decs2))
        self.assertTrue(any(d["action"] == "park" for d in decs2))
        self.assertTrue(any(d["flags"]["radar_lost"] for d in decs2))
        # sustained loss during a live episode -> owner notification, no blind retry
        self.assertTrue(any(d["flags"]["owner_notification"] for d in decs2))

    # 12. debounce: exactly one button press per detected episode
    def test_debounce_no_double_press(self):
        ctl = SetPieceController()
        # piece stays visibly set (signals persist through VERIFY) the whole time
        decs = drive(ctl, seq(self._throw_in_obs(), n=15))
        fires = [d for d in decs if d["buttons"]]
        self.assertEqual(len(fires), 1)
        self.assertTrue(all(d["action_already_fired"] for d in decs
                            if decs.index(d) > decs.index(fires[0])))

    # 13. cooldown: no new episode is acted on until the refractory window ends
    def test_cooldown_prevents_refire(self):
        ctl = SetPieceController()
        drive(ctl, seq(self._throw_in_obs(), n=5))                # fires at t=0.4
        # ball back in play -> VERIFY resolves -> COOLDOWN starts ~t=0.6
        live = obs(healthy_blobs(), ball(.5, .5))
        drive(ctl, seq(live, t0=0.5, n=3))
        # a fresh set-piece appears inside the cooldown window -> must not fire
        decs_cd = drive(ctl, seq(self._throw_in_obs(), t0=0.8, n=10))
        self.assertTrue(all(d["action"] == "none" for d in decs_cd))
        self.assertTrue(all(d["state"] in ("COOLDOWN", "IN_MATCH", "DETECT")
                            for d in decs_cd))
        # after cooldown expires, detection works again
        decs_after = drive(ctl, seq(self._throw_in_obs(), t0=6.0, n=6))
        self.assertTrue(any(d["action"] == "short_pass" for d in decs_after))

    # 14. >3 s after the action and the piece still sits there -> timeout + notify once
    def test_phase_timeout_owner_notification(self):
        ctl = SetPieceController()
        decs = drive(ctl, seq(self._throw_in_obs(), n=45))  # 4.5 s > verify_timeout
        self.assertTrue(any(d["phase_timeout"] for d in decs))
        self.assertTrue(any(d["flags"]["owner_notification"] for d in decs))
        fires = [d for d in decs if d["buttons"]]
        self.assertEqual(len(fires), 1)                     # no auto retry, ever

    # 15. one weak signal persisting -> UNKNOWN_SET_PIECE + owner notify, no blind press
    def test_unknown_setpiece_dwell_notifies(self):
        ctl = SetPieceController()
        # ball rolling ALONG the touchline: 'radar:touchline' only, never
        # stationary, never near a corner -> exactly one weak signal for 3 s.
        frames = [(obs(healthy_blobs(), ball(.45 + .01 * i, .015)), i * DT)
                  for i in range(30)]
        decs = drive(ctl, frames)
        self.assertTrue(all(d["action"] == "none" for d in decs))
        late = decs[-1]
        self.assertEqual(late["phase"], "UNKNOWN_SET_PIECE")
        self.assertTrue(late["flags"]["owner_notification"])

    # 16. any requested hold >2 s is blocked + flagged OWNER_APPROVAL, never pressed
    def test_hold_over_limit_requires_approval(self):
        # a steep calibration whose interpolated hold lands past the 2 s gate
        hot = ShootingController({200: 0.2, 2100: 0.55, 2600: 1.0})
        ctl = SetPieceController(shooter=hot)
        o = obs(healthy_blobs(), ball(.80, .43), ui={"free_kick": True}, attack_dir=1)
        decs = drive(ctl, seq(o, n=6))
        self.assertTrue(all(d["buttons"] == [] for d in decs))
        self.assertTrue(any(d["flags"]["owner_approval_required"] for d in decs))


class TestAttackingPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = AttackingPlanner()

    # 17. pitch zones along the attack direction
    def test_zones(self):
        for x, zone in ((.1, "BUILD_UP"), (.5, "MIDFIELD"),
                        (.75, "FINAL_THIRD"), (.9, "BOX")):
            o = obs(healthy_blobs(), ball(x, .5), attack_dir=1)
            self.assertEqual(self.planner.plan(o)["zone"], zone,
                             f"x={x} should be {zone}")
        # mirrored when attacking the other way
        o = obs(healthy_blobs(), ball(.1, .5), attack_dir=-1)
        self.assertEqual(self.planner.plan(o)["zone"], "BOX")

    # 18. never pass through an opponent just because the lane is short
    def test_no_pass_through_opponent(self):
        blobs = team(("own", .7, .5),      # ahead -- but covered
                     ("opp", .6, .5),      # standing ON that lane
                     ("own", .65, .2),     # wide-open alternative
                     ("own", .4, .4),      # behind the ball
                     ("opp", .8, .5), ("opp", .55, .75))
        o = obs(blobs, ball(.5, .5), attack_dir=1)
        plan = self.planner.plan(o)
        self.assertEqual(plan["action"], "pass")
        self.assertAlmostEqual(plan["target"]["y"], .2)
        self.assertGreater(plan["lane_risk"], 0.05)


class TestShootingController(unittest.TestCase):
    # 19. no calibration -> refuses to pick a hold (never the old 0.8-1.2 s guess)
    def test_uncalibrated_refuses(self):
        s = ShootingController()
        self.assertFalse(s.calibrated)
        self.assertIsNone(s.hold_for(0.15, 10.0))
        c = ShootingController({400: 0.5})
        self.assertFalse(c.calibrated)                    # need >=2 points to interpolate

    def test_calibrated_interpolates(self):
        s = cal_shooter()
        self.assertTrue(s.calibrated)
        h_close = s.hold_for(0.10, 5.0)
        h_far = s.hold_for(0.30, 5.0)
        self.assertGreater(h_far, h_close)                # more distance -> longer hold


class TestDemoSchema(unittest.TestCase):
    # 20. mini-DAgger row schema: human rows are ground truth, bot rows diagnostic only
    def test_demo_event_schema(self):
        row = demo_event_row(pre_state={"ball": [0.5, 0.02]}, human_action=["SOUTH"],
                             duration_ms=120, outcome="success", phase_label="THROW_IN",
                             phase_confidence=0.9, session_id="s1")
        self.assertEqual(set(row) >= set(DEMO_EVENT_FIELDS), True)
        self.assertTrue(row["ground_truth"])
        bot = demo_event_row(pre_state={}, human_action=["SOUTH"], duration_ms=100,
                             outcome="unknown", phase_label="THROW_IN",
                             phase_confidence=0.9, session_id="s1", source="bot")
        self.assertFalse(bot["ground_truth"])
        self.assertTrue(bot["diagnostic_only"])
        with self.assertRaises(ValueError):
            demo_event_row(pre_state={}, human_action=[], duration_ms=-1,
                           outcome="x", phase_label="THROW_IN",
                           phase_confidence=0.5, session_id="s")


class TestDecisionShape(unittest.TestCase):
    # 21. every exported safety field is always present in a decision
    def test_decision_schema(self):
        ctl = SetPieceController()
        d = ctl.step(obs(healthy_blobs(), ball(.5, .5)), 0.0)
        for k in ("state", "phase", "action", "buttons", "hold_ms", "aim", "reason",
                  "phase_confidence", "phase_source", "phase_timeout",
                  "action_already_fired", "flags", "detail"):
            self.assertIn(k, d)
        for k in ("owner_notification", "owner_approval_required",
                  "radar_lost", "uncalibrated_shot"):
            self.assertIn(k, d["flags"])
        self.assertEqual(d["state"], "IN_MATCH")

    # 22. ball derived inside the module when the caller has no pick (radar.jsonl rows)
    def test_ball_derived_from_blobs(self):
        ctl = SetPieceController()
        # the only saturated-white small dot sits on the touchline -> internal
        # pick lands there even with no caller-supplied ball candidate
        blobs = (healthy_blobs() + [blob("own", .42, .45), blob("own", .52, .10),
                                    blob("own", .5, .02, area=9, r=252, g=252, b=252)])
        o = obs(blobs, None, ui={"throw_in": True})         # ball=None -> module derives
        decs = drive(ctl, seq(o, n=6))
        fired = [d for d in decs if d["action"] == "short_pass"]
        self.assertEqual(len(fired), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
