"""Unit tests for agent/matchmaker_fsm.py (job T-105). Synthetic snapshots only --
no game, no capture, no pad. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.matchmaker_fsm_test -v   (from repo root)
    .venv/Scripts/python.exe agent/matchmaker_fsm_test.py               (or directly)

Snapshot = the dict a harness snapshot_fn would produce. Tests drive step() with
injected "t" so every time gate (dwell / radar-lost / retry / recovery) is
deterministic and sleep-free.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent.matchmaker_fsm import (
        FSM_REASON_DWELL_TIMEOUT, FSM_REASON_FOCUS_LOST, FSM_REASON_OWNER_INPUT,
        FSM_REASON_RADAR_LOST, FSM_REASON_RETRIES_EXHAUSTED, FSM_REASON_SIGNAL_LOST,
        FSM_REASON_UNKNOWN_STATE, IN_MATCH, LOADING, MATCH_END, MATCH_SETUP,
        MATCHMAKER_STATES, MATCHMAKING, MENU, OWNER_APPROVAL_REQUIRED, PARKED,
        RECOVERY, UNKNOWN, MatchmakerConfig, MatchmakerFSM)
except ImportError:  # direct run from agent/
    from matchmaker_fsm import (
        FSM_REASON_DWELL_TIMEOUT, FSM_REASON_FOCUS_LOST, FSM_REASON_OWNER_INPUT,
        FSM_REASON_RADAR_LOST, FSM_REASON_RETRIES_EXHAUSTED, FSM_REASON_SIGNAL_LOST,
        FSM_REASON_UNKNOWN_STATE, IN_MATCH, LOADING, MATCH_END, MATCH_SETUP,
        MATCHMAKER_STATES, MATCHMAKING, MENU, OWNER_APPROVAL_REQUIRED, PARKED,
        RECOVERY, UNKNOWN, MatchmakerConfig, MatchmakerFSM)


# ------------------------------------------------------------------ fixtures
def snap(t, **kw):
    """A minimal harness snapshot; focused + no radar + no prompt = menu-ish."""
    s = {"t": t, "focused": True, "radar_ok": False, "marker": False,
         "ball": False, "n": 0, "phase": None, "required_input": None}
    s.update(kw)
    return s


def live(t):
    return snap(t, radar_ok=True, marker=True, ball=True, n=23)


def prompt(t, label, **kw):
    return snap(t, phase=label, **kw)


class Pad:
    """press_b_fn test double: records every action label the FSM sends."""

    def __init__(self):
        self.calls = []

    def __call__(self, action):
        self.calls.append(action)
        return True


def make(**cfg_kw):
    pad = Pad()
    fsm = MatchmakerFSM(lambda: None, pad, config=MatchmakerConfig(**cfg_kw))
    return fsm, pad


def feed(fsm, snaps):
    """step() through a snapshot list; returns [(state, action, row), ...]."""
    return [fsm.step(s) for s in snaps]


# ------------------------------------------------------------------ tests
class TestHappyPath(unittest.TestCase):
    def test_full_chain_menu_to_in_match(self):
        """MENU -> MATCH_SETUP -> MATCHMAKING -> LOADING -> IN_MATCH."""
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])                        # boot -> MENU
        self.assertEqual(fsm.state, MENU)
        feed(fsm, [prompt(0.4, "doi hinh"), prompt(0.6, "doi hinh")])
        self.assertEqual(fsm.state, MATCH_SETUP)
        feed(fsm, [snap(4.0), snap(4.2)])                        # search spinner
        self.assertEqual(fsm.state, MATCHMAKING)
        feed(fsm, [prompt(5.0, "bo qua"), prompt(5.2, "bo qua")])
        self.assertEqual(fsm.state, LOADING)
        feed(fsm, [live(6.0), live(6.2)])
        self.assertEqual(fsm.state, IN_MATCH)
        # presses: on "doi hinh" (setup) + "bo qua" (loading), all the advance class
        self.assertEqual(pad.calls, ["advance", "advance"])
        chain = [(r["from_state"], r["to_state"]) for r in fsm.transitions]
        self.assertIn((MENU, MATCH_SETUP), chain)
        self.assertIn((MATCH_SETUP, MATCHMAKING), chain)
        self.assertIn((MATCHMAKING, LOADING), chain)
        self.assertIn((LOADING, IN_MATCH), chain)


class TestHysteresis(unittest.TestCase):
    def test_single_frame_noise_rejected(self):
        fsm, _pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])                        # settle at MENU
        rows = feed(fsm, [prompt(0.4, "doi hinh"),               # 1 stray setup frame
                          snap(0.6), snap(0.8)])                 # back to menu-ish
        self.assertEqual(fsm.state, MENU)
        self.assertEqual(fsm.transitions[-1]["to_state"], MENU)  # only the boot transition
        self.assertTrue(all(a == "observe" for _s, a, _r in rows))

    def test_two_stable_frames_accept(self):
        fsm, _pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        feed(fsm, [prompt(0.4, "xac nhan")])
        self.assertEqual(fsm.state, MENU)                        # still pending
        feed(fsm, [prompt(0.6, "xac nhan")])
        self.assertEqual(fsm.state, MATCH_SETUP)                 # confirmed


class TestAllowlist(unittest.TestCase):
    def test_no_presses_in_menu_or_matchmaking(self):
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        feed(fsm, [prompt(0.4, "doi hinh"), prompt(0.6, "doi hinh")])
        pad.calls.clear()
        feed(fsm, [snap(4.0), snap(4.2)])                        # -> MATCHMAKING
        self.assertEqual(fsm.state, MATCHMAKING)
        feed(fsm, [prompt(5.0, "nhan nut")])                     # pending -> SETUP
        self.assertEqual(fsm.state, MATCHMAKING)
        self.assertEqual(pad.calls, [])                          # nothing pressed here
        feed(fsm, [prompt(5.2, "nhan nut")])                     # accept -> SETUP + press
        self.assertEqual(fsm.state, MATCH_SETUP)
        self.assertEqual(pad.calls, ["advance"])

    def test_only_advance_press_class_ever_sent(self):
        """Every press the FSM ever issues is the single 'advance' class."""
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2),
                   prompt(0.4, "doi hinh"), prompt(0.6, "doi hinh"),   # +1
                   prompt(4.0, "xac nhan"), prompt(4.2, "xac nhan"),   # +1
                   snap(8.0), snap(8.2),                              # -> MATCHMAKING
                   prompt(9.0, "bo qua"), prompt(9.2, "bo qua"),       # -> LOADING +1
                   live(10.0), live(10.2)])                           # -> IN_MATCH
        self.assertEqual(fsm.state, IN_MATCH)
        self.assertTrue(pad.calls)
        self.assertTrue(all(c == "advance" for c in pad.calls))

    def test_midmatch_waiting_prompt_pressed(self):
        """In-match waiting screens (replay skip) may be advanced -- the same safe
        class PhaseSkipper verifies."""
        fsm, pad = make()
        feed(fsm, [live(0.0), live(0.2)])                          # boot -> IN_MATCH
        feed(fsm, [prompt(1.0, "xem lai"), prompt(1.2, "xem lai")])
        self.assertEqual(fsm.state, IN_MATCH)                      # still the match
        self.assertEqual(pad.calls, ["advance"])


class TestOwnerApproval(unittest.TestCase):
    def test_start_hint_parks_without_press(self):
        """START-triggering snapshot -> OWNER_APPROVAL_REQUIRED, zero disallowed input."""
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        rows = feed(fsm, [snap(0.4, required_input="START"),
                          snap(0.6, required_input="START")])
        self.assertEqual(fsm.state, OWNER_APPROVAL_REQUIRED)
        self.assertEqual(rows[-1][1], "owner_approval_required")
        self.assertEqual(rows[-1][2]["action_result"], "START")
        self.assertEqual(pad.calls, [])                            # nothing ever sent
        self.assertEqual(len(fsm.owner_approval_required), 1)
        self.assertEqual(fsm.owner_approval_required[0]["action_result"], "START")

    def test_dpad_hint_also_owner_lane(self):
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        feed(fsm, [snap(0.4, required_input="DPAD"),
                   snap(0.6, required_input="DPAD")])
        self.assertEqual(fsm.state, OWNER_APPROVAL_REQUIRED)
        self.assertEqual(pad.calls, [])

    def test_hint_suppresses_press_on_same_screen(self):
        """A setup screen that needs START must not even get the safe press."""
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        feed(fsm, [prompt(0.4, "xac nhan"), prompt(0.6, "xac nhan")])
        self.assertEqual(fsm.state, MATCH_SETUP)
        self.assertEqual(len(pad.calls), 1)                        # the safe press
        feed(fsm, [prompt(4.0, "xac nhan", required_input="START"),
                   prompt(4.2, "xac nhan", required_input="START")])
        self.assertEqual(fsm.state, OWNER_APPROVAL_REQUIRED)
        self.assertEqual(len(pad.calls), 1)                        # no second press


class TestFailClosed(unittest.TestCase):
    def test_focus_loss_parks(self):
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        rows = feed(fsm, [snap(0.4, focused=False),                # 1 frame: debounce only
                          snap(0.6),                               # recovers -> reset
                          snap(0.8, focused=False),
                          snap(1.0, focused=False)])               # 2 consecutive -> park
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(rows[-1][2]["action_result"], FSM_REASON_FOCUS_LOST)
        self.assertEqual(pad.calls, [])

    def test_radar_dropout_mid_match_parks(self):
        cfg = {"radar_lost_s": 2.0}
        fsm, pad = make(**cfg)
        feed(fsm, [live(0.0), live(0.2)])
        self.assertEqual(fsm.state, IN_MATCH)
        rows = feed(fsm, [snap(1.0), snap(2.0), snap(3.2)])        # unexplained, >2 s
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(rows[-1][2]["action_result"], FSM_REASON_RADAR_LOST)
        self.assertEqual(rows[-1][2]["action"], "fsm_fail")

    def test_dwell_timeout_parks(self):
        fsm, _pad = make(dwell_s={MATCHMAKING: 10.0})
        feed(fsm, [snap(0.0), snap(0.2),
                   prompt(0.4, "doi hinh"), prompt(0.6, "doi hinh"),
                   snap(4.0), snap(4.2)])                          # -> MATCHMAKING @4.2
        self.assertEqual(fsm.state, MATCHMAKING)
        rows = feed(fsm, [snap(14.0), snap(14.5)])                 # dwell > 10 s
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(rows[-1][2]["action_result"], FSM_REASON_DWELL_TIMEOUT)

    def test_signal_loss_parks(self):
        fsm, _pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        rows = feed(fsm, [None, None, None])                       # undated -> debounce only
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(rows[-1][2]["action_result"], FSM_REASON_SIGNAL_LOST)

    def test_unknown_phase_label_parks(self):
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        rows = feed(fsm, [prompt(0.4, "totally alien text"),
                          prompt(0.6, "totally alien text")])
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(rows[-1][2]["action_result"], FSM_REASON_UNKNOWN_STATE)
        self.assertEqual(pad.calls, [])

    def test_contradictory_radar_evidence_parks(self):
        """marker/ball claimed while radar_ok=False = untrustworthy -> fail-closed."""
        fsm, _pad = make()
        feed(fsm, [snap(0.0), snap(0.2)])
        feed(fsm, [snap(0.4, marker=True), snap(0.6, marker=True)])
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(fsm.transitions[-1]["action_result"], FSM_REASON_UNKNOWN_STATE)

    def test_retries_bounded_then_park(self):
        """Same screen that ignores the press: <=3 presses total, then park."""
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2),
                   prompt(0.4, "xac nhan"), prompt(0.6, "xac nhan")])   # press #1
        self.assertEqual(len(pad.calls), 1)
        feed(fsm, [prompt(5.0, "xac nhan"),                           # retry #2
                   prompt(9.4, "xac nhan"),                           # retry #3
                   prompt(13.8, "xac nhan")])                         # -> park
        self.assertEqual(len(pad.calls), 3)
        self.assertEqual(fsm.state, PARKED)
        self.assertEqual(fsm.transitions[-1]["action_result"],
                         FSM_REASON_RETRIES_EXHAUSTED)


class TestDuplicates(unittest.TestCase):
    def test_duplicate_and_late_snapshots_no_extra_press(self):
        fsm, pad = make()
        feed(fsm, [snap(0.0), snap(0.2),
                   prompt(0.4, "xac nhan"), prompt(0.6, "xac nhan")])   # press #1 @0.6
        self.assertEqual(len(pad.calls), 1)
        rows = feed(fsm, [prompt(0.6, "xac nhan"),                    # exact duplicate t
                          prompt(0.5, "xac nhan"),                    # late (older) t
                          prompt(0.8, "xac nhan")])                   # inside retry window
        self.assertEqual([a for _s, a, _r in rows[:2]], ["dedup", "dedup"])
        self.assertEqual(len(pad.calls), 1)                           # still one press

    def test_press_once_per_screen_instance(self):
        fsm, pad = make()
        feed(fsm, [prompt(0.0, "bo qua"), prompt(0.2, "bo qua"),      # -> LOADING + press
                   prompt(0.4, "bo qua"), prompt(0.6, "bo qua"),
                   prompt(0.8, "bo qua")])                            # inside retry gap
        self.assertEqual(fsm.state, LOADING)
        self.assertEqual(len(pad.calls), 1)


class TestMatchEndRecovery(unittest.TestCase):
    def test_match_end_to_recovery_to_menu(self):
        fsm, pad = make()
        feed(fsm, [live(0.0), live(0.2)])
        feed(fsm, [prompt(1.0, "tiep tuc"), prompt(1.2, "tiep tuc")])   # result board
        self.assertEqual(fsm.state, MATCH_END)
        self.assertEqual(pad.calls, ["advance"])                        # board advanced
        feed(fsm, [prompt(5.0, "bo qua"), prompt(5.2, "bo qua")])       # highlights
        self.assertEqual(fsm.state, RECOVERY)
        feed(fsm, [snap(6.0), snap(14.5), snap(15.0)])                  # blank run >8 s
        self.assertEqual(fsm.state, MENU)
        feed(fsm, [prompt(16.0, "doi hinh"), prompt(16.2, "doi hinh")])
        self.assertEqual(fsm.state, MATCH_SETUP)                        # ctx reset -> new cycle


class TestApiContract(unittest.TestCase):
    def test_run_returns_contract_dict(self):
        q = [snap(None), snap(None), live(None), live(None), live(None)]
        fsm, _pad = make()
        fsm.snapshot_fn = lambda: q.pop(0) if q else None
        out = fsm.run(seconds=2.0, poll_hz=200)
        self.assertTrue({"final_state", "transitions",
                         "owner_approval_required"} <= set(out))
        self.assertEqual(out["final_state"], IN_MATCH)                  # stop_on_match
        self.assertTrue(out["transitions"])
        self.assertEqual(out["owner_approval_required"], [])

    def test_audit_row_schema(self):
        fsm, _pad = make()
        _s, _a, row = fsm.step(snap(0.0))
        for key in ("t", "from_state", "to_state", "evidence", "action",
                    "action_result"):
            self.assertIn(key, row)
        for key in ("marker", "ball", "phase"):
            self.assertIn(key, row["evidence"])

    def test_nested_radar_dict_snapshot(self):
        """Harness may hand a raw radar.extract() result under "radar"."""
        fsm, _pad = make()
        radar_res = {"ok": True, "n": 23,
                     "blobs": [{"cls": "marker", "x": 0.5, "y": 0.5},
                               {"cls": "own", "x": 0.4, "y": 0.6},
                               {"cls": "opp", "x": 0.8, "y": 0.3}],
                     "ball": {"x": 0.6, "y": 0.5}}
        feed(fsm, [{"t": 0.0, "focused": True, "radar": radar_res},
                   {"t": 0.2, "focused": True, "radar": radar_res}])
        self.assertEqual(fsm.state, IN_MATCH)

    def test_exports(self):
        for s in (UNKNOWN, MENU, MATCH_SETUP, MATCHMAKING, LOADING, IN_MATCH,
                  MATCH_END, RECOVERY, OWNER_APPROVAL_REQUIRED, PARKED):
            self.assertIn(s, MATCHMAKER_STATES)
        for r in (FSM_REASON_UNKNOWN_STATE, FSM_REASON_DWELL_TIMEOUT,
                  FSM_REASON_RADAR_LOST, FSM_REASON_FOCUS_LOST,
                  FSM_REASON_SIGNAL_LOST, FSM_REASON_RETRIES_EXHAUSTED,
                  FSM_REASON_OWNER_INPUT):
            self.assertIsInstance(r, str)


if __name__ == "__main__":
    unittest.main(verbosity=2)
