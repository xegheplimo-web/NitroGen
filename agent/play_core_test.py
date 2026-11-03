"""Unit tests for agent/play_core.py — the pure functional core of play_bc_pad (FC-P0).

Two jobs: (a) pin the core's purity (no I/O imports, injected clock) so it stays
golden-replayable offline, and (b) pin the exact decision semantics the shell
used to inline in main() — thresholds, min-hold, stick EMA/deadzone, DC overlay,
press-history ordering — so the refactor cannot drift.

    .venv/Scripts/python.exe -m unittest agent.play_core_test -v   (from repo root)
    .venv/Scripts/python.exe agent/play_core_test.py               (or directly)
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import play_core
    from agent.play_core import ACTIVE_IDS, CoreConfig, PlayCore
except ImportError:  # direct run from agent/
    import play_core
    from play_core import ACTIVE_IDS, CoreConfig, PlayCore

try:
    from agent import button_thresholds as bt
except ImportError:  # direct run from agent/
    import button_thresholds as bt

CORE_SRC = Path(__file__).resolve().parent / "play_core.py"
N_ACTIONS = 21  # len(nitrogen.shared.BUTTON_ACTION_TOKENS)


def probs_with(**on):
    """21-vector of ~0 probs with `on` = {token: prob} overrides."""
    p = [0.01] * N_ACTIONS
    for i, name in ACTIVE_IDS:
        if name in on:
            p[i] = on[name]
    return p


def core(**kw):
    cfg = CoreConfig(**{k: v for k, v in kw.items()
                        if k not in ("dc", "button_source")})
    return PlayCore(cfg, dc=kw.get("dc"), button_source=kw.get("button_source"))


class FakeSeqSource:
    """Sequence-based button source stand-in (GruLivePolicy-shaped): a stateful
    producer of per-tick (probs, axes) whose temporal window must drop on pause
    — the same lifecycle hook the core gives hold/EMA via reset()."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class FakeDC:
    """Records the exact arguments PlayCore hands to DefenseController.decide."""

    def __init__(self, action="none"):
        self.calls = []
        self.action = action

    def decide(self, blobs, press_history, now_s, gate_on_pitch, ball=None):
        self.calls.append({"blobs": blobs, "press_history": list(press_history or []),
                           "now_s": now_s, "gate": gate_on_pitch, "ball": ball})
        return {"action": self.action, "reason": "x", "state": "IDLE",
                "ball": None, "marker": None, "dist": None}


class TestCorePurity(unittest.TestCase):
    """play_core must stay import-free of every I/O/heavy dependency: the whole
    point of the split is that the core replays offline and never touches a
    capture device, pad, clock or file."""

    BANNED_ROOTS = {
        "cv2", "torch", "numpy", "vgamepad", "dxcam", "pyautogui", "pywinctl",
        "winsdk", "win32api", "win32con", "win32gui", "pywintypes",
        "time", "os", "sys", "requests", "socket", "asyncio", "json",
        "pathlib", "menu_driver", "radar", "phase_skip", "capture_guard",
    }

    def test_no_banned_imports(self):
        tree = ast.parse(CORE_SRC.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = imported & self.BANNED_ROOTS
        self.assertEqual(bad, set(), f"play_core imports I/O modules: {bad}")

    def test_no_file_or_clock_calls(self):
        tree = ast.parse(CORE_SRC.read_text(encoding="utf-8"))
        banned_calls = {"open", "read_text", "write_text", "perf_counter",
                        "sleep", "imread", "imwrite", "grab", "update"}
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if name in banned_calls:
                    hits.append(name)
        self.assertEqual(hits, [], f"play_core calls I/O functions: {hits}")

    def test_active_ids_match_live_mapping(self):
        """ACTIVE_IDS must equal play_bc_pad's TOKEN_TO_BUTTON + triggers filter,
        in BUTTON_ACTION_TOKENS order (dict order of raw_on derives from it)."""
        self.assertEqual(
            ACTIVE_IDS,
            [(5, "EAST"), (7, "LEFT_SHOULDER"), (9, "LEFT_TRIGGER"), (10, "NORTH"),
             (14, "RIGHT_SHOULDER"), (16, "RIGHT_TRIGGER"), (18, "SOUTH"), (20, "WEST")])


class TestStepButtons(unittest.TestCase):
    def test_threshold_strictly_greater(self):
        c = core()
        out = c.step(probs_with(EAST=0.5), 0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, [])                      # p == thr does not fire
        out = c.step(probs_with(EAST=0.5001), 0.0, 0.0, 1.1)
        self.assertEqual(out.buttons, ["EAST"])

    def test_pressed_order_and_trigger_split(self):
        c = core()
        out = c.step(probs_with(SOUTH=0.9, EAST=0.9, LEFT_TRIGGER=0.9), 0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["EAST", "SOUTH"])       # ACTIVE_IDS order, LT excluded
        self.assertEqual(out.lt, 255)
        self.assertEqual(out.rt, 0)

    def test_min_hold_keeps_button_then_releases(self):
        c = core(btn_min_hold=2)
        out1 = c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.0)     # fires
        self.assertEqual((out1.buttons, out1.held), (["EAST"], []))
        out2 = c.step(probs_with(), 0.0, 0.0, 1.1)             # prob died -> held alive
        self.assertEqual((out2.buttons, out2.held), (["EAST"], ["EAST"]))
        out3 = c.step(probs_with(), 0.0, 0.0, 1.2)             # hold spent -> released
        self.assertEqual((out3.buttons, out3.held), ([], []))

    def test_min_hold_refires_refresh(self):
        c = core(btn_min_hold=3)                             # fire + 2 held frames
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.0)
        self.assertEqual(c.step(probs_with(), 0.0, 0.0, 1.1).held, ["EAST"])
        out = c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.2)      # refire -> fresh hold
        self.assertEqual((out.buttons, out.held), (["EAST"], []))
        o1 = c.step(probs_with(), 0.0, 0.0, 1.3)
        o2 = c.step(probs_with(), 0.0, 0.0, 1.4)
        o3 = c.step(probs_with(), 0.0, 0.0, 1.5)
        self.assertEqual((o1.held, o2.held, o3.held), (["EAST"], ["EAST"], []))
        self.assertEqual(o3.buttons, [])


class TestStepStick(unittest.TestCase):
    def test_ema_and_deadzone(self):
        c = core(stick_ema=0.4, stick_threshold=0.25)
        out = c.step(probs_with(), 1.0, -1.0, 1.0)             # ema = 0.6*raw
        self.assertAlmostEqual(out.lx, 0.6, places=7)
        self.assertAlmostEqual(out.ly, -0.6, places=7)
        out = c.step(probs_with(), 0.0, 0.0, 1.1)              # ema decays toward 0
        self.assertAlmostEqual(c.ema_lx, 0.24, places=7)       # raw ema under the deadzone
        self.assertAlmostEqual(c.ema_ly, -0.24, places=7)
        self.assertEqual(out.lx, 0.0)                          # |0.24| < 0.25 -> deadzone
        self.assertEqual(out.ly, 0.0)

    def test_ema_disabled_passes_raw(self):
        c = core(stick_ema=0.0)
        out = c.step(probs_with(), 0.9, -0.9, 1.0)
        self.assertAlmostEqual((out.lx, out.ly), (0.9, -0.9), places=7)

    def test_reset_clears_ema(self):
        c = core(stick_ema=0.4)
        c.step(probs_with(), 1.0, 1.0, 1.0)
        c.reset()
        out = c.step(probs_with(), 1.0, 1.0, 1.1)
        self.assertAlmostEqual(out.lx, 0.6, places=7)          # not 0.6+0.4*0.6

    def test_reset_clears_hold(self):
        c = core(btn_min_hold=2)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.0)
        c.reset()
        out = c.step(probs_with(), 0.0, 0.0, 1.1)
        self.assertEqual((out.buttons, out.held), ([], []))    # hold cleared by reset


class TestStepDefenseOverlay(unittest.TestCase):
    def test_dc_gets_pre_append_press_hist(self):
        dc = FakeDC(action="switch")
        c = core(dc=dc)
        out = c.step(probs_with(EAST=0.9), 0.0, 0.0, 5.0,
                     radar_state={"ok": True, "blobs": [{"cls": "marker"}],
                                  "ball": {"x": 0.9, "y": 0.5}})
        call = dc.calls[0]
        self.assertEqual(call["now_s"], 5.0)
        self.assertTrue(call["gate"])
        self.assertEqual(call["press_history"], [(5.0, frozenset({"EAST"}))])  # no LB yet
        self.assertEqual(out.buttons, ["EAST", "LEFT_SHOULDER"])               # LB appended last
        self.assertIsNotNone(out.dc)

    def test_switch_arms_hold_for_next_frame(self):
        dc = FakeDC(action="switch")
        c = core(dc=dc, btn_min_hold=2)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 5.0,
               radar_state={"ok": True, "blobs": [], "ball": None})
        dc.action = "none"
        out = c.step(probs_with(), 0.0, 0.0, 5.1,
                     radar_state={"ok": True, "blobs": [], "ball": None})
        self.assertIn("LEFT_SHOULDER", out.buttons)           # held, in ACTIVE_IDS slot order
        self.assertIn("LEFT_SHOULDER", out.held)
        # and the held LB is what the next press_history entry carries
        self.assertIn("LEFT_SHOULDER", dc.calls[1]["press_history"][-1][1])

    def test_no_double_append_when_lb_already_pressed(self):
        dc = FakeDC(action="switch")
        c = core(dc=dc)
        out = c.step(probs_with(LEFT_SHOULDER=0.9), 0.0, 0.0, 5.0,
                     radar_state={"ok": True, "blobs": [], "ball": None})
        self.assertEqual(out.buttons.count("LEFT_SHOULDER"), 1)

    def test_radar_not_ok_feeds_empty(self):
        dc = FakeDC()
        c = core(dc=dc)
        c.step(probs_with(), 0.0, 0.0, 5.0, radar_state={"ok": False})
        call = dc.calls[0]
        self.assertEqual((call["blobs"], call["ball"]), ([], None))

    def test_no_dc_means_no_decision_no_hist(self):
        c = core()
        out = c.step(probs_with(EAST=0.9), 0.0, 0.0, 5.0)
        self.assertIsNone(out.dc)
        self.assertIsNone(c.press_hist)


class TestButtonSource(unittest.TestCase):
    """T-130: the button source may be per-frame (play_bc_pad's hist+jit model,
    the default) or sequence-based (GruLivePolicy). Prob semantics are identical
    either way — the only core-visible difference is that a sequence source has
    a temporal window the pause branch must drop alongside hold/EMA."""

    def test_reset_propagates_to_sequence_source(self):
        src = FakeSeqSource()
        c = core(button_source=src)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.0)
        c.reset()
        self.assertEqual(src.resets, 1)                 # window dropped
        out = c.step(probs_with(), 0.0, 0.0, 1.1)
        self.assertEqual((out.buttons, out.held), ([], []))  # hold dropped too

    def test_reset_twice_propagates_each_time(self):
        src = FakeSeqSource()
        c = core(button_source=src)
        c.reset()
        c.reset()
        self.assertEqual(src.resets, 2)

    def test_default_source_is_perframe_no_hook(self):
        c = core()                                      # button_source=None
        self.assertIsNone(c.button_source)
        c.step(probs_with(EAST=0.9), 0.0, 0.0, 1.0)
        c.reset()                                       # no hook, no error
        out = c.step(probs_with(), 0.0, 0.0, 1.1)
        self.assertEqual((out.buttons, out.held), ([], []))

    def test_probs_semantics_identical_for_sequence_source(self):
        """probs[i] > cut drives the same decision whatever produced probs."""
        c = core(button_source=FakeSeqSource(), thresh={"SOUTH": 0.2})
        out = c.step(probs_with(SOUTH=0.3, EAST=0.45), 0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["SOUTH"])


class TestButtonThresholdMap(unittest.TestCase):
    """T-128 wired path: CoreConfig.thresh is the optional per-button map a
    --button-thresholds file feeds through button_thresholds.load. With no
    map the decision is byte-identical to the hard-coded 0.5; a token
    outside the 21-action vocabulary is a hard error, never a silent no-op.
    """

    def test_no_map_default_unchanged(self):
        c = core()
        out = c.step(probs_with(SOUTH=0.3, EAST=0.6, LEFT_TRIGGER=0.4),
                     0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["EAST"])        # 0.3 / 0.4 stay under 0.5
        self.assertEqual(out.lt, 0)

    def test_map_applied(self):
        c = core(thresh={"SOUTH": 0.2, "LEFT_TRIGGER": 0.2})
        out = c.step(probs_with(SOUTH=0.3, EAST=0.45, LEFT_TRIGGER=0.25),
                     0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["SOUTH"])       # EAST 0.45 < 0.5 fallback
        self.assertEqual(out.lt, 255)

    def test_map_keeps_button_threshold_fallback(self):
        c = core(thresh={"SOUTH": 0.2}, button_threshold=0.7)
        out = c.step(probs_with(SOUTH=0.3, EAST=0.6), 0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["SOUTH"])       # EAST 0.6 < 0.7 fallback

    def test_unknown_token_in_map_rejected(self):
        with self.assertRaises(ValueError):
            core(thresh={"SOTUH": 0.3})                # typo must fail closed

    def test_file_to_core_wired_path(self):
        doc = {"schema_version": 1, "thresholds": {"SOUTH": 0.2},
               "default": 0.5, "source": "test"}
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                        encoding="utf-8")
        with f:
            json.dump(doc, f)
        spec = bt.load(f.name)                          # file -> validated map
        c = core(thresh=dict(spec.thresholds), button_threshold=spec.default)
        out = c.step(probs_with(SOUTH=0.3, EAST=0.45), 0.0, 0.0, 1.0)
        self.assertEqual(out.buttons, ["SOUTH"])

    def test_unknown_token_in_file_rejected(self):
        # the loader raises before a bogus name can ever reach CoreConfig
        doc = {"schema_version": 1, "thresholds": {"SOTUH": 0.3}}
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                        encoding="utf-8")
        with f:
            json.dump(doc, f)
        with self.assertRaises(ValueError):
            bt.load(f.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
