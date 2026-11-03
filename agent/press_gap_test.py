"""RED-first tests for per-button press cooldowns (T-131).

Live evidence 20261103: with SOUTH threshold at 0.5 the champion still fires
SOUTH on 75% of frames (158/211), which in defence means a constant
player-switch/pass spam — the bot never settles on the man it is steering.
A per-button minimum gap between rising edges fixes that without touching the
model or the thresholds.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _core(**kw):
    import play_core
    from play_core import ACTIVE_IDS, CoreConfig, PlayCore
    cfg = CoreConfig(**kw)
    return play_core, ACTIVE_IDS, PlayCore(cfg)


def _probs(**on):
    import numpy as np
    import play_core as pc
    v = np.zeros(len(pc.BUTTON_ACTION_TOKENS), dtype="float32")
    for name, p in on.items():
        v[pc.BUTTON_ACTION_TOKENS.index(name)] = p
    return v


class PressGapTest(unittest.TestCase):
    def test_default_is_unchanged(self):
        pc, ids, core = _core()
        p = _probs(SOUTH=0.9)
        seen = []
        for i in range(5):
            cmd = core.step(p, 0.0, 0.0, now_s=i / 10.0)
            seen.append("SOUTH" in cmd.buttons)
        self.assertEqual(seen, [True] * 5, "no gap configured => every frame fires")

    def test_gap_suppresses_repeat_presses(self):
        pc, ids, core = _core(press_gap={"SOUTH": 1.0})
        p = _probs(SOUTH=0.9)
        seen = []
        for i in range(6):                    # 0.0 .. 0.5 s at 10 fps
            cmd = core.step(p, 0.0, 0.0, now_s=i / 10.0)
            seen.append("SOUTH" in cmd.buttons)
        self.assertEqual(seen, [True, False, False, False, False, False],
                         "hold-down must not re-fire inside the gap")

    def test_gap_lets_the_next_press_through_after_it_expires(self):
        pc, ids, core = _core(press_gap={"SOUTH": 1.0})
        p = _probs(SOUTH=0.9)
        first = core.step(p, 0.0, 0.0, now_s=0.0)
        inside = core.step(p, 0.0, 0.0, now_s=0.5)
        after = core.step(p, 0.0, 0.0, now_s=1.1)
        self.assertIn("SOUTH", first.buttons)
        self.assertNotIn("SOUTH", inside.buttons)
        self.assertIn("SOUTH", after.buttons)

    def test_gap_is_per_button(self):
        pc, ids, core = _core(press_gap={"SOUTH": 1.0})
        p = _probs(SOUTH=0.9, EAST=0.9)
        a = core.step(p, 0.0, 0.0, now_s=0.0)
        b = core.step(p, 0.0, 0.0, now_s=0.1)
        self.assertIn("EAST", a.buttons)
        self.assertIn("EAST", b.buttons, "EAST has no gap => keeps firing")
        self.assertNotIn("SOUTH", b.buttons)

    def test_unknown_token_in_gap_map_is_rejected(self):
        with self.assertRaises(ValueError):
            _core(press_gap={"SOTUH": 1.0})


if __name__ == "__main__":
    unittest.main()
