"""RED-first tests for the sprint assist (T-134).

Measured on the 180 s live GRU round (out/fc/live_20261103_gru2/probs.jsonl):
RIGHT_TRIGGER mean 0.000 and max 0.000 — the policy NEVER sprints, so the bot
jogs after every loose ball while the opponent runs. The keyboard data barely
contains sprint holds, so imitation cannot learn it; the rule layer must.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHASE = {"mode": "attack", "attack_dir": 1,
         "marker": {"x": 0.40, "y": 0.50}, "ball": {"x": 0.70, "y": 0.50},
         "reason": "chase_ball"}
ON_BALL = {"mode": "attack", "attack_dir": 1,
           "marker": {"x": 0.69, "y": 0.50}, "ball": {"x": 0.70, "y": 0.50},
           "reason": "on_target"}
IDLE = {"mode": "idle", "attack_dir": 0, "marker": None, "ball": None,
        "reason": "no_marker"}


class FakeOverlay:
    def __init__(self, movement):
        self.movement = movement

    def step(self, now_s, bc_buttons=(), bc_held=(), bc_lstick=(0.0, 0.0), **kw):
        return {"type": "overlay", "applied": False, "buttons": list(bc_buttons),
                "lstick": list(bc_lstick), "lstick_applied": False,
                "movement": self.movement, "defense": None, "setpiece": None,
                "src": "bc", "reason": "idle"}


def build(movement, **cfg):
    import numpy as np
    import play_core as pc
    core = pc.PlayCore(pc.CoreConfig(**cfg), overlay=FakeOverlay(movement))
    return core, np.zeros(len(pc.BUTTON_ACTION_TOKENS), dtype="float32")


class SprintAssistTest(unittest.TestCase):
    def test_default_off(self):
        core, probs = build(CHASE)
        self.assertEqual(core.step(probs, 0.0, 0.0, now_s=0.0).rt, 0)

    def test_sprints_while_chasing(self):
        core, probs = build(CHASE, sprint_assist=True)
        self.assertEqual(core.step(probs, 0.0, 0.0, now_s=0.0).rt, 255)

    def test_no_sprint_when_on_the_ball(self):
        core, probs = build(ON_BALL, sprint_assist=True)
        self.assertEqual(core.step(probs, 0.0, 0.0, now_s=0.0).rt, 0)

    def test_no_sprint_when_movement_idle(self):
        core, probs = build(IDLE, sprint_assist=True)
        self.assertEqual(core.step(probs, 0.0, 0.0, now_s=0.0).rt, 0)

    def test_sprint_does_not_add_buttons(self):
        core, probs = build(CHASE, sprint_assist=True)
        self.assertEqual(core.step(probs, 0.0, 0.0, now_s=0.0).buttons, [])


if __name__ == "__main__":
    unittest.main()
