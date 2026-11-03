"""RED-first tests for the attack assist (T-133).

Live evidence (20261103, GRU live run): the policy's shot button EAST exceeded
0.4 on only 4.7% of ticks and other buttons (LT/RT/LB) were ~0 — the imitation
data simply does not contain enough shots. So the bot holds the ball and passes
sideways. The assist fires EAST itself when the controlled player actually has
the ball in the attacking half, with a cooldown so it cannot machine-gun.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class FakeOverlay:
    """Minimal stand-in: echoes BC buttons, owns nothing, reports movement."""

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
    on = CoreConfigShim(pc, **cfg)
    core = pc.PlayCore(on, overlay=FakeOverlay(movement))
    return pc, core, np.zeros(len(pc.BUTTON_ACTION_TOKENS), dtype="float32")


def CoreConfigShim(pc, **cfg):
    return pc.CoreConfig(**cfg)


MOVEMENT_ATTACK = {"mode": "attack", "attack_dir": 1,
                   "marker": {"x": 0.70, "y": 0.50}, "ball": {"x": 0.72, "y": 0.50}}
MOVEMENT_DEFEND = {"mode": "defend", "attack_dir": 1,
                   "marker": {"x": 0.42, "y": 0.50}, "ball": {"x": 0.45, "y": 0.50}}
MOVEMENT_MIDFIELD = {"mode": "attack", "attack_dir": 1,
                     "marker": {"x": 0.55, "y": 0.50}, "ball": {"x": 0.57, "y": 0.50}}


class AttackAssistTest(unittest.TestCase):
    def test_default_off(self):
        pc, core, probs = build(MOVEMENT_ATTACK)
        cmd = core.step(probs, 0.0, 0.0, now_s=0.0)
        self.assertNotIn("EAST", cmd.buttons)

    def test_shoots_when_holding_the_ball_in_attacking_half(self):
        pc, core, probs = build(MOVEMENT_ATTACK, attack_assist=True, shot_dist=0.10)
        cmd = core.step(probs, 0.0, 0.0, now_s=0.0)
        self.assertIn("EAST", cmd.buttons)

    def test_does_not_shoot_from_own_half(self):
        pc, core, probs = build(MOVEMENT_DEFEND, attack_assist=True, shot_dist=0.10)
        cmd = core.step(probs, 0.0, 0.0, now_s=0.0)
        self.assertNotIn("EAST", cmd.buttons)

    def test_cooldown_blocks_the_second_shot(self):
        # btn_min_hold=1: min-hold would legitimately keep EAST down for one extra
        # frame and mask the cooldown check we are testing here.
        pc, core, probs = build(MOVEMENT_ATTACK, attack_assist=True, shot_dist=0.10,
                                shot_gap_s=1.5, btn_min_hold=1)
        first = core.step(probs, 0.0, 0.0, now_s=0.0)
        second = core.step(probs, 0.0, 0.0, now_s=0.4)
        third = core.step(probs, 0.0, 0.0, now_s=1.6)
        self.assertIn("EAST", first.buttons)
        self.assertNotIn("EAST", second.buttons)
        self.assertIn("EAST", third.buttons)

    def test_no_shot_from_midfield(self):
        pc, core, probs = build(MOVEMENT_MIDFIELD, attack_assist=True, shot_dist=0.10)
        cmd = core.step(probs, 0.0, 0.0, now_s=0.0)
        self.assertNotIn("EAST", cmd.buttons)

    def test_no_ball_contact_no_shot(self):
        mov = {"mode": "attack", "attack_dir": 1,
               "marker": {"x": 0.70, "y": 0.50}, "ball": {"x": 0.95, "y": 0.90}}
        pc, core, probs = build(mov, attack_assist=True, shot_dist=0.10)
        cmd = core.step(probs, 0.0, 0.0, now_s=0.0)
        self.assertNotIn("EAST", cmd.buttons)


if __name__ == "__main__":
    unittest.main()
