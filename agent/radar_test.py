"""Unit tests for agent/radar.py pick_ball + BallPicker (job fcp0 D-31 pick_ball fix).

Fixtures model the two confirmed static pitch-mark artifacts:
  A) T1-r2 PNG evidence: grey pitch-mark (0.4742, 0.1162), area 5-7, rgb ~143,160,130,
     won over the real ball (area ~8-12, bright white) on smallest-area.
  B) s3dc1 radar.jsonl: bit-identical static marks (0.085,0.6651) x1067,
     (0.1806,0.5424) x823, (0.4742,0.107) x388 at area 8, rgb ~165,175,150.

    .venv/Scripts/python.exe -m unittest agent.radar_test -v   (from repo root)
    .venv/Scripts/python.exe agent/radar_test.py               (or directly)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> agent.* import
sys.path.insert(0, str(Path(__file__).resolve().parent))      # agent/ -> flat import

try:
    from agent import radar
except ImportError:  # direct run from agent/
    import radar


def blob(x, y, area, r=200, g=200, b=200, cls="own"):
    return {"x": x, "y": y, "area": area, "r": r, "g": g, "b": b, "cls": cls}


def player(i):
    """A normal own-team dot: big area, bright white ring."""
    return blob(0.05 + 0.07 * i, 0.15 + 0.11 * i, 24, 200, 205, 195)


def grey_mark(x, y, area=6):
    """T1-r2 pitch-mark signature: small, grey-green, never saturated."""
    return blob(x, y, area, 143, 160, 130)


def s3dc1_mark(x, y, area=8):
    """s3dc1 pitch-mark signature: area ~8, washed grey-green.

    T-136 raised the pickable floor to the bright tier (min-rgb >= 165), so the
    temporal tests use a mark that *is* bright enough to be a candidate -- that
    is the only way to exercise rejection of a stationary-but-plausible dot.
    """
    return blob(x, y, area, 172, 180, 166)


def ball_blob(x, y, area=10, rgb=(225, 230, 220)):
    """The real ball: bright saturated white, player-band area (rgb tunable)."""
    return blob(x, y, area, *rgb)


def dim_ball(x, y, area=11):
    """A washed-out ball detection: just above the bright floor (min-rgb ~166),
    larger than a mark -- only temporal/tracking rules can prefer it over a mark."""
    return blob(x, y, area, 174, 180, 168)


def frame(*extra):
    """A sane radar blob list: enough own blobs for the median band."""
    return [player(1), player(2), player(3), player(4), player(5), *extra]


class TestPickBallStateless(unittest.TestCase):
    """Per-frame pick_ball: size floor + brightness tier (fixture A / T1-r2)."""

    def test_fixture_a_grey_mark_loses_to_bright_ball(self):
        """T1-r2 artifact: area-6 grey mark at (0.4742,0.1162) must NOT win over
        a real bright ball elsewhere."""
        blobs = frame(grey_mark(0.4742, 0.1162, area=6), ball_blob(0.62, 0.45, area=10))
        pick = radar.pick_ball(blobs)
        self.assertIsNotNone(pick)
        self.assertAlmostEqual(pick["x"], 0.62)
        self.assertAlmostEqual(pick["y"], 0.45)

    def test_size_floor_rejects_small_grey_blob(self):
        """Area 5-7 grey blobs (pitch marks) are below the size floor.

        T-136: a washed grey blob above the floor is no longer a fallback pick
        either -- live data showed that fallback locking a static mark for 53%
        of a round. Only the bright tier is pickable now.
        """
        blobs = frame(grey_mark(0.4742, 0.1162, area=7),
                      blob(0.3, 0.6, 9, 160, 170, 150))
        self.assertIsNone(radar.pick_ball(blobs))
        blobs.append(ball_blob(0.3, 0.6, area=9))
        self.assertAlmostEqual(radar.pick_ball(blobs)["x"], 0.3)

    def test_tiny_saturated_blob_is_still_ball(self):
        """A *saturated white* speck < area 8 survives the floor -- the real ball
        washes to area ~5 on 256px frames (s3dc1 i=500: rgb 252,252,247)."""
        blobs = frame(blob(0.62, 0.45, 5, 252, 252, 247))
        pick = radar.pick_ball(blobs)
        self.assertIsNotNone(pick)
        self.assertAlmostEqual(pick["x"], 0.62)

    def test_brightness_tier_prefers_white_over_grey(self):
        """Two band candidates: the grey-green one (min-rgb ~150) must lose to a
        saturated-white one even when the grey one is smaller."""
        blobs = frame(grey_mark(0.4, 0.5, area=8), ball_blob(0.6, 0.5, area=11))
        pick = radar.pick_ball(blobs)
        self.assertAlmostEqual(pick["x"], 0.6)

    def test_none_when_no_candidates(self):
        self.assertIsNone(radar.pick_ball(frame()))
        self.assertIsNone(radar.pick_ball([]))
        self.assertIsNone(radar.pick_ball([player(1), player(2)]))  # <4 own blobs


class TestBallPickerTemporal(unittest.TestCase):
    """BallPicker: temporal rejection of static/fixture positions (fixture B / s3dc1)."""

    def picker(self):
        return radar.BallPicker()

    def test_fixture_b_static_mark_rejected_after_3_frames(self):
        """s3dc1 pattern: mark bit-identical >=3 consecutive frames -> dropped;
        the moving ball keeps getting picked."""
        mk = s3dc1_mark(0.1806, 0.5424, area=8)
        p = self.picker()
        picks = []
        for k in range(6):
            ball = ball_blob(0.5 + 0.02 * k, 0.4 + 0.01 * k, area=10)
            picks.append(p.pick(frame(mk, ball), t=0.1 * k))
        # frames 1-2 may leak the mark while history builds
        for k, pick in enumerate(picks[2:], start=2):
            self.assertIsNotNone(pick, f"frame {k}: expected a pick")
            self.assertNotAlmostEqual(pick["x"], 0.1806,
                                      msg=f"frame {k}: static mark still picked")
            self.assertAlmostEqual(pick["x"], 0.5 + 0.02 * k)

    def test_static_only_candidate_returns_none(self):
        """When the mark is the only candidate and it is static -> None,
        never the artifact."""
        mk = s3dc1_mark(0.1806, 0.5424, area=8)
        p = self.picker()
        picks = [p.pick(frame(mk), t=0.1 * k) for k in range(5)]
        self.assertIsNone(picks[-1])

    def test_moving_ball_never_rejected(self):
        """A ball changing position every frame must survive the static rules."""
        p = self.picker()
        picks = [p.pick(frame(ball_blob(0.3 + 0.02 * k, 0.5, area=10)), t=0.1 * k)
                 for k in range(10)]
        for k, pick in enumerate(picks):
            self.assertIsNotNone(pick, f"frame {k}")
            self.assertAlmostEqual(pick["x"], 0.3 + 0.02 * k)

    def test_flickering_mark_rejected_cumulatively(self):
        """A mark that drops out and returns (detection flicker) still counts
        toward the fixture rule -- >=4 sightings in the window -> rejected."""
        mk = s3dc1_mark(0.1806, 0.5424, area=8)
        p = self.picker()
        picks = []
        for k in range(8):
            # dim+large ball moving a little: mark wins whenever eligible
            blobs = frame(dim_ball(0.5 + 0.02 * k, 0.4))
            if k != 2:          # mark absent on frame 2 -> breaks 'consecutive'
                blobs.append(mk)
            picks.append(p.pick(blobs, t=0.1 * k))
        last = picks[-1]
        self.assertIsNotNone(last)
        self.assertNotAlmostEqual(last["x"], 0.1806,
                                  msg="flickering mark still picked cumulatively")

    def test_tracking_prefers_blob_near_previous_pick(self):
        """Prior position: when two moving candidates exist, prefer the one near
        the previous ball position (ball does not teleport)."""
        p = self.picker()
        p.pick(frame(dim_ball(0.5, 0.5)), t=0.0)
        # next frame: ball moved a little; a smaller distractor far away appears
        far = blob(0.9, 0.9, 8, 176, 180, 168)
        pick = p.pick(frame(dim_ball(0.55, 0.5), far), t=0.1)
        self.assertIsNotNone(pick)
        self.assertAlmostEqual(pick["x"], 0.55)

    def test_track_forgotten_after_gap(self):
        """After a long gap (goal kick / replay cut) free selection resumes:
        the far-away smallest candidate may win again."""
        p = self.picker()
        p.pick(frame(dim_ball(0.5, 0.5)), t=0.0)
        pick = p.pick(frame(dim_ball(0.55, 0.5),
                            blob(0.9, 0.9, 8, 176, 180, 168)), t=10.0)
        self.assertIsNotNone(pick)
        self.assertAlmostEqual(pick["x"], 0.9)   # smallest-area rule, track expired

    def test_reset_clears_history(self):
        mk = s3dc1_mark(0.1806, 0.5424, area=8)
        p = self.picker()
        for k in range(4):
            p.pick(frame(mk), t=0.1 * k)   # mark becomes static
        p.reset()
        pick = p.pick(frame(mk), t=0.5)
        # after reset the mark is seen fresh -> pickable again (grace period)
        self.assertIsNotNone(pick)


class TestPickBallBackwardCompat(unittest.TestCase):
    def test_pick_ball_signature_unchanged(self):
        """pick_ball(blobs) still works stateless and returns a dict|None."""
        pick = radar.pick_ball(frame(ball_blob(0.6, 0.6, area=10)))
        self.assertIsInstance(pick, dict)
        self.assertIn("x", pick)


if __name__ == "__main__":
    unittest.main(verbosity=2)
