"""Unit tests for agent/overlay_extract/core.py (T-117).

All synthetic -- fixtures are generated in-process (equivalent semantics to the
upstream pytest conftest fixture_video): a deterministic 96-frame synthetic
overlay video + calibrated profile + known-state reference. No real video, no
game, no rights-restricted footage. Stdlib unittest only:

    .venv/Scripts/python.exe -m unittest agent.overlay_extract.core_test -v
    .venv/Scripts/python.exe agent/overlay_extract/core_test.py

``build_fixture``/``measured`` are shared with the sibling *_test modules.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

try:
    from agent.overlay_extract.core import (AXES, BUTTONS, UNKNOWN, Extractor,
                                            empty_sample, mask_hsv,
                                            temporal_events, validate_profile)
    from agent.overlay_extract.storage import atomic_json, write_jsonl
except ImportError:  # discovered as overlay_extract.* (agent/ on sys.path)
    from overlay_extract.core import (AXES, BUTTONS, UNKNOWN, Extractor,  # type: ignore
                                      empty_sample, mask_hsv,
                                      temporal_events, validate_profile)
    from overlay_extract.storage import atomic_json, write_jsonl  # type: ignore


def build_fixture(root: Path, with_video: bool = True) -> dict:
    """Deterministic synthetic overlay fixture (port of upstream conftest).

    96 frames of a 640x360 synthetic scene with a controller overlay drawn at
    [180:350, 300:620] (shifts -20 px at frame 32, fully occluded at frame 20),
    a calibrated profile JSON, a known-state reference.jsonl and (optionally)
    a variable-frame-rate ffv1 .mkv. Frame cadence alternates 17/33 ms so
    timestamps can never be confused with a fixed-rate index*FPS.
    """
    root.mkdir(parents=True, exist_ok=True)
    profile = {
        "id": "synthetic-xbox-fixture", "layout": "xbox360", "calibrated": True, "synthetic_fixture": True,
        "roi": [300, 180, 320, 170], "deadzone": .08, "overlay_delay_ms": 0, "delay_measured": True,
        "mapping_version": "synthetic-physical-v1",
        "buttons": {b: {"roi": box, "pressed_hsv": [[170, 150, 150], [10, 255, 255]], "released_hsv": [[0, 0, 60], [179, 30, 100]], "min_fraction": .9, "margin": .5} for b, box in {"A": [240, 25, 16, 16], "B": [270, 25, 16, 16], "LB": [20, 20, 18, 12], "LT": [20, 37, 18, 12]}.items()},
        "sticks": {side: {"roi": [cx-43, cy-43, 86, 86], "center": [cx, cy], "radius": 35, "marker_hsv": [[50, 200, 180], [70, 255, 255]], "min_area": 8, "max_area": 100, "min_circularity": .5, "amplitude_visible": True, "amplitude_evidence": "Synthetic test generator knows exact marker position; NOT real-video evidence."} for side, cx, cy in [("left", 85, 95), ("right", 200, 90)]},
        "triggers": {"right": {"mode": "analog", "roi": [235, 135, 50, 8], "axis": "horizontal", "reverse": False, "fill_hsv": [[25, 200, 180], [35, 255, 255]], "background_hsv": [[0, 0, 60], [179, 30, 100]], "min_coverage": .99, "pressed_threshold": .05, "analog_evidence": "Known test bar endpoints only"}},
        "anchor": {"template_path": "anchor.png", "offset": [140, 5], "min_score": .98, "scales": [1.0]},
    }
    anchor = np.zeros((19, 31, 3), dtype=np.uint8)
    for y in range(19):
        for x in range(31):
            anchor[y, x] = (235, 225, 215) if ((x//3 + y//4) % 2) else (20, 35, 48)
    cv2.imwrite(str(root / "anchor.png"), anchor)
    atomic_json(root / "profile.json", profile)
    frames, timestamps, reference = [], [], []
    pts = 0
    previous = None
    for i in range(96):
        image = np.full((360, 640, 3), (60, 45, 30), dtype=np.uint8)
        cv2.putText(image, "SYNTHETIC TEST - NOT FC ONLINE", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, .62, (175, 185, 195), 1)
        dx = 0 if i < 32 else -20
        overlay = image[180:350, 300+dx:620+dx]
        overlay[:] = (30, 35, 40)
        overlay[5:24, 140:171] = anchor
        truth = empty_sample("fixture", "known-generator", pts, i, profile, f"fixture/{i}.png")
        truth["validity_mask"]["overlay"] = True
        for b, config in profile["buttons"].items():
            pressed = i == 1 if b in ("A", "B") else 1 <= i <= 8 if b == "LB" else 10 <= i <= 15
            x, y, w, h = config["roi"]
            overlay[y:y+h, x:x+w] = (0, 0, 255) if pressed else (75, 75, 75)
            truth["button_states"][b] = "PRESSED" if pressed else "RELEASED"
            truth["validity_mask"][b] = True
            truth["field_confidence"][b] = 1.0
        for side in ("left", "right"):
            angle = math.radians(37 if i == 8 and side == "left" else (i*11 if side == "left" else 270-i*17))
            magnitude = 0 if i < 4 else .8
            x, y = magnitude*math.cos(angle), magnitude*math.sin(angle)
            center = profile["sticks"][side]["center"]
            cv2.circle(overlay, (round(center[0]+35*x), round(center[1]+35*y)), 4, (0, 255, 0), -1)
            truth[f"{side}_stick_x"], truth[f"{side}_stick_y"] = x, y
            truth[f"{side}_stick_magnitude"], truth[f"{side}_stick_angle"] = magnitude, math.degrees(angle)%360 if magnitude else None
            truth[f"{side}_stick_neutral"] = magnitude <= .08
            truth["validity_mask"][f"{side}_stick_x"] = truth["validity_mask"][f"{side}_stick_y"] = True
        bar = overlay[135:143, 235:285]
        bar[:] = (75, 75, 75)
        fill = i % 51
        bar[:, :fill] = (0, 255, 255)
        truth["right_trigger"], truth["right_trigger_mode"] = fill/50, "analog"
        truth["button_states"]["RT"] = "PRESSED" if fill/50 > .05 else "RELEASED"
        truth["validity_mask"]["RT"] = truth["validity_mask"]["right_trigger"] = True
        truth["left_trigger"] = float(truth["button_states"]["LT"] == "PRESSED")
        truth["left_trigger_mode"] = "binary"
        truth["validity_mask"]["left_trigger"] = True
        if i == 20:
            overlay[:] = (0, 0, 0)
            truth = empty_sample("fixture", "known-generator", pts, i, profile, f"fixture/{i}.png")
        temporal_events(previous, truth)
        previous = truth
        frames.append(image)
        timestamps.append(pts)
        reference.append(truth)
        pts += 17 if i % 2 == 0 else 33
    write_jsonl(root / "reference.jsonl", reference)
    fixture = {"root": root, "profile_path": root / "profile.json", "profile": profile,
               "frames": frames, "timestamps": timestamps, "reference": root / "reference.jsonl"}
    if with_video:
        video = root / "synthetic-vfr.mkv"
        with av.open(str(video), "w", format="matroska") as output:
            stream = output.add_stream("ffv1", rate=60)
            stream.width, stream.height, stream.pix_fmt = 640, 360, "bgr0"
            stream.time_base = Fraction(1, 1000)
            stream.codec_context.time_base = Fraction(1, 1000)
            for image, pts in zip(frames, timestamps):
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = pts, Fraction(1, 1000)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        fixture["video"] = video
    return fixture


def measured(fixture: dict, index: int) -> dict:
    p = fixture["profile"]
    return Extractor(p, fixture["root"]).read(
        fixture["frames"][index],
        empty_sample("fixture", "test", fixture["timestamps"][index], index, p, f"{index}.jpg"))


class TestEmptySample(unittest.TestCase):
    def test_absent_buttons_and_axes_are_unknown(self):
        row = empty_sample("v", "s", 100, 3, {}, None)
        self.assertEqual(set(row["button_states"].values()), {UNKNOWN})
        self.assertTrue(all(row[a] is None for a in AXES))
        self.assertTrue(all(v is False for v in row["validity_mask"].values()))
        self.assertIsNone(row["overlay_delay_ms"])
        self.assertFalse(row["validity_mask"]["synchronization"])

    def test_overlay_delay_measured_vs_not(self):
        base = {"calibrated": True}
        measured_delay = empty_sample("v", "s", 100, 0, {**base, "delay_measured": True, "overlay_delay_ms": 25}, None)
        self.assertEqual(measured_delay["overlay_delay_ms"], 25)
        self.assertEqual(measured_delay["timestamp_ms"], 75)          # corrected PTS
        self.assertEqual(measured_delay["source_timestamp_ms"], 100)
        self.assertFalse(measured_delay["validity_mask"]["synchronization"])  # nonzero lag unaligned
        zero = empty_sample("v", "s", 100, 0, {**base, "delay_measured": True, "overlay_delay_ms": 0}, None)
        self.assertTrue(zero["validity_mask"]["synchronization"])
        unmeasured = empty_sample("v", "s", 100, 0, {**base, "delay_measured": False, "overlay_delay_ms": 25}, None)
        self.assertIsNone(unmeasured["overlay_delay_ms"])
        self.assertFalse(unmeasured["validity_mask"]["synchronization"])

    def test_hsv_wraparound_red(self):
        # Hue wraps at 179->0 in OpenCV; a red band must still mask correctly.
        image = np.full((10, 10, 3), (0, 0, 255), dtype=np.uint8)
        mask = mask_hsv(image, [[170, 150, 150], [10, 255, 255]])
        self.assertGreater(float(np.mean(mask > 0)), .9)
        grey = np.full((10, 10, 3), (75, 75, 75), dtype=np.uint8)
        self.assertEqual(float(np.mean(mask_hsv(grey, [[170, 150, 150], [10, 255, 255]]) > 0)), 0.0)


class TestExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_button_recognition_on_observed_pixels(self):
        released, pressed = measured(self.fixture, 0), measured(self.fixture, 1)
        self.assertEqual(released["button_states"]["A"], "RELEASED")
        self.assertEqual(pressed["button_states"]["A"], "PRESSED")
        self.assertEqual(pressed["button_states"]["LB"], "PRESSED")
        self.assertEqual(pressed["button_states"]["GUIDE"], UNKNOWN)

    def test_occlusion_never_becomes_released(self):
        row = measured(self.fixture, 20)
        self.assertFalse(row["validity_mask"]["overlay"])
        self.assertTrue(all(v == UNKNOWN for v in row["button_states"].values()))
        self.assertIsNone(row["left_trigger"])
        self.assertIsNone(row["right_trigger"])

    def test_continuous_37_degree_analog_not_eight_directions(self):
        row = measured(self.fixture, 8)
        x, y = row["left_stick_x"], row["left_stick_y"]
        self.assertAlmostEqual(x, .8*math.cos(math.radians(37)), delta=.03)
        self.assertAlmostEqual(y, .8*math.sin(math.radians(37)), delta=.03)
        self.assertAlmostEqual(row["left_stick_angle"], 37, delta=3)
        self.assertGreater(abs(x-y), .1)

    def test_right_stick_independent(self):
        row = measured(self.fixture, 8)
        self.assertIsNotNone(row["right_stick_x"])
        self.assertIsNotNone(row["right_stick_y"])
        self.assertGreater(abs(row["left_stick_x"]-row["right_stick_x"]), .2)

    def test_direction_only_does_not_invent_magnitude(self):
        p = copy.deepcopy(self.fixture["profile"])
        p["sticks"]["left"]["amplitude_visible"] = False
        row = Extractor(p, self.fixture["root"]).read(
            self.fixture["frames"][8], empty_sample("v", "s", 200, 8, p, None))
        self.assertIsNone(row["left_stick_x"])
        self.assertIsNone(row["left_stick_magnitude"])
        self.assertIsNotNone(row["left_stick_angle"])
        self.assertFalse(row["validity_mask"]["left_stick_x"])

    def test_trigger_precision_is_explicit(self):
        row = measured(self.fixture, 10)
        self.assertEqual(row["left_trigger"], 1)
        self.assertEqual(row["left_trigger_mode"], "binary")
        self.assertEqual(row["right_trigger_mode"], "analog")
        self.assertAlmostEqual(row["right_trigger"], .2, delta=.001)

    def test_known_empty_trigger_is_zero(self):
        row = measured(self.fixture, 0)
        self.assertEqual(row["right_trigger"], 0)
        self.assertTrue(row["validity_mask"]["right_trigger"])

    def test_overlay_tracks_displacement(self):
        extractor = Extractor(self.fixture["profile"], self.fixture["root"])
        first, _ = extractor.detector.locate(self.fixture["frames"][0])
        moved, score = extractor.detector.locate(self.fixture["frames"][35])
        self.assertEqual(first[0], 300)
        self.assertEqual(moved[0], 280)
        self.assertGreater(score, .98)

    def test_invalid_profile_cannot_be_promoted(self):
        p = copy.deepcopy(self.fixture["profile"])
        p["sticks"]["left"].pop("amplitude_evidence")
        with self.assertRaisesRegex(ValueError, "amplitude"):
            validate_profile(p)


class TestTemporalEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fixture = build_fixture(Path(cls._tmp.name) / "fixture", with_video=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_short_press_and_simultaneous_events(self):
        rows = [measured(self.fixture, i) for i in range(4)]
        for before, after in zip(rows, rows[1:]):
            temporal_events(before, after)
        events = rows[1]["button_events"]
        self.assertEqual({e["button"] for e in events}, {"A", "B", "LB"})
        self.assertEqual(len({e["group_id"] for e in events}), 1)
        self.assertEqual(events[0]["timestamp_ms"], 17)
        self.assertEqual(events[0]["uncertainty_ms"], 17)

    def test_unknown_gap_cannot_invent_release(self):
        a, gap, b = [measured(self.fixture, i) for i in (1, 20, 21)]
        temporal_events(a, gap)
        temporal_events(gap, b)
        self.assertFalse(gap["button_events"])
        self.assertFalse(b["button_events"])

    def test_nonmonotonic_states_fail(self):
        a, b = measured(self.fixture, 1), measured(self.fixture, 0)
        with self.assertRaisesRegex(ValueError, "Non-monotonic"):
            temporal_events(a, b)


if __name__ == "__main__":
    unittest.main()
