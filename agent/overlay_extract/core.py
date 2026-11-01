"""Calibrated visual measurements only; never infer controls from gameplay.

Coordinates are continuous, x right, y down (overlay/image convention).
Confidence is an evidence/segmentation score, NOT a calibrated statistical
probability. Every unobserved field stays UNKNOWN/None with a False
validity mask — nothing is silently coerced to a released/zeroed state.

Adapted for T-117 from the staged ``tools/fcdata/core.py``: the emitted
``label_source`` uses the NitroGen ledger vocabulary ``overlay_observed``
(docs/DATA_SOURCE_LEDGER.md), not the upstream ``observed_overlay``.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np

BUTTONS = ("A", "B", "X", "Y", "LB", "RB", "LT", "RT", "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "L3", "R3", "BACK", "START", "GUIDE")
AXES = ("left_stick_x", "left_stick_y", "right_stick_x", "right_stick_y")
UNKNOWN = "UNKNOWN"

def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def config_digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

def crop(image: np.ndarray, box: list[float]) -> np.ndarray | None:
    if len(box) != 4 or any(not math.isfinite(float(x)) for x in box):
        return None
    x, y, w, h = (int(round(v)) for v in box)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        return None
    return image[y:y+h, x:x+w]

def mask_hsv(image: np.ndarray, bounds: list[list[int]]) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low, high = np.array(bounds[0], dtype=np.uint8), np.array(bounds[1], dtype=np.uint8)
    if low[0] <= high[0]:
        return cv2.inRange(hsv, low, high)
    # Support colors straddling OpenCV's hue wrap (e.g. red).
    a, b = low.copy(), high.copy()
    a[0], b[0] = 0, 179
    return cv2.bitwise_or(cv2.inRange(hsv, a, high), cv2.inRange(hsv, low, b))

def empty_sample(video_id: str, session_id: str, pts_ms: float, index: int, profile: dict, frame_path: str | None) -> dict:
    measured = bool(profile.get("delay_measured", False))
    delay = float(profile.get("overlay_delay_ms", 0)) if measured else 0.0
    return {
        "video_id": video_id, "session_id": session_id,
        "timestamp_ms": pts_ms - delay, "source_timestamp_ms": pts_ms,
        "frame_timestamp_ms": pts_ms, "frame_index": index, "frame_path": frame_path,
        "observation_frame_index": index, "controller_layout_id": profile.get("id", profile.get("layout", "unknown")),
        "button_states": {b: UNKNOWN for b in BUTTONS}, "button_events": [], "motion_events": [],
        **{a: None for a in AXES},
        "left_stick_angle": None, "left_stick_magnitude": None, "left_stick_neutral": None,
        "right_stick_angle": None, "right_stick_magnitude": None, "right_stick_neutral": None,
        "left_trigger": None, "right_trigger": None,
        "left_trigger_mode": "unknown", "right_trigger_mode": "unknown",
        "skill_tags": [], "label_source": "synthetic_test" if profile.get("synthetic_fixture") else "overlay_observed",
        "confidence": 0.0, "field_confidence": {},
        "validity_mask": {**{b: False for b in BUTTONS}, **{a: False for a in AXES}, "left_trigger": False, "right_trigger": False, "overlay": False, "synchronization": measured and delay == 0},
        "mapping_version": profile.get("mapping_version", "unmapped-physical-v1"),
        "overlay_delay_ms": delay if measured else None,
        "overlay_bbox": None, "tracking_reason": "uncalibrated", "action_trace": [],
        "window_start_ms": None, "window_end_ms": None,
    }

def validate_profile(profile: dict, calibrated: bool = True) -> None:
    if calibrated and not profile.get("calibrated"):
        raise ValueError("Profile is a draft. Calibrate and record visual evidence first.")
    roi = profile.get("roi", [])
    if len(roi) != 4 or min(roi[:2]) < 0 or min(roi[2:]) <= 0:
        raise ValueError("Profile requires a valid [x,y,width,height] ROI.")
    if not 0 <= float(profile.get("deadzone", .08)) <= .5:
        raise ValueError("Deadzone must be within [0, 0.5].")
    if abs(float(profile.get("overlay_delay_ms", 0))) > 5000:
        raise ValueError("Overlay delays >5 seconds require explicit external-source synchronization.")
    if calibrated and not profile.get("anchor", {}).get("template_path"):
        raise ValueError("A stable visual anchor is mandatory; fixed coordinates alone cannot detect occlusion.")
    for name, c in profile.get("buttons", {}).items():
        if name not in BUTTONS or not all(k in c for k in ("roi", "pressed_hsv", "released_hsv")):
            raise ValueError(f"Button {name} needs explicit ROI and both observed color states.")
    for name, c in profile.get("sticks", {}).items():
        if name not in ("left", "right") or not all(k in c for k in ("roi", "center", "radius", "marker_hsv")):
            raise ValueError(f"Stick {name} has incomplete calibration.")
        if float(c["radius"]) <= 0:
            raise ValueError("Stick radius must be positive.")
        if c.get("amplitude_visible") and not c.get("amplitude_evidence"):
            raise ValueError("Analog amplitude needs recorded calibration evidence, not an assumption.")

class OverlayDetector:
    """Track a stable calibrated anchor, search full frame after local tracking loss.

    Multiple registered profiles provide layout recognition. An unseen layout is
    UNKNOWN, not an invitation to infer a bounding box from gameplay.
    """
    def __init__(self, profile: dict, base: Path):
        self.profile = profile
        self.anchor = profile.get("anchor", {})
        p = Path(self.anchor.get("template_path", ""))
        p = p if p.is_absolute() else base / p
        self.template = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.is_file() else None
        if self.template is None or float(np.std(self.template)) < 3:
            raise ValueError("Missing or featureless overlay anchor template.")
        self.template = cv2.cvtColor(self.template, cv2.COLOR_BGR2GRAY)
        self.last: tuple[int, int, float] | None = None

    def locate(self, frame: np.ndarray) -> tuple[list[int] | None, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best = (-1.0, 0, 0, 1.0)
        threshold = float(self.anchor.get("min_score", .92))
        searches = []
        if self.last is not None:
            lx, ly, _ = self.last
            margin = int(self.anchor.get("search_radius", 65))
            x, y = max(0, lx - margin), max(0, ly - margin)
            w, h = min(gray.shape[1]-x, self.template.shape[1] + 2*margin), min(gray.shape[0]-y, self.template.shape[0] + 2*margin)
            searches.append((gray[y:y+h, x:x+w], x, y))
        searches.append((gray, 0, 0))
        for area, ox, oy in searches:
            for scale in self.anchor.get("scales", [1.0]):
                scale = float(scale)
                tw, th = round(self.template.shape[1]*scale), round(self.template.shape[0]*scale)
                if min(tw, th) < 4 or tw > area.shape[1] or th > area.shape[0]:
                    continue
                templ = cv2.resize(self.template, (tw, th), interpolation=cv2.INTER_AREA)
                result = cv2.matchTemplate(area, templ, cv2.TM_CCOEFF_NORMED)
                _, score, _, pos = cv2.minMaxLoc(result)
                if math.isfinite(score) and score > best[0]:
                    best = (score, pos[0]+ox, pos[1]+oy, scale)
            if best[0] >= threshold:
                break
        score, tx, ty, scale = best
        if score < threshold:
            self.last = None
            return None, max(0.0, score)
        offset = self.anchor.get("offset", [0, 0])
        box = [round(tx-offset[0]*scale), round(ty-offset[1]*scale), round(self.profile["roi"][2]*scale), round(self.profile["roi"][3]*scale)]
        if crop(frame, box) is None:
            self.last = None
            return None, 0.0
        self.last = (tx, ty, scale)
        return box, min(1.0, score)

class Extractor:
    def __init__(self, profile: dict, base: Path):
        validate_profile(profile)
        self.profile = profile
        self.detector = OverlayDetector(profile, base)

    @staticmethod
    def button(image: np.ndarray, c: dict) -> tuple[str, float]:
        region = crop(image, c["roi"])
        if region is None:
            return UNKNOWN, 0.0
        pressed = float(np.mean(mask_hsv(region, c["pressed_hsv"]) > 0))
        released = float(np.mean(mask_hsv(region, c["released_hsv"]) > 0))
        threshold, margin = float(c.get("min_fraction", .65)), float(c.get("margin", .2))
        if pressed >= threshold and pressed - released >= margin:
            return "PRESSED", pressed
        if released >= threshold and released - pressed >= margin:
            return "RELEASED", released
        return UNKNOWN, 0.0

    @staticmethod
    def stick(image: np.ndarray, c: dict, deadzone: float) -> dict | None:
        region = crop(image, c["roi"])
        if region is None:
            return None
        mask = mask_hsv(region, c["marker_hsv"])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [q for q in contours if float(c.get("min_area", 5)) <= cv2.contourArea(q) <= float(c.get("max_area", 500))]
        # Two plausible markers are ambiguous; never silently choose one.
        if len(valid) != 1:
            return None
        moments = cv2.moments(valid[0])
        if moments["m00"] == 0:
            return None
        cx = moments["m10"] / moments["m00"] + c["roi"][0]
        cy = moments["m01"] / moments["m00"] + c["roi"][1]
        x, y = (cx-c["center"][0])/float(c["radius"]), (cy-c["center"][1])/float(c["radius"])
        magnitude = math.hypot(x, y)
        if magnitude > 1.06:
            return None
        if magnitude > 1:
            x, y = x / magnitude, y / magnitude
            magnitude = 1.0
        angle = math.degrees(math.atan2(y, x)) % 360 if magnitude > deadzone else None
        perimeter = cv2.arcLength(valid[0], True)
        circularity = min(1.0, 4*math.pi*moments["m00"]/(perimeter**2)) if perimeter else 0.0
        if circularity < float(c.get("min_circularity", .5)):
            return None
        visible = bool(c.get("amplitude_visible", False))
        return {"x": x if visible else None, "y": y if visible else None, "angle": angle, "magnitude": magnitude if visible else None, "neutral": magnitude <= deadzone if visible else None, "confidence": circularity, "amplitude_valid": visible}

    @classmethod
    def trigger(cls, image: np.ndarray, c: dict) -> tuple[float | None, str, float]:
        if c.get("mode") == "binary":
            value, score = cls.button(image, c)
            return (None if value == UNKNOWN else float(value == "PRESSED"), "binary", score)
        if c.get("mode") != "analog" or not c.get("analog_evidence"):
            return None, "unknown", 0.0
        region = crop(image, c["roi"])
        if region is None:
            return None, "analog", 0.0
        fill = mask_hsv(region, c["fill_hsv"]) > 0
        bg = mask_hsv(region, c["background_hsv"]) > 0
        coverage = float(np.mean(fill | bg))
        if coverage < float(c.get("min_coverage", .95)):
            return None, "analog", 0.0
        vertical = c.get("axis", "vertical") == "vertical"
        line = np.mean(fill, axis=1 if vertical else 0) >= .6
        if c.get("reverse", vertical):
            line = line[::-1]
        n = 0
        while n < len(line) and line[n]:
            n += 1
        if np.any(line[n:]):
            return None, "analog", 0.0
        return n / len(line), "analog", coverage

    def read(self, frame: np.ndarray, sample: dict) -> dict:
        box, overlay_score = self.detector.locate(frame)
        sample["tracking_reason"] = "anchor_missing_or_occluded" if box is None else "observed"
        if box is None:
            return sample
        sample["overlay_bbox"] = box
        sample["validity_mask"]["overlay"] = True
        region = crop(frame, box)
        image = cv2.resize(region, (int(self.profile["roi"][2]), int(self.profile["roi"][3])), interpolation=cv2.INTER_LINEAR)
        scores = [overlay_score]
        for key, c in self.profile.get("buttons", {}).items():
            state, score = self.button(image, c)
            sample["button_states"][key] = state
            sample["validity_mask"][key] = state != UNKNOWN
            sample["field_confidence"][key] = score
            if state != UNKNOWN:
                scores.append(score)
        for side in ("left", "right"):
            c = self.profile.get("sticks", {}).get(side)
            if c:
                result = self.stick(image, c, float(self.profile.get("deadzone", .08)))
                if result:
                    for field in ("x", "y", "angle", "magnitude", "neutral"):
                        sample[f"{side}_stick_{field}"] = result[field]
                    for axis in ("x", "y"):
                        sample["validity_mask"][f"{side}_stick_{axis}"] = result["amplitude_valid"]
                        sample["field_confidence"][f"{side}_stick_{axis}"] = result["confidence"] if result["amplitude_valid"] else 0.0
                    scores.append(result["confidence"])
            trigger = self.profile.get("triggers", {}).get(side)
            key = "LT" if side == "left" else "RT"
            if trigger:
                value, mode, score = self.trigger(image, trigger)
                sample[f"{side}_trigger"], sample[f"{side}_trigger_mode"] = value, mode
                sample["validity_mask"][f"{side}_trigger"] = value is not None
                sample["field_confidence"][f"{side}_trigger"] = score
                if value is not None:
                    scores.append(score)
                    if mode == "binary" or "pressed_threshold" in trigger:
                        threshold = float(trigger.get("pressed_threshold", .5))
                        sample["button_states"][key] = "PRESSED" if value > threshold else "RELEASED"
                        sample["validity_mask"][key] = True
                        sample["field_confidence"][key] = score
            elif sample["button_states"][key] != UNKNOWN:
                sample[f"{side}_trigger"] = float(sample["button_states"][key] == "PRESSED")
                sample[f"{side}_trigger_mode"] = "binary"
                sample["validity_mask"][f"{side}_trigger"] = True
        sample["confidence"] = float(min(scores)) if len(scores) > 1 else 0.0
        return sample

def temporal_events(previous: dict | None, current: dict) -> None:
    if previous is None:
        return
    dt = current["timestamp_ms"] - previous["timestamp_ms"]
    if dt <= 0:
        raise ValueError("Non-monotonic presentation timestamps; refusing uncertain event timing.")
    for button in BUTTONS:
        before, after = previous["button_states"][button], current["button_states"][button]
        if before != UNKNOWN and after != UNKNOWN and before != after:
            current["button_events"].append({
                "button": button, "type": "press" if after == "PRESSED" else "release",
                "timestamp_ms": current["timestamp_ms"], "lower_bound_ms": previous["timestamp_ms"],
                "uncertainty_ms": dt, "confidence": min(previous["field_confidence"].get(button, 0), current["field_confidence"].get(button, 0)),
                "group_id": f'{current["video_id"]}:{current["observation_frame_index"]}',
            })
    for side in ("left", "right"):
        keys = [f"{side}_stick_{axis}" for axis in ("x", "y")]
        if any(previous[k] is None or current[k] is None for k in keys):
            continue
        old, new = [previous[k] for k in keys], [current[k] for k in keys]
        magnitude = math.hypot(*new)
        old_mag = math.hypot(*old)
        delta = math.hypot(new[0]-old[0], new[1]-old[1])
        angle_old, angle_new = previous.get(f"{side}_stick_angle"), current.get(f"{side}_stick_angle")
        types = []
        if previous.get(f"{side}_stick_neutral") and not current.get(f"{side}_stick_neutral"):
            types.append("movement_start")
        if delta > .65 and dt <= 60:
            types.append("rapid_change_candidate")
        if angle_old is not None and angle_new is not None and abs((angle_new-angle_old+180)%360-180) > 70 and min(old_mag, magnitude) > .2:
            types.append("direction_change")
        for kind in types:
            current["motion_events"].append({"stick": side, "type": kind, "timestamp_ms": current["timestamp_ms"], "delta": delta})
