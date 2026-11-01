"""Measured diagnostics, independent-reference metrics and leakage-safe splits.

Ported for T-117 from the staged ``tools/fcdata/quality.py``. Session-level
split + holdout protection is the same contract our T-109 dataset_qa uses;
``split_manifest`` groups by source id + content hash + reviewed repost group
so no near-duplicate can straddle train/validation/test.
"""
from __future__ import annotations
import hashlib
import math
from collections import defaultdict
from pathlib import Path

try:
    from .core import AXES, BUTTONS, UNKNOWN, digest
    from .storage import read_jsonl
except ImportError:  # run as a loose script: package dir on sys.path
    from core import AXES, BUTTONS, UNKNOWN, digest  # type: ignore
    from storage import read_jsonl  # type: ignore

SKILLS = {"passing": 25, "defense": 25, "attack": 15, "dribbling": 10, "setpieces": 10, "mixed": 15}
REQUIRED_CONTROLS = [b for b in BUTTONS if b not in ("BACK", "START", "GUIDE")]

def diagnostics(path: Path) -> dict:
    n = lost = unknown = jumps = 0
    per_button = {b: {"observed": 0, "unknown": 0, "pressed": 0, "events": 0} for b in BUTTONS}
    stick_lost = {side: 0 for side in ("left", "right")}
    readable_ms, previous, first, last, fixture = 0.0, None, None, None, False
    intervals = []
    def fully_observed(row):
        return (row["validity_mask"].get("overlay") and row.get("overlay_delay_ms") is not None
            and row["timestamp_ms"] >= 0 and all(row.get(a) is not None for a in AXES)
            and all(row["button_states"].get(b, UNKNOWN) != UNKNOWN for b in REQUIRED_CONTROLS)
            and row.get("left_trigger") is not None and row.get("right_trigger") is not None)
    for row in read_jsonl(path):
        n += 1
        first = row["source_timestamp_ms"] if first is None else first
        last = row["source_timestamp_ms"]
        fixture |= row["label_source"] == "synthetic_test"
        lost += int(not row["validity_mask"].get("overlay"))
        for b in BUTTONS:
            value = row["button_states"].get(b, UNKNOWN)
            per_button[b]["unknown" if value == UNKNOWN else "observed"] += 1
            per_button[b]["pressed"] += int(value == "PRESSED")
            unknown += int(value == UNKNOWN)
        for event in row.get("button_events", []):
            per_button[event["button"]]["events"] += 1
        for side in ("left", "right"):
            keys = [f"{side}_stick_{a}" for a in ("x", "y")]
            stick_lost[side] += int(any(row.get(k) is None for k in keys))
            if previous and all(row.get(k) is not None and previous.get(k) is not None for k in keys):
                jumps += int(math.hypot(*(row[k]-previous[k] for k in keys)) > 1.3)
        if previous:
            dt = row["source_timestamp_ms"]-previous["source_timestamp_ms"]
            valid = all(row.get(a) is not None and previous.get(a) is not None for a in AXES)
            if 0 < dt <= 100 and valid and row["validity_mask"].get("overlay") and previous["validity_mask"].get("overlay"):
                readable_ms += dt
            if 0 < dt <= 100 and fully_observed(previous) and fully_observed(row):
                start, end = previous["timestamp_ms"], row["timestamp_ms"]
                if intervals and abs(intervals[-1]["end_ms"]-start) < 1e-6:
                    intervals[-1]["end_ms"] = end
                else:
                    intervals.append({"start_ms": start, "end_ms": end})
        previous = row
    return {"kind": "synthetic_diagnostics" if fixture else "extraction_diagnostics", "frames": n,
        "source_span_seconds": (last-first)/1000 if first is not None and last is not None else 0,
        "readable_seconds_not_ground_truth": readable_ms/1000, "verified_clean_hours": 0,
        "overlay_tracking_loss_rate": lost/n if n else None,
        "stick_tracking_loss_rate": {k: v/n if n else None for k, v in stick_lost.items()},
        "unknown_button_rate": unknown/(n*len(BUTTONS)) if n else None,
        "analog_jump_candidates": jumps, "jump_warning": "A rapid motion can be real; inspect before rejecting.",
        "per_button": per_button, "fully_observed_intervals": intervals,
        "fully_observed_seconds_not_ground_truth": sum(s["end_ms"]-s["start_ms"] for s in intervals)/1000,
        "button_f1": None, "analog_mae": None, "event_error_frames": None,
        "ground_truth_evaluated": False, "status": "requires_independent_manual_reference",
        "goals": {"button_f1": .95, "analog_mae": .10, "event_error_source_frames": 1}, "synthetic_fixture": fixture}

def _scores(tp: int, fp: int, fn: int) -> dict:
    return {"precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None, "tp": tp, "fp": fp, "fn": fn}

def evaluate(predicted: Path, truth: Path, source_frame_ms: float, allow_synthetic: bool = False) -> dict:
    if source_frame_ms <= 0:
        raise ValueError("A positive measured source frame interval is required.")
    reference = list(read_jsonl(truth))
    if not reference:
        raise ValueError("Ground truth is empty.")
    ids = {r["video_id"] for r in reference}
    if len(ids) != 1:
        raise ValueError("Evaluate one source at a time.")
    if not allow_synthetic:
        for row in reference:
            evidence = row.get("evidence", {})
            if row.get("label_source") != "manual" or not evidence.get("annotator") or not evidence.get("video_sha256") or not evidence.get("frame_sha256"):
                raise ValueError("Reference must contain manual labels with annotator, source hash and frame hash.")
    reference.sort(key=lambda r: r["timestamp_ms"])
    if len({r["timestamp_ms"] for r in reference}) != len(reference):
        raise ValueError("Reference timestamps must be unique.")
    per = {b: {"tp": 0, "fp": 0, "fn": 0, "observed": 0, "abstained": 0, "positive_support": 0, "negative_support": 0} for b in BUTTONS}
    axis_errors = {a: [] for a in AXES}
    angular = {"left": [], "right": []}
    axis_expected = {a: 0 for a in AXES}
    matched, missing = 0, 0
    timing_errors, timing_frame_errors, truth_events, pred_events = [], [], [], []
    predictions = iter(read_jsonl(predicted))
    prev, nxt = None, next(predictions, None)
    if not allow_synthetic:
        hashes = {r["evidence"]["video_sha256"] for r in reference}
        if len(hashes) != 1 or not nxt or nxt.get("video_sha256") not in hashes:
            raise ValueError("Prediction and independent reference do not attest the same video SHA256.")
    used = set()
    for ref in reference:
        while nxt and nxt["timestamp_ms"] < ref["timestamp_ms"]:
            prev, nxt = nxt, next(predictions, None)
        options = [r for r in (prev, nxt) if r is not None and r["video_id"] == ref["video_id"] and r["frame_index"] not in used]
        row = min(options, key=lambda r: abs(r["timestamp_ms"]-ref["timestamp_ms"])) if options else None
        if row and abs(row["timestamp_ms"]-ref["timestamp_ms"]) > source_frame_ms*.51:
            row = None
        if row:
            matched += 1
            used.add(row["frame_index"])
            pred_events.extend(row.get("button_events", []))
        else:
            missing += 1
        truth_events.extend(ref.get("button_events", []))
        for b in BUTTONS:
            actual = ref["button_states"].get(b, UNKNOWN)
            if actual == UNKNOWN or not ref.get("validity_mask", {}).get(b, True):
                continue
            p = row["button_states"].get(b, UNKNOWN) if row else UNKNOWN
            v = per[b]
            v["observed"] += 1
            v["positive_support" if actual == "PRESSED" else "negative_support"] += 1
            v["abstained"] += int(p == UNKNOWN)
            v["tp"] += int(actual == "PRESSED" and p == "PRESSED")
            v["fp"] += int(actual == "RELEASED" and p == "PRESSED")
            v["fn"] += int(actual == "PRESSED" and p != "PRESSED")
        for a in AXES:
            if ref.get(a) is not None and ref.get("validity_mask", {}).get(a, True):
                axis_expected[a] += 1
                if row and row.get(a) is not None and row["validity_mask"].get(a):
                    axis_errors[a].append(abs(float(ref[a])-float(row[a])))
        for side in ("left", "right"):
            x, y = f"{side}_stick_x", f"{side}_stick_y"
            if row and all(z.get(a) is not None for z in (row, ref) for a in (x, y)):
                if math.hypot(ref[x], ref[y]) > .08 and math.hypot(row[x], row[y]) > .08:
                    a, b = math.degrees(math.atan2(ref[y], ref[x])), math.degrees(math.atan2(row[y], row[x]))
                    angular[side].append(abs((a-b+180)%360-180))
    event_used = set()
    for event in truth_events:
        matches = [(i, e) for i, e in enumerate(pred_events) if i not in event_used and e["button"] == event["button"] and e["type"] == event["type"]]
        if matches:
            i, candidate = min(matches, key=lambda p: abs(p[1]["timestamp_ms"]-event["timestamp_ms"]))
            error = abs(candidate["timestamp_ms"]-event["timestamp_ms"])
            interval = float(event.get("uncertainty_ms") or source_frame_ms)
            if interval > 0 and error <= 3*interval:
                timing_errors.append(error)
                timing_frame_errors.append(error/interval)
                event_used.add(i)
    totals = {k: sum(v[k] for v in per.values()) for k in ("tp", "fp", "fn", "abstained", "observed")}
    scored = _scores(totals["tp"], totals["fp"], totals["fn"])
    mean = lambda values: sum(values)/len(values) if values else None
    mae = mean([e for es in axis_errors.values() for e in es])
    event_error = max(timing_frame_errors) if timing_frame_errors else None
    coverage = {a: len(axis_errors[a])/axis_expected[a] if axis_expected[a] else 0 for a in AXES}
    support_ok = all(per[b]["positive_support"] >= 25 and per[b]["negative_support"] >= 25 for b in REQUIRED_CONTROLS)
    unknown_rate = totals["abstained"]/totals["observed"] if totals["observed"] else None
    per_scored = {b: {**v, **_scores(v["tp"], v["fp"], v["fn"])} for b,v in per.items()}
    gates = {"button_f1": scored["f1"] is not None and scored["f1"] >= .95 and all((per_scored[b]["f1"] or 0) >= .95 for b in REQUIRED_CONTROLS),
        "analog_mae": mae is not None and mae <= .10,
        "event_timing": event_error is not None and event_error <= 1 and len(event_used) == len(truth_events) and len(truth_events) > 0,
        "axis_coverage": min(coverage.values()) >= .95, "unknown_rate": unknown_rate is not None and unknown_rate <= .05,
        "reference_support": support_ok and len(reference) >= 1000, "all_reference_frames_matched": missing == 0}
    return {"kind": "synthetic_evaluation" if allow_synthetic else "human_evaluation", "video_id": next(iter(ids)),
        "ground_truth_evaluated": True, "synthetic_fixture": allow_synthetic, "reference_frames": len(reference), "matched_frames": matched, "missing_frames": missing,
        "button_f1": scored["f1"], "button_precision": scored["precision"], "button_recall": scored["recall"], "per_button": per_scored,
        "analog_mae": mae, "axis_mae": {a: mean(es) for a,es in axis_errors.items()}, "axis_coverage": coverage,
        "angle_mae_degrees": {a: mean(es) for a,es in angular.items()}, "unknown_rate": unknown_rate,
        "event_error_frames": event_error, "event_error_ms_mean": mean(timing_errors), "event_matches": len(event_used), "reference_events": len(truth_events),
        "event_recall": len(event_used)/len(truth_events) if truth_events else None,
        "gates": gates, "passed": all(gates.values()) and not allow_synthetic,
        "video_sha256": reference[0].get("evidence", {}).get("video_sha256"),
        "ground_truth_path": str(truth), "predicted_path": str(predicted),
        "ground_truth_sha256": digest(truth), "prediction_sha256": digest(predicted), "source_frame_ms": source_frame_ms,
        "scope": "Only manually labeled reference frames are measured; this is not a full-source quality guarantee."}

def validate_segments(segments: list[dict]) -> dict:
    previous, totals = {}, defaultdict(float)
    for s in sorted(segments, key=lambda v: (v["video_id"], v["start_ms"])):
        if s["skill"] not in SKILLS or not math.isfinite(s["start_ms"]) or not math.isfinite(s["end_ms"]) or s["start_ms"] < 0 or s["end_ms"] <= s["start_ms"]:
            raise ValueError("Invalid skill segment.")
        if s["start_ms"] < previous.get(s["video_id"], -1):
            raise ValueError("Overlapping segments would double-count duration.")
        previous[s["video_id"]] = s["end_ms"]
        if s.get("verified"):
            totals[s["skill"]] += (s["end_ms"]-s["start_ms"])/3600000
    return {s: {"verified_hours": totals[s], "target_hours": target, "missing_hours": max(0,target-totals[s])} for s,target in SKILLS.items()}

def split_manifest(sources: list[dict], seed: str = "framelab-v1") -> dict:
    """Group by source, exact hash and reviewed repost identities; preserve holdouts."""
    accepted, withheld = [], []
    for s in sources:
        if s.get("status") != "accepted" or not s.get("content_hash") or not s.get("duplicate_reviewed"):
            withheld.append({**s,"split":"unassigned","reason":"Needs validated data, content hash and repost review"})
        else:
            accepted.append(dict(s))
    parent = list(range(len(accepted)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,s in enumerate(accepted):
        identities = [("hash",s["content_hash"]),("source",s.get("source_id") or s.get("source_url") or s["video_id"])]
        if s.get("duplicate_group"):
            identities.append(("repost",s["duplicate_group"]))
        for identity in identities:
            if identity in seen: parent[root(i)] = root(seen[identity])
            else: seen[identity] = i
    groups = defaultdict(list)
    for i,s in enumerate(accepted): groups[root(i)].append(s)
    assignments = []
    for group in groups.values():
        existing = {s["split"] for s in group if s.get("split") in ("train","validation","test")}
        if len(existing) > 1:
            raise ValueError("Leakage/conflicting frozen holdouts in one content group. Quarantine it; do not move a locked holdout.")
        identity = sorted(s["content_hash"] for s in group)[0]
        p = int(hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()[:8],16)%100
        split = next(iter(existing)) if existing else ("train" if p < 80 else "validation" if p < 90 else "test")
        for s in group:
            if s.get("holdout_locked") and s.get("split") != split: raise ValueError("Locked holdout cannot be reassigned.")
            s.update(split=split,holdout_locked=bool(s.get("holdout_locked") or split in ("test","validation")),leakage_group=identity)
            assignments.append(s)
    return {"seed":seed,"sources":assignments,"withheld":withheld,"split_unit":"union of source ID, SHA256 and reviewed repost group","leakage_check_passed":True}
