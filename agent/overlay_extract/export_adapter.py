"""Overlay extractor rows -> NitroGen episode.jsonl contract (T-117, GIAI ĐOẠN 3).

Converts ``core.Extractor`` samples into rows shaped like our record_pad /
play_bc_pad episode rows — but typed ``overlay_observed``, never HUMAN, and
never silently coerced:

* ``button_map`` comes from an explicit ``overlay_profile.yaml``. A button
  observed PRESSED with no mapping (missing key or ``UNKNOWN`` value) sends the
  whole row to ``<stem>_unmapped.jsonl`` staging — it is never dropped, never
  coerced to RELEASED/0. ``IGNORE`` is an explicit calibrated decision to keep
  a button out of the action space (recorded in ``ignored_pressed``, exported).
* An extractor ``UNKNOWN`` on a *mapped* button does NOT become "released":
  the row exports with the token absent from ``buttons`` and
  ``token_valid[token] = False`` (partial labels ride the validity_mask until
  train_gru consumes masks — a separate change, out of this card's scope).
* Sticks: extractor y is image-space (+y down); our pad contract has +ly = up
  (record_pad XInput / KEYBOARD_STICK_VK). ``ly`` is therefore negated by
  default (``export.invert_ly``). Unobserved stick/trigger fields stay ``None``
  — no silent analog-zero.
* ``gate``/``lat_ms`` are deliberately ABSENT: they are bot-loop fields
  (pixel-gate verdict, inference latency). Emitting ``gate=1`` placeholders is
  forbidden by the card.
* ``resample(hz)`` preserves presses shorter than one frame interval via the
  union of observed pressed states inside each bin (plus every raw
  ``button_events``/``motion_events`` record and an ``action_trace``), so a
  40 ms tap survives 12 Hz export.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
from typing import Iterable, Iterator
import yaml

try:
    from .core import AXES, BUTTONS, UNKNOWN
    from .storage import atomic_json, read_jsonl, write_jsonl
except ImportError:  # run as a loose script: package dir on sys.path
    from core import AXES, BUTTONS, UNKNOWN  # type: ignore
    from storage import atomic_json, read_jsonl, write_jsonl  # type: ignore

DEFAULT_PROFILE_YAML = Path(__file__).resolve().parent / "overlay_profile.yaml"
LABEL_SOURCE = "overlay_observed"
EPISODE_TYPE = "overlay_observed"
IGNORE = "IGNORE"
_UNMAPPED = frozenset({UNKNOWN, IGNORE})

# Our action space (nitrogen/shared.py BUTTON_ACTION_TOKENS, inlined so the
# module stays importable without the serve stack). Verified identical.
ACTION_TOKENS = frozenset({
    "BACK", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "DPAD_UP", "EAST", "GUIDE",
    "LEFT_SHOULDER", "LEFT_THUMB", "LEFT_TRIGGER", "NORTH", "RIGHT_BOTTOM",
    "RIGHT_LEFT", "RIGHT_RIGHT", "RIGHT_SHOULDER", "RIGHT_THUMB",
    "RIGHT_TRIGGER", "RIGHT_UP", "SOUTH", "START", "WEST"})


def load_button_map(path: str | Path | None = None) -> dict:
    """Load ``button_map`` (+ export conventions) from an overlay_profile.yaml.

    Returns {"button_map": {extractor_name: token|UNKNOWN|IGNORE}, "invert_ly": bool,
    "trigger_full_scale": int, "mapping_version": str}. Every extractor button
    must appear; values must be an ACTION_TOKENS member, UNKNOWN or IGNORE.
    """
    path = Path(path) if path else DEFAULT_PROFILE_YAML
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("button_map")
    if not isinstance(raw, dict):
        raise ValueError(f"{path} needs a button_map section.")
    unknown_keys = set(raw) - set(BUTTONS)
    if unknown_keys:
        raise ValueError(f"button_map has names outside the extractor schema: {sorted(unknown_keys)}")
    button_map = {b: raw.get(b, UNKNOWN) for b in BUTTONS}
    for name, target in button_map.items():
        target = UNKNOWN if target is None else str(target).strip()
        if target not in ACTION_TOKENS and target not in (UNKNOWN, IGNORE):
            raise ValueError(f"button_map[{name}]={target!r} is not an action token, UNKNOWN or IGNORE.")
        button_map[name] = target
    export_cfg = data.get("export", {}) or {}
    return {"button_map": button_map,
            "invert_ly": bool(export_cfg.get("invert_ly", True)),
            "trigger_full_scale": int(export_cfg.get("trigger_full_scale", 255)),
            "mapping_version": data.get("mapping_version", "overlay-map-v0-unmapped")}


def _pressed(sample: dict) -> list[str]:
    return [b for b in BUTTONS if sample["button_states"].get(b) == "PRESSED"]


def _stick(sample: dict, side: str) -> dict:
    return {"x": sample.get(f"{side}_stick_x"), "y": sample.get(f"{side}_stick_y"),
            "angle": sample.get(f"{side}_stick_angle"),
            "magnitude": sample.get(f"{side}_stick_magnitude"),
            "neutral": sample.get(f"{side}_stick_neutral")}


def _trigger(sample: dict, side: str, scale: int):
    value = sample.get(f"{side}_trigger")
    return None if value is None else int(round(float(value) * scale))


def _convert(sample: dict, mapping: dict, index: int, *, pressed_union: list[str] | None = None,
             mask_union: dict | None = None, t_ms: float | None = None) -> tuple[dict, list[str]]:
    """One extractor sample (or a resample aggregate) -> (episode row, unmapped pressed).

    ``pressed_union``/``mask_union`` override the endpoint's own states for the
    resample path; ``t_ms`` overrides the exported grid timestamp.
    """
    button_map, invert_ly, scale = mapping["button_map"], mapping["invert_ly"], mapping["trigger_full_scale"]
    pressed = pressed_union if pressed_union is not None else _pressed(sample)
    unmapped = sorted(b for b in pressed if button_map.get(b, UNKNOWN) == UNKNOWN)
    ignored = sorted(b for b in pressed if button_map.get(b, UNKNOWN) == IGNORE)
    tokens = sorted({button_map[b] for b in pressed if button_map.get(b) in ACTION_TOKENS})
    mask = mask_union if mask_union is not None else sample["validity_mask"]
    token_valid = {}
    for name, token in button_map.items():
        if token in ACTION_TOKENS:
            token_valid[token] = token_valid.get(token, False) or bool(mask.get(name))
    ls_y = sample.get("left_stick_y")
    row = {
        "i": index,
        "t": round((t_ms if t_ms is not None else sample["timestamp_ms"]) / 1000.0, 4),
        "file": sample.get("frame_path"),
        "frame_index": sample.get("frame_index"),
        "observation_frame_index": sample.get("observation_frame_index"),
        "video_id": sample.get("video_id"), "session_id": sample.get("session_id"),
        "timestamp_ms": sample.get("timestamp_ms"),
        "source_timestamp_ms": sample.get("source_timestamp_ms"),
        "buttons": tokens,
        "held": sorted(pressed),
        "lx": sample.get("left_stick_x"),
        "ly": None if ls_y is None else (-float(ls_y) if invert_ly else float(ls_y)),
        "lt": _trigger(sample, "left", scale), "rt": _trigger(sample, "right", scale),
        "button_states": dict(sample["button_states"]),
        "sticks": {"left": _stick(sample, "left"), "right": _stick(sample, "right")},
        "triggers": {"left": {"value": sample.get("left_trigger"), "mode": sample.get("left_trigger_mode")},
                     "right": {"value": sample.get("right_trigger"), "mode": sample.get("right_trigger_mode")}},
        "validity_mask": dict(mask),
        "token_valid": token_valid,
        "field_confidence": dict(sample.get("field_confidence") or {}),
        "button_events": copy.deepcopy(sample.get("button_events") or []),
        "motion_events": copy.deepcopy(sample.get("motion_events") or []),
        # label_source is evidence: synthetic fixtures stay synthetic_test;
        # real extractions arrive as overlay_observed already.
        "label_source": LABEL_SOURCE if sample.get("label_source") in (None, "observed_overlay") else sample["label_source"],
        "episode_type": "synthetic_test" if sample.get("label_source") == "synthetic_test" else EPISODE_TYPE,
        "overlay_delay_ms": sample.get("overlay_delay_ms"),
        "overlay_bbox": sample.get("overlay_bbox"),
        "mapping_version": sample.get("mapping_version"),
        "video_sha256": sample.get("video_sha256"),
        "profile_sha256": sample.get("profile_sha256"),
        "window_start_ms": sample.get("window_start_ms"),
        "window_end_ms": sample.get("window_end_ms"),
        "action_trace": copy.deepcopy(sample.get("action_trace") or []),
    }
    if ignored:
        row["ignored_pressed"] = ignored
    return row, unmapped


def convert(samples: Iterable[dict], mapping: dict) -> Iterator[tuple[dict, list[str]]]:
    """1:1 extractor rows -> (episode row, unmapped-pressed list)."""
    for index, sample in enumerate(samples):
        yield _convert(sample, mapping, index)


def align_gameplay(path: Path, max_error_ms: float) -> Iterator[dict]:
    """Two streaming cursors join corrected action PTS to the nearest image PTS.

    Raw frame_index/path refer to the observation frame. Exported frame_index/path
    refer to the synchronized gameplay frame; observation_frame_index is retained.
    Unmeasured lag stays synchronization=false, including a default zero delay.
    """
    frames = iter(read_jsonl(path))
    previous = None
    following = next(frames, None)
    for source in read_jsonl(path):
        row = copy.deepcopy(source)
        target = row["timestamp_ms"]
        while following and following["source_timestamp_ms"] < target:
            previous, following = following, next(frames, None)
        available = [x for x in (previous, following) if x is not None]
        if available:
            nearest = min(available, key=lambda f: abs(f["source_timestamp_ms"] - target))
            error = abs(nearest["source_timestamp_ms"] - target)
            row["frame_index"] = nearest["frame_index"]
            row["frame_path"] = nearest["frame_path"]
            row["frame_timestamp_ms"] = nearest["source_timestamp_ms"]
            row["validity_mask"]["synchronization"] = row.get("overlay_delay_ms") is not None and error <= max_error_ms and target >= 0
        else:
            row["validity_mask"]["synchronization"] = False
        yield row


def resample(rows: Iterable[dict], hz: float = 12, mapping: dict | None = None) -> Iterator[tuple[dict, list[str]]]:
    """Fixed-rate bins that never lose a sub-frame press.

    ``buttons``/``held`` are the UNION of observed PRESSED states across the
    bin (so a press shorter than one output interval survives); raw
    ``button_states``/sticks/triggers mirror the bin's last sample (endpoint);
    ``validity_mask`` is the per-field union of "was observed"; every
    ``button_events``/``motion_events`` record is preserved verbatim and each
    bin keeps an ``action_trace`` of its contributing samples.
    """
    if mapping is None:
        mapping = load_button_map()
    if hz <= 0 or hz > 60:
        raise ValueError("Sampling rate must be within (0, 60].")
    interval = 1000.0 / hz
    current_bin, current_source = None, None
    members: list[dict] = []
    last_time = None
    seq = 0

    def flush() -> tuple[dict, list[str]]:
        nonlocal seq
        endpoint = members[-1]
        pressed = sorted({b for m in members for b in _pressed(m)})
        mask = dict(endpoint["validity_mask"])
        for m in members:
            for field, ok in (m.get("validity_mask") or {}).items():
                mask[field] = bool(mask.get(field)) or bool(ok)
        mask["synchronization"] = bool(endpoint["validity_mask"].get("synchronization"))
        aggregate = copy.deepcopy(endpoint)
        aggregate["validity_mask"] = mask
        aggregate["action_trace"] = [
            {k: copy.deepcopy(m[k]) for k in ("timestamp_ms", "frame_index", "button_states", *AXES,
                                             "left_trigger", "right_trigger", "validity_mask")}
            for m in members]
        aggregate["window_start_ms"] = current_bin * interval
        aggregate["window_end_ms"] = (current_bin + 1) * interval
        row, unmapped = _convert(aggregate, mapping, seq, pressed_union=pressed,
                                 mask_union=mask, t_ms=current_bin * interval)
        row["button_events"] = [e for m in members for e in (m.get("button_events") or [])]
        row["motion_events"] = [e for m in members for e in (m.get("motion_events") or [])]
        seq += 1
        return row, unmapped

    for row in rows:
        t = row["timestamp_ms"]
        source = (row["video_id"], row["session_id"])
        if source == current_source and last_time is not None and t <= last_time:
            raise ValueError("Non-monotonic timestamps in a session.")
        last_time = t
        if t < 0:
            continue
        key = int(math.floor(t / interval + 1e-10))
        if members and (key != current_bin or source != current_source):
            yield flush()
            members = []
        current_bin, current_source = key, source
        members.append(row)
    if members:
        yield flush()


def export_episode(samples: Iterable[dict], destination: Path, mapping: dict | None = None,
                   hz: float | None = 12, stem: str = "episode") -> dict:
    """Write ``<stem>.jsonl`` (episode-shaped overlay_observed rows) and route
    any row with an observed press on an unmapped button to
    ``<stem>_unmapped.jsonl`` — staging, never a silent drop."""
    if mapping is None:
        mapping = load_button_map()
    destination.mkdir(parents=True, exist_ok=True)
    stream = resample(samples, hz, mapping) if hz else convert(samples, mapping)
    kept, diverted = [], []
    for row, unmapped in stream:
        if unmapped:
            diverted.append({**row, "unmapped_buttons": unmapped})
        else:
            kept.append(row)
    episode_path = destination / f"{stem}.jsonl"
    unmapped_path = destination / f"{stem}_unmapped.jsonl"
    n_kept = write_jsonl(episode_path, kept)
    n_div = write_jsonl(unmapped_path, diverted) if diverted else 0
    report = {"kind": "overlay_export_report", "stem": stem, "hz": hz,
              "rows_exported": n_kept, "rows_unmapped": n_div,
              "episode_path": str(episode_path.resolve()),
              "unmapped_path": str(unmapped_path.resolve()) if diverted else None,
              "unmapped_button_histogram": {b: sum(r["unmapped_buttons"].count(b) for r in diverted) for b in BUTTONS if any(b in r["unmapped_buttons"] for r in diverted)},
              "mapping_version": mapping["mapping_version"],
              "label_source": LABEL_SOURCE, "episode_type": EPISODE_TYPE,
              "gate_field": "absent by contract (no placeholder)",
              "consumed_by_training": False,
              "note": "Staged overlay_observed rows; train_gru/compare_bench mask consumption is a separate card."}
    atomic_json(destination / "export_report.json", report)
    return report
