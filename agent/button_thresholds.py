"""Per-button decision thresholds for the BC policy (T-128).

Why a file: a single 0.5 sigmoid cut under-fires low-base-rate buttons --
on the clean keyboard val the event F1 moved 0.17 -> 0.43 for SOUTH and
0.37 -> 0.47 for LEFT_TRIGGER once each button got its own cut (see
scripts/calibrate_buttons.py). The live path used to hard-code 0.5 for
everything, so those gains were unreachable. This module is the contract
between the calibrator (writer) and play_bc_pad/play_core (readers):

    {"schema_version": 1,
     "thresholds": {"SOUTH": 0.2, "EAST": 0.4, "LEFT_TRIGGER": 0.2},
     "default": 0.5,
     "source": "val=20261103_042612 calib=first-half eval=second-half"}

Tokens name entries of nitrogen.shared.BUTTON_ACTION_TOKENS (the model's
21-dim output vocabulary); which of them can reach the pad is the caller's
business (play_core.ACTIVE_IDS), not this file's.

Fail-closed: load()/parse()/apply() raise ThresholdError on ANY deviation
-- missing/empty file, malformed json, wrong schema_version, a token name
outside BUTTON_ACTION_TOKENS (a typo must never silently drop a calibrated
button), or a cut outside (0, 1). Nothing is warned-and-skipped: a bad
threshold file is a bad run.

Determinism: apply() is a pure function of (probs, map) -- same inputs,
same ordered token set, no clock/rng/global state.

    from agent import button_thresholds as bt
    spec = bt.load("out/fc/bc/button_thresholds.json")
    tokens = bt.apply(probs21, spec)          # tokens whose prob clears its cut
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from nitrogen.shared import BUTTON_ACTION_TOKENS

SCHEMA_VERSION = 1
DEFAULT_CUT = 0.5                     # the historical global sigmoid cut
VALID_TOKENS = frozenset(BUTTON_ACTION_TOKENS)


class ThresholdError(ValueError):
    """Fail-closed rejection of a malformed threshold file or map.

    Subclasses ValueError so existing `except ValueError` callers catch it;
    the dedicated name lets play_bc_pad tell a config error apart from a
    model/data error when it aborts.
    """


@dataclass(frozen=True)
class ButtonThresholds:
    """Validated contents of a threshold file.

    thresholds: {action token: cut} -- any subset of BUTTON_ACTION_TOKENS.
    default:    fallback cut for tokens not listed (the file's own `default`,
                itself validated inside (0, 1)).
    source:     provenance string from the calibrator (empty when absent).
    """
    thresholds: dict = field(default_factory=dict)
    default: float = DEFAULT_CUT
    source: str = ""


def _check_cut(name: str, value) -> float:
    """One cut must be a real number strictly inside (0, 1) -- 0.0 would
    press every frame, 1.0 would never press, non-numbers are garbage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ThresholdError(f"cut for {name!r} is not a number: {value!r}")
    v = float(value)
    if not 0.0 < v < 1.0:
        raise ThresholdError(f"cut for {name!r} outside (0, 1): {v!r}")
    return v


def parse(data) -> ButtonThresholds:
    """Decoded json -> ButtonThresholds, or ThresholdError. Pure."""
    if not isinstance(data, dict):
        raise ThresholdError(
            f"threshold file must be a json object, got {type(data).__name__}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ThresholdError(
            f"schema_version must be {SCHEMA_VERSION}, "
            f"got {data.get('schema_version')!r}")
    raw = data.get("thresholds")
    if not isinstance(raw, dict):
        raise ThresholdError(
            f"'thresholds' must be an object {{token: cut}}, got {raw!r}")
    thresholds = {}
    for name, cut in raw.items():
        if name not in VALID_TOKENS:
            raise ThresholdError(f"unknown action token {name!r}")
        thresholds[name] = _check_cut(name, cut)
    default = _check_cut("default", data.get("default", DEFAULT_CUT))
    return ButtonThresholds(thresholds=thresholds, default=default,
                            source=str(data.get("source") or ""))


def load(path) -> ButtonThresholds:
    """threshold file -> ButtonThresholds. Missing/empty/invalid all raise
    ThresholdError -- the caller decides whether that aborts the run."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ThresholdError(f"cannot read threshold file {p}: {exc}") from exc
    if not text.strip():
        raise ThresholdError(f"threshold file {p} is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ThresholdError(f"threshold file {p} is not valid json: {exc}") from exc
    try:
        return parse(data)
    except ThresholdError as exc:
        raise ThresholdError(f"{p}: {exc}") from exc


def apply(probs, spec=None, default: float = DEFAULT_CUT) -> list:
    """Sigmoid vector -> tokens that cleared their cut.

    probs: sequence of len(BUTTON_ACTION_TOKENS) sigmoid probabilities.
    spec:  a ButtonThresholds, a plain {token: cut} map, or None (= all at
           `default`, which itself defaults to the historical 0.5).
    Returns token names in BUTTON_ACTION_TOKENS order -- strictly greater
    than the cut, matching play_core's `probs[i] > cut` semantics. Pure:
    same probs + same spec -> same list, every call.
    """
    if isinstance(spec, ButtonThresholds):
        default = spec.default
        spec = spec.thresholds
    raw = dict(spec or {})
    unknown = sorted(set(raw) - VALID_TOKENS)
    if unknown:
        raise ThresholdError(f"threshold map has unknown action tokens: {unknown}")
    cuts = {name: _check_cut(name, cut) for name, cut in raw.items()}
    dflt = _check_cut("default", default)
    return [name for i, name in enumerate(BUTTON_ACTION_TOKENS)
            if probs[i] > cuts.get(name, dflt)]
