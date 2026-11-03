"""Blind gate — T-141b: the loop must not act while it cannot see its own player.

Sếp's rule (03/11): "tạm thời không dùng những phím thiếu train, xem chức năng
đá thật của bot sao tốt nhất". The GRU still emits presses when the radar has
lost both the marker and the ball (menus, replays, cutscenes, missing minimap) —
in the 240 s round pressing happened essentially blind for 90% of `no_ball`
ticks. The gate freezes the pad (no buttons, no triggers, neutral stick) while
the marker has been absent longer than `gate_s`, and reports the state so the
shell can log it.
"""
from __future__ import annotations


def blind_tick(marker_seen: bool | None, last_seen: float | None, now: float,
               gate_s: float) -> tuple[bool, float]:
    """Return (is_blind, last_seen).

    marker_seen True  -> fresh: last_seen bumps to now, not blind.
    marker_seen False -> blind once now - last_seen > gate_s.
    marker_seen None  -> radar not running; never blind (gate off).
    """
    if marker_seen is None:
        return False, last_seen or now
    if marker_seen:
        return False, now
    if last_seen is None:
        return False, now
    return (now - last_seen) > gate_s, last_seen
