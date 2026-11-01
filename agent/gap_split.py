"""Gap-separated train/val split for combined sessions (job T-110, GPT consult
docs/gpt_consult_full_model_20261102.md item 2).

When the GRU-BC campaign combines the manifest's train+val sessions into one
pool, validation may no longer be "the other session" -- the val rows must be a
contiguous time span with a dead zone on both sides so near-duplicate frames
(and GRU windows reaching across the boundary) cannot leak between splits.

Rule: the validation span is one contiguous block inside a single host session
(default: the longest-duration timeline; pin with ``val_session``); every row
within ``gap_s`` seconds of a span edge is dropped from BOTH splits; all rows
of every other timeline are train. The holdout never enters this function --
the caller passes only the combined train/val timelines.

Deterministic and pure: same inputs -> identical assignment. Row indices refer
to positions inside each timeline's ``t`` array (the order the rows were
recorded), which is what the trainer uses to slice cached feature rows.

    from agent.gap_split import gap_split
    res = gap_split([{"session_id": "s1", "t": [...]},
                     {"session_id": "kb2", "t": [...])],
                    val_frac=0.10, gap_s=90.0)

Module top is stdlib-only (no numpy needed -- the timelines here are
sub-minute-resolution label timestamps, so plain lists are fast enough).
"""

from __future__ import annotations

METHOD = "gap"
ANCHORS = ("middle", "tail")


def _duration(t: list[float]) -> float:
    return (t[-1] - t[0]) if len(t) > 1 else 0.0


def _pick_host(timelines: list[dict], val_session: str | None) -> dict | None:
    """The val-host timeline: explicit ``val_session`` or the longest duration
    (ties break on session_id sort so the choice stays deterministic)."""
    if val_session is not None:
        for tl in timelines:
            if tl["session_id"] == val_session:
                return tl
        return None
    return max(timelines,
               key=lambda tl: (_duration(tl["t"]), tl["session_id"]),
               default=None)


def _host_bounds(t: list[float], val_frac: float, anchor: str) -> tuple[float, float]:
    """[vs, ve] timestamps of the val span inside one timeline."""
    t0, t1 = t[0], t[-1]
    span = max(1e-9, val_frac) * (t1 - t0)
    if anchor == "tail":
        return t1 - span, t1
    mid = t0 + 0.5 * (t1 - t0)
    return mid - span / 2.0, mid + span / 2.0


def gap_split(timelines: list[dict], val_frac: float = 0.10,
              gap_s: float = 90.0, val_session: str | None = None,
              anchor: str = "middle") -> dict:
    """Split combined timelines into gap-separated train/val row indices.

    ``timelines`` -- [{session_id, t}] where t is the session's own timestamp
    array (seconds, non-decreasing). Returns a dict with ``ok`` and, when ok:

      train   {sid: [row indices]}   rows kept for training
      val     {sid: [row indices]}   rows kept for validation (one session)
      dropped {sid: [row indices]}   margin rows excluded from BOTH splits
      proof   {left_gap_s, right_gap_s, min_gap_s, required_gap_s}
      val_span_s  [vs, ve] timestamps of the val block
      rule    human-readable assignment rule for reports

    On infeasible input (no usable host, span too wide for the margins, or one
    split ends up empty) returns ``{"ok": False, "reason": ...}`` -- the caller
    falls back to the manifest split rather than training on a leaky cut.
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    timelines = [tl for tl in timelines if tl.get("t")]
    host = _pick_host(timelines, val_session)
    base = {"method": METHOD, "anchor": anchor, "val_frac": val_frac,
            "gap_s": gap_s}
    if host is None:
        return {**base, "ok": False,
                "reason": (f"val_session {val_session!r} not found"
                           if val_session else "no timelines")}
    sid = host["session_id"]
    t = host["t"]
    vs, ve = _host_bounds(t, val_frac, anchor)

    val, train, dropped = [], [], []
    for k, tk in enumerate(t):
        if vs <= tk <= ve:
            val.append(k)
        elif vs - gap_s < tk < vs or ve < tk < ve + gap_s:
            dropped.append(k)
        else:
            train.append(k)

    if not val:
        return {**base, "ok": False,
                "reason": f"val span [{vs:.2f},{ve:.2f}] holds no rows in {sid}"}
    if not train:
        return {**base, "ok": False,
                "reason": f"gap_s={gap_s} margins consume every train row of {sid}"}

    left_train = [t[k] for k in train if t[k] < vs]
    right_train = [t[k] for k in train if t[k] > ve]
    left_gap = (vs - max(left_train)) if left_train else None
    right_gap = (min(right_train) - ve) if right_train else None
    gaps = [g for g in (left_gap, right_gap) if g is not None]
    min_gap = min(gaps) if gaps else None
    if min_gap is not None and min_gap < gap_s - 1e-9:
        return {**base, "ok": False,
                "reason": f"margin violated: min gap {min_gap:.3f}s < {gap_s}s"}

    out = {sid: {"train": train, "val": val, "dropped": dropped}}
    for tl in timelines:
        if tl["session_id"] == sid:
            continue
        out[tl["session_id"]] = {"train": list(range(len(tl["t"]))),
                                 "val": [], "dropped": []}
    return {**base,
            "ok": True,
            "rule": (f"val=contiguous {anchor} {val_frac * 100:.1f}% span of "
                     f"{sid} [{vs:.2f},{ve:.2f}]s; rows within {gap_s:.0f}s of "
                     "a span edge dropped from both splits; all rows of other "
                     "sessions train"),
            "val_session": sid,
            "val_span_s": [round(vs, 4), round(ve, 4)],
            "train": {k: v["train"] for k, v in out.items()},
            "val": {k: v["val"] for k, v in out.items()},
            "dropped": {k: v["dropped"] for k, v in out.items()},
            "proof": {"left_gap_s": (round(left_gap, 4) if left_gap is not None else None),
                      "right_gap_s": (round(right_gap, 4) if right_gap is not None else None),
                      "min_gap_s": (round(min_gap, 4) if min_gap is not None else None),
                      "required_gap_s": gap_s}}


def eval_rows(split_res: dict) -> list[dict]:
    """Compact (session_id, row_start, row_end) spans the val rows occupy --
    the shape compare_bench consumes. Val is contiguous by construction."""
    out = []
    for sid, idxs in (split_res.get("val") or {}).items():
        if idxs:
            out.append({"session_id": sid, "row_start": idxs[0],
                        "row_end": idxs[-1] + 1})
    return out
