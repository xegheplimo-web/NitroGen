"""Per-stage wall-clock profiler for the play_bc_pad loop (GATE-B / directive §4).

GATE-A measured the loop at 9.62 fps with inference p50 = 1.61 ms -- the
bottleneck is somewhere in capture/preprocess/pad/log, but nothing timed those
stages separately. This module is the instrument: a default-off hook the runner
marks stage boundaries with, one committed row per gated loop iteration:

    {"seq": 7, "capture": 4.2, "preprocess": 6.1, "inference": 1.7,
     "radar": 2.4, "pad": 0.8, "log": 3.9, "other": 63.1, "total": 82.2,
     "complete": true}

Stages (runner instrumentation, in loop order):
    capture     DxgiCapture.grab()
    preprocess  occlusion guard + resize + pitch gate + phase-skip prompt check
    inference   frame stack + tensor + model forward + sigmoid/cpu readback
    radar       radar.extract() on the full frame (~0 when --radar-log is off)
    pad         PlayCore decision + dc log + ViGEm pad apply
    log         radar/hud/video/jpeg/episode/probs writes

Semantics: begin() opens a new row and commits the pending one; tick(name)
attributes the wall time since the previous mark to `name`. Whatever the loop
does after the last tick (rate-limit sleep + tail print + head checks) lands in
"other" = total - sum(stages). Iterations that die on a skip branch (unfocused,
occluded, off-pitch, grab-None) commit as incomplete rows -- they carry the
stages that really ran and are excluded from stage p50/p95 but still counted,
so "where did the fps go" stays honest. An iteration that never saw a tick
(all-continue paths) bumps `skipped`, not the row stream.

Rows stream to <out>/stage_timings.jsonl (write+flush per row, the same
crash-safe convention as episode.jsonl) when `out` is given; summary() computes
per-stage p50/p95/mean over complete rows. `enabled=False` makes every method a
no-op -- zero behavior change when --stage-timing is absent. Pure stdlib.

    st = StageTimer(enabled=True, out=record_dir)
    while ...:
        st.begin()
        frame = cap.grab();        st.tick("capture")
        ...                        st.tick("preprocess")
        ...                        st.tick("inference")
        ...                        st.tick("radar")
        ...                        st.tick("pad")
        ...                        st.tick("log")
    st.finish()   # optional; committed rows are already on disk
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path

SCHEMA_VERSION = 1

# Loop-order stage names. "other" is derived (total minus the named stages);
# the rate-limiter sleep is deliberately not a named stage so the numbers show
# how much of the 83 ms budget the work actually consumes.
STAGES = ("capture", "preprocess", "inference", "radar", "pad", "log")
FIRST_STAGE = "capture"


def _pct(vals: list[float], p: float):
    """Linear-interpolation percentile (same method as round_evaluator._pct)."""
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    k = (len(xs) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(xs[int(k)], 4)
    return round(xs[f] * (c - k) + xs[c] * (k - f), 4)


class StageTimer:
    """Boundary profiler. enabled=False -> every call is a no-op."""

    def __init__(self, enabled: bool = False, out=None,
                 clock=time.perf_counter, max_rows: int = 250_000):
        self.enabled = bool(enabled)
        self.clock = clock
        self.max_rows = max_rows
        self.rows: list[dict] = []     # committed rows (kept for summary/tests)
        self.dropped = 0               # commits that fell off max_rows
        self.skipped = 0               # committed iterations with zero stages
        self._pending: dict | None = None
        self._fp = None
        self.path = None
        if self.enabled and out is not None:
            self.path = Path(out) / "stage_timings.jsonl"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("w", encoding="utf-8")

    # ------------------------------------------------------------- hooks
    def begin(self) -> None:
        """Iteration boundary: commit the pending row, open a fresh one."""
        if not self.enabled:
            return
        now = self.clock()
        self._commit(now)
        self._pending = {"t0": now, "last": now, "stages": {}}

    def tick(self, name: str) -> None:
        """Stage `name` just ended; it ran since the previous mark."""
        if not self.enabled:
            return
        now = self.clock()
        if self._pending is None:
            self._pending = {"t0": now, "last": now, "stages": {}}
        stages = self._pending["stages"]
        stages[name] = stages.get(name, 0.0) + (now - self._pending["last"]) * 1000.0
        self._pending["last"] = now

    @contextlib.contextmanager
    def stage(self, name: str):
        """Context-manager form: `with st.stage("capture"): frame = cap.grab()`."""
        if not self.enabled:
            yield
            return
        if self._pending is None:
            self.begin()
        t0 = self.clock()
        try:
            yield
        finally:
            stages = self._pending["stages"]
            stages[name] = stages.get(name, 0.0) + (self.clock() - t0) * 1000.0
            self._pending["last"] = self.clock()

    # --------------------------------------------------------- lifecycle
    def _commit(self, now: float) -> None:
        row = self._pending
        self._pending = None
        if row is None:
            return
        stages = row["stages"]
        if not stages:
            self.skipped += 1
            return
        total = (now - row["t0"]) * 1000.0
        out = {"seq": len(self.rows) + self.dropped + 1,
               "total": round(total, 3),
               "other": round(max(0.0, total - sum(stages.values())), 3),
               "complete": all(s in stages for s in STAGES)}
        out.update({k: round(v, 3) for k, v in stages.items()})
        if len(self.rows) < self.max_rows:
            self.rows.append(out)
        else:
            self.dropped += 1
        if self._fp is not None:
            self._fp.write(json.dumps(out) + "\n")
            self._fp.flush()

    def finish(self) -> dict:
        """Commit the pending row (if any), close the stream, return summary."""
        if self.enabled:
            self._commit(self.clock())
            if self._fp is not None:
                self._fp.close()
                self._fp = None
        return self.summary()

    # ----------------------------------------------------------- summary
    def summary(self) -> dict:
        """Per-stage n/p50/p95/mean over COMPLETE rows + row counters."""
        complete = [r for r in self.rows if r.get("complete")]
        stages = {}
        for s in STAGES + ("other", "total"):
            vals = [r[s] for r in complete if s in r]
            if vals:
                stages[s] = {"n": len(vals), "p50_ms": _pct(vals, 50),
                             "p95_ms": _pct(vals, 95),
                             "mean_ms": round(sum(vals) / len(vals), 3)}
        return {"schema_version": SCHEMA_VERSION, "enabled": self.enabled,
                "rows": len(self.rows), "complete_rows": len(complete),
                "skipped_iterations": self.skipped, "dropped_rows": self.dropped,
                "stages": stages,
                "path": str(self.path) if self.path else None}
