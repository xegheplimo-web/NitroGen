"""Golden replay harness (FC-P0) — rebuild a recorded run's decisions + pad stream
offline through agent/play_core.py and diff them against the golden jsonl logs.

Why this exists: before the functional-core split every logic change needed a
real match to validate. Now a record directory (episode.jsonl + probs.jsonl +
radar.jsonl + dc_log.jsonl) is the test fixture — the same PlayCore the shell
drives is fed the recorded inputs and must reproduce the recorded outputs.

    python agent/golden_replay.py out/fc/pad_run_s3_dc1
    python agent/golden_replay.py out/fc/pad_run_s3_dc1 out/fc/pad_gate_kb2v1

Semantics that matter (measured on s3dc1, see agent_logs/golden_replay_audit.md):
  * `ball` is the pick_ball version THE RUN used. s3dc1 (2026-11-01 14:06) ran
    radar.py @bcfa443 — pre-D-31 — so "legacy" reproduces its dc_log ball 100%.
    Newer runs use the hardened pick ("v2"). pick_ball_for_record auto-detects
    by whichever version reproduces the dc_log ball field.
  * non-pitch iterations reset core state (hold+EMA) but are NOT logged — a
    >reset_gap_s hole between two logged frames is treated as a hidden reset
    (0.5s = ~6 pitch periods; a single pitch iter with OCR tops out ~0.35s).
    Sub-0.5s flickers and OCR ticks are indistinguishable — the known residual.
  * all logged t are rounded to 3 decimals: DC decisions at sub-ms cooldown/
    window boundaries are not exactly reproducible (~15/6404 on s3dc1).
  * probs p is rounded to 4 decimals and lx_raw/ly_raw to 3 — stick output is
    compared within stick_tol (default 0.002), buttons/triggers exactly.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.play_core import ACTIVE_IDS, CoreConfig, PadCommand, PlayCore  # noqa: E402
from agent.defense_controller import DefenseConfig, DefenseController  # noqa: E402


# ---------------------------------------------------------------- loading

def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Record:
    path: Path
    meta: dict
    episode: list[dict]
    probs: list[dict]
    radar: list[dict]
    dc_log: list[dict]
    phases: list[dict] = field(default_factory=list)


def load_record(path) -> Record:
    path = Path(path)
    meta_p = path / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return Record(path=path, meta=meta,
                  episode=load_jsonl(path / "episode.jsonl"),
                  probs=load_jsonl(path / "probs.jsonl"),
                  # T-122: radar.jsonl also carries per-tick overlay arbitration
                  # rows ({type:"overlay", src,...}) — keep only radar frames
                  # ("ok" rows) so zip-alignment with episode/dc_log is kept.
                  radar=[r for r in load_jsonl(path / "radar.jsonl") if "ok" in r],
                  dc_log=load_jsonl(path / "dc_log.jsonl"),
                  phases=load_jsonl(path / "phases" / "phase_log.jsonl"))


def config_for_record(rec: Record) -> CoreConfig:
    """CoreConfig matching the run's flags. meta.json (schema v2) carries the
    resolved thresholds; older lanes without meta get the CLI defaults."""
    m = rec.meta
    thresh = {name: float(v) for name, v in (m.get("thresholds") or {}).items()}
    for _i, name in ACTIVE_IDS:
        thresh.setdefault(name, 0.5)
    return CoreConfig(
        thresh=thresh,
        button_threshold=0.5,
        stick_threshold=float(m.get("stick_threshold", 0.25)),
        stick_ema=float(m.get("stick_ema", 0.4)),
        btn_min_hold=int(m.get("btn_min_hold", 2)),
    )


# ---------------------------------------------------------------- ball pick (perception, replayed per record version)

def pick_ball_legacy(blobs: list) -> dict | None:
    """pick_ball @bcfa443 (pre-D-31): smallest bright 'own' blob in the size band.
    Reproduces s3dc1's dc_log ball field on 6404/6404 frames."""
    light = [b for b in blobs if b.get("cls") == "own"]
    big = [b["area"] for b in light if b["area"] >= 8]
    if len(light) < 4 or not big:
        return None
    med = float(statistics.median(big))
    cands = [b for b in light
             if 6 <= b["area"] <= 0.7 * med and min(b["r"], b["g"], b["b"]) >= 95]
    return min(cands, key=lambda b: (b["area"], b["x"], b["y"])) if cands else None


def pick_ball_v2(blobs: list) -> dict | None:
    """pick_ball @8237ca3 (D-31 hardened, stateless): size floor 8 with the
    saturated-white exception, bright tier preferred. Pure-stdlib port of
    radar._ball_candidates/_ball_choose so the harness stays cv2-free."""
    light = [b for b in blobs if b.get("cls") == "own"]
    big = [b["area"] for b in light if b["area"] >= 8]
    if len(light) < 4 or not big:
        return None
    med = float(statistics.median(big))
    cands = [b for b in light
             if 3 <= b["area"] <= 0.7 * med
             and min(b["r"], b["g"], b["b"]) >= 95
             and (b["area"] >= 8 or min(b["r"], b["g"], b["b"]) >= 175)]
    if not cands:
        return None
    bright = [b for b in cands if min(b["r"], b["g"], b["b"]) >= 165]
    tier = bright or cands
    return min(tier, key=lambda b: (b["area"], b["x"], b["y"]))


_PICKERS = {"legacy": pick_ball_legacy, "v2": pick_ball_v2}


def pick_ball_for_record(rec: Record) -> str:
    """Which pick_ball produced this record: try each on dc_log's ball field
    (the run's own record of what the controller saw) and keep the best match."""
    if not rec.radar or not rec.dc_log:
        return "legacy"
    best, best_bad = "legacy", None
    for name, fn in _PICKERS.items():
        bad = 0
        for r, d in zip(rec.radar, rec.dc_log):
            ball = fn(r["blobs"]) if r["ok"] else None
            got = {"x": ball["x"], "y": ball["y"]} if ball else None
            if got != d["ball"]:
                bad += 1
        if best_bad is None or bad < best_bad:
            best, best_bad = name, bad
    return best


# ---------------------------------------------------------------- comparison

@dataclass
class PadRow:
    """The pad state a frame produced — what comparison actually means:
    the gamepad sees a button SET + triggers + stick axes; the order the shell
    called press_button in is not observable on the wire."""
    buttons: list
    lt: int
    rt: int
    lx: float
    ly: float


def pad_row_of(cmd: PadCommand) -> PadRow:
    return PadRow(cmd.buttons, cmd.lt, cmd.rt, cmd.lx, cmd.ly)


def compare_pad(ep_row: dict, cmd: PadRow, stick_tol: float = 0.002) -> tuple[bool, list]:
    """Pad-state equality: button set + lt/rt exact; stick within tolerance
    (logged stick is round(EMA(unrounded inputs), 3) — replaying from inputs
    already rounded to 3 decimals can drift the last digit, see audit)."""
    diffs = []
    if set(ep_row["buttons"]) != set(cmd.buttons):
        diffs.append("buttons")
    if ep_row["lt"] != cmd.lt or ep_row["rt"] != cmd.rt:
        diffs.append("triggers")
    if abs(round(cmd.lx, 3) - ep_row["lx"]) > stick_tol:
        diffs.append("lx")
    if abs(round(cmd.ly, 3) - ep_row["ly"]) > stick_tol:
        diffs.append("ly")
    return (not diffs), diffs


def _report(n: int, bad: list, extra: dict) -> dict:
    return {"n": n, "mismatches": len(bad),
            "match_pct": round(100.0 * (n - len(bad)) / max(n, 1), 3),
            "bad": bad[:50], **extra}


# ---------------------------------------------------------------- replay engines

def _radar_state(row: dict | None, pick) -> dict | None:
    if row is None:
        return None
    ok = bool(row.get("ok"))
    return {"ok": ok, "blobs": row.get("blobs") or [],
            "ball": (pick(row["blobs"]) if ok else None)}


def replay_dc(rec: Record, ball_mode: str | None = None) -> dict:
    """G-DC: rebuild dc_log from radar rows + the recorded press stream.

    press_history is reconstructed the way the live loop built it —
    (now_s, frozenset(pressed)) per gated frame, appended BEFORE decide —
    where pressed = episode buttons minus the LB the DC itself appended
    (a switch frame's LB comes from the overlay, not the policy stream).
    now_s is dc_log's own t: the exact clock the live decide() used.
    """
    mode = ball_mode or pick_ball_for_record(rec)
    pick = _PICKERS[mode]
    dc = DefenseController(DefenseConfig())
    hist: deque = deque(maxlen=200)
    bad = []
    radar = {r["i"]: r for r in rec.radar}
    for drow, e in zip(rec.dc_log, rec.episode):
        pressed = set(e["buttons"])
        if drow["action"] == "switch":
            pressed.discard("LEFT_SHOULDER")
        now = drow["t"]
        hist.append((now, frozenset(pressed)))
        rs = _radar_state(radar.get(drow["i"]), pick)
        ok = bool(rs and rs["ok"])
        dec = dc.decide(rs["blobs"] if ok else [], hist, now, True,
                        ball=(rs["ball"] if ok else None))
        if (dec["action"], dec["reason"], dec["state"]) != \
                (drow["action"], drow["reason"], drow["state"]):
            bad.append({"i": drow["i"], "got": [dec["action"], dec["reason"], dec["state"]],
                        "want": [drow["action"], drow["reason"], drow["state"]]})
    return _report(len(rec.dc_log), bad, {"ball_mode": mode})


def replay_pad(rec: Record, cfg: CoreConfig | None = None,
               reset_gap_s: float = 0.5, stick_tol: float = 0.002,
               ball_mode: str | None = None) -> dict:
    """G-Golden: rebuild episode.jsonl's pad stream through PlayCore end-to-end.

    Feeds probs.jsonl (+ radar rows when the run had --defense-controller) into
    the same core the shell drives, applies the hidden-reset heuristic on
    inter-frame gaps, then diffs pad state per frame. Also reports the DC
    decision match for runs that had the overlay on.
    """
    cfg = cfg or config_for_record(rec)
    dc = DefenseController(DefenseConfig()) if rec.dc_log else None
    core = PlayCore(cfg, dc=dc)
    pick = _PICKERS[ball_mode or pick_ball_for_record(rec)]
    radar = {r["i"]: r for r in rec.radar}
    dc_log = {d["i"]: d for d in rec.dc_log}
    fields = {"buttons": 0, "held": 0, "triggers": 0, "lx": 0, "ly": 0}
    dc_bad = 0
    bad = []
    prev_t = None
    for e, p in zip(rec.episode, rec.probs):
        if prev_t is not None and e["t"] - prev_t > reset_gap_s:
            core.reset()                       # hidden non-pitch iterations
        prev_t = e["t"]
        drow = dc_log.get(e["i"])
        now = drow["t"] if drow else e["t"]    # dc_log.t == the live decide clock
        cmd = core.step(p["p"], p["lx_raw"], p["ly_raw"], now,
                        radar_state=_radar_state(radar.get(e["i"]), pick))
        ok, diffs = compare_pad(e, pad_row_of(cmd), stick_tol)
        for f in diffs:
            fields[f] += 1
        if cmd.held != e["held"]:
            fields["held"] += 1
            diffs.append("held")
        if drow and cmd.dc and (cmd.dc["action"], cmd.dc["reason"]) != \
                (drow["action"], drow["reason"]):
            dc_bad += 1
        if not ok or "held" in diffs:
            bad.append({"i": e["i"], "diffs": diffs,
                        "got": {"buttons": cmd.buttons, "lt": cmd.lt, "rt": cmd.rt,
                                "lx": round(cmd.lx, 3), "ly": round(cmd.ly, 3)},
                        "want": {k: e[k] for k in ("buttons", "lt", "rt", "lx", "ly")}})
    return _report(len(rec.episode), bad,
                   {"field_mismatches": fields, "dc_mismatches": dc_bad,
                    "ball_mode": (ball_mode or pick_ball_for_record(rec)),
                    "reset_gap_s": reset_gap_s, "stick_tol": stick_tol})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="record directories to replay")
    ap.add_argument("--gap", type=float, default=0.5,
                    help="inter-frame hole (s) treated as hidden non-pitch reset")
    ap.add_argument("--tol", type=float, default=0.002,
                    help="stick comparison tolerance (log-quantization slack)")
    ap.add_argument("--ball", choices=["legacy", "v2", "auto"], default="auto")
    args = ap.parse_args()
    out = {}
    rc = 0
    for path in args.records:
        rec = load_record(path)
        rep = {"dc": None, "pad": None}
        if rec.dc_log:
            rep["dc"] = replay_dc(rec, None if args.ball == "auto" else args.ball)
        if rec.episode and rec.probs:
            rep["pad"] = replay_pad(rec, reset_gap_s=args.gap, stick_tol=args.tol,
                                    ball_mode=None if args.ball == "auto" else args.ball)
        out[str(path)] = rep
        for gate, r in rep.items():
            if r is not None and r["match_pct"] < 99.0:
                rc = 1
    print(json.dumps(out, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
