"""Auto ball-event counters + command/event correlation for a finished run (PLAN_FC_V2 M1).

Sources (read-only):
  <run>/radar.jsonl   per recorded frame: blob list -> pick_ball() 'ball candidate' track.
                      NOTE: pick_ball is a heuristic -- the candidate is not guaranteed to be
                      the ball; teleports in the track are mostly re-picks, not real ball speed.
  <run>/episode.jsonl per recorded (gate=1) frame: t, buttons -> command-side press timeline.
  <run>/video.mp4     256x256 replay, one video frame per episode row -> motion timeline.

Metrics produced per run (JSON + MD in out/fc/analysis/):
  - ball speed distribution (p50/p90/max, radar-fraction/s) over consecutive candidate pairs;
  - 'speed events' at heuristic thresholds (pass~>1.5, shot~>4.0 frac/s -- both reported);
    physically impossible steps (>~0.45 frac/s ~ >45 m/s) are flagged as candidate re-picks;
  - command press counts/rates per active second (rising edges, EAST+SOUTH = pass family);
  - command<->event correlation at lag 0-2 s (Pearson on 0.5 s bins + matched-press fraction).

ALL events are proxies pending human ground truth (P0c labels >=50 events): nothing here is a
verified pass/shot. Runs without radar.jsonl report command-side metrics only.

    python agent/score_events.py --dir out/fc/run_20261101_live
    python agent/score_events.py --dir out/fc/run_20261021_live            # radar skipped
    python agent/score_events.py --dir out/fc/run_20261101_live --max-frames 500
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO / "agent"))
ANALYSIS_DIR = REPO / "out" / "fc" / "analysis"

from radar import pick_ball  # noqa: E402

BUTTONS = ["EAST", "WEST", "NORTH", "SOUTH", "LEFT_SHOULDER", "RIGHT_SHOULDER",
           "LEFT_TRIGGER", "RIGHT_TRIGGER"]
CMD_BUTTONS = ("EAST", "SOUTH")          # pass-family commands per P0a card
SPEED_THRESHOLDS = (1.5, 4.0)            # frac/s: pass-ish / shot-ish heuristics from the card
PLAUSIBLE_MAX = 0.45                     # ~45 m/s in x: faster = candidate re-pick, not ball motion
PLAUSIBLE_EVENT_LO = 0.15                # lower edge of the 'fast but plausible' band
BIN_S = 0.5
LAGS_S = (0.0, 0.5, 1.0, 1.5, 2.0)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _press_edges(rows: list[dict]) -> dict[str, list[float]]:
    """Rising-edge times per button (same convention as eval_run.py command_presses)."""
    times: dict[str, list[float]] = {b: [] for b in BUTTONS}
    prev: set[str] = set()
    for r in rows:
        bs = set(r.get("buttons") or [])
        for b in bs - prev:
            if b in times:
                times[b].append(float(r["t"]))
        prev = bs
    return times


def _active_seconds(ts: list[float]) -> tuple[float, float]:
    """Active seconds = sum of inter-frame gaps <= 3x median gap (capture pauses excluded)."""
    dts = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    if not dts:
        return 0.0, 0.5
    cap = max(0.5, 3.0 * statistics.median(dts))
    return sum(d for d in dts if d <= cap), cap


def _ball_track(radar_rows: list[dict]) -> list[tuple[float, float, float]]:
    track = []
    for r in radar_rows:
        if not r.get("ok"):
            continue
        ball = pick_ball(r.get("blobs") or [])
        if ball:
            track.append((float(r["t"]), float(ball["x"]), float(ball["y"])))
    return track


def _speeds(track: list[tuple[float, float, float]], gap_cap: float) -> list[dict]:
    out = []
    for a, b in zip(track, track[1:]):
        dt = b[0] - a[0]
        if dt <= 0 or dt > gap_cap:
            continue
        dist = math.hypot(b[1] - a[1], b[2] - a[2])
        out.append({"t": round(b[0], 3), "dt": round(dt, 3), "dist": round(dist, 4),
                    "speed": dist / dt, "plausible": dist / dt <= PLAUSIBLE_MAX})
    return out


def _events(speeds: list[dict], lo: float, hi: float = math.inf,
            refractory_s: float = 0.5) -> tuple[list[dict], list[dict]]:
    """Contiguous runs of lo<speed<=hi (a 'crossing'), merged when <refractory_s apart.

    Returns (crossings, merged_events). Runs are computed on the UNfiltered series, so a
    sub-threshold or over-hi step breaks the run -- band events count correctly."""
    runs: list[dict] = []
    cur = None
    for s in speeds:
        if lo < s["speed"] <= hi:
            if cur is None:
                cur = {"t_start": s["t"], "t_end": s["t"], "peak": s["speed"], "frames": 1}
            else:
                cur["t_end"] = s["t"]
                cur["peak"] = max(cur["peak"], s["speed"])
                cur["frames"] += 1
        else:
            if cur is not None:
                runs.append(cur)
                cur = None
    if cur is not None:
        runs.append(cur)
    merged: list[dict] = []
    for e in runs:
        if merged and e["t_start"] - merged[-1]["t_end"] < refractory_s:
            merged[-1]["t_end"] = e["t_end"]
            merged[-1]["peak"] = max(merged[-1]["peak"], e["peak"])
            merged[-1]["frames"] += e["frames"]
        else:
            merged.append(dict(e))
    for e in runs + merged:
        e["t"] = e["t_start"]
        e["peak"] = round(e["peak"], 2)
        e["t_start"], e["t_end"] = round(e["t_start"], 2), round(e["t_end"], 2)
    return runs, merged


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(y) < 3:
        return None
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def _correlate(press_ts: list[float], event_ts: list[float], t_end: float,
               active_s: float) -> dict:
    n_bins = max(1, int(math.ceil(t_end / BIN_S)))
    cmd = np.zeros(n_bins)
    evt = np.zeros(n_bins)
    for t in press_ts:
        cmd[min(n_bins - 1, int(t / BIN_S))] += 1
    for t in event_ts:
        evt[min(n_bins - 1, int(t / BIN_S))] += 1
    pear = []
    for lag in LAGS_S:
        k = int(round(lag / BIN_S))
        x = cmd[: n_bins - k] if k else cmd
        y = evt[k:] if k else evt
        pear.append({"lag_s": lag, "pearson_r": _pearson(list(x), list(y))})
    ev_rate = len(event_ts) / active_s if active_s > 0 else 0.0
    matched = []
    for lag in LAGS_S:
        hit = sum(1 for t in press_ts if any(t <= e <= t + lag for e in event_ts))
        frac = hit / len(press_ts) if press_ts else 0.0
        expect = min(1.0, ev_rate * lag) if lag > 0 else 0.0
        matched.append({"lag_s": lag, "presses_matched": hit, "frac": round(frac, 3),
                        "expected_frac_uniform": round(expect, 3),
                        "lift": round(frac / expect, 2) if expect > 0 else None})
    return {"pearson_binned": pear, "press_to_event": matched,
            "n_presses": len(press_ts), "n_events": len(event_ts)}


def _video_motion(run: Path, max_frames: int | None) -> dict:
    video = run / "video.mp4"
    if not video.exists():
        return {"available": False, "reason": "no video.mp4"}
    try:
        import cv2
    except Exception as exc:
        return {"available": False, "reason": f"cv2 import: {exc}"}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"available": False, "reason": "cannot open video.mp4"}
    diffs: list[float] = []
    prev = None
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if max_frames and n > max_frames:
            break
        g = cv2.cvtColor(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.int16)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    if not diffs:
        return {"available": True, "frames_read": n, "diffs": 0}
    return {"available": True, "frames_read": n,
            "motion_mean": round(float(np.mean(diffs)), 2),
            "motion_p50": round(float(np.percentile(diffs, 50)), 2),
            "motion_p90": round(float(np.percentile(diffs, 90)), 2),
            "motion_max": round(float(np.max(diffs)), 2),
            "note": "mean |diff| of 64x64 gray between consecutive 256px replay frames; "
                    "video frame k+1 aligns 1:1 with episode row k."}


def score_run(run: Path, max_frames: int | None) -> dict:
    ep = _load_jsonl(run / "episode.jsonl")
    radar_path = run / "radar.jsonl"
    radar = _load_jsonl(radar_path)
    if max_frames:
        ep = ep[:max_frames]
        radar = radar[:max_frames]

    ts = [float(r["t"]) for r in ep]
    t_end = ts[-1] if ts else 0.0
    active_s, gap_cap = _active_seconds(ts)
    presses = _press_edges(ep)
    cmd_ts = sorted(t for b in CMD_BUTTONS for t in presses.get(b, []))
    command = {
        "episode_rows": len(ep),
        "t_end_s": round(t_end, 1),
        "active_seconds": round(active_s, 1),
        "presses_by_button": {b: len(presses[b]) for b in BUTTONS if presses[b]},
        "cmd_buttons": list(CMD_BUTTONS),
        "cmd_presses": len(cmd_ts),
        "cmd_per_active_s": round(len(cmd_ts) / active_s, 3) if active_s else None,
        "cmd_per_active_min": round(60 * len(cmd_ts) / active_s, 1) if active_s else None,
    }

    out = {
        "run": run.name,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "command_side": command,
        "video_motion": _video_motion(run, max_frames),
        "proxy_notice": "ALL events are heuristic proxies pending human ground truth (P0c); "
                        "no event here is a verified pass/shot.",
    }

    if not radar:
        out["radar"] = {"available": False, "reason": "no radar.jsonl -- radar metrics skipped"}
        return out

    ok_rows = [r for r in radar if r.get("ok")]
    track = _ball_track(radar)
    speeds = _speeds(track, gap_cap)
    spd = sorted(s["speed"] for s in speeds)
    impl = [s for s in speeds if not s["plausible"]]
    ball = {
        "available": True,
        "radar_rows": len(radar), "ok_rows": len(ok_rows),
        "ok_pct": round(100 * len(ok_rows) / len(radar), 1) if radar else None,
        "ball_rows": len(track),
        "ball_coverage_pct": round(100 * len(track) / len(ok_rows), 1) if ok_rows else None,
        "speed_pairs": len(speeds),
        "speed_stats_frac_s": {
            "p50": round(float(np.percentile(spd, 50)), 3) if spd else None,
            "p90": round(float(np.percentile(spd, 90)), 2) if spd else None,
            "max": round(max(spd), 2) if spd else None,
            "mean": round(float(np.mean(spd)), 3) if spd else None,
        },
        "implausible_share_pct": round(100 * len(impl) / len(speeds), 1) if speeds else None,
        "implausible_note": f"speed>{PLAUSIBLE_MAX} frac/s ~ >45 m/s: physically impossible "
                            "for a ball = candidate re-pick/teleport, not real motion.",
    }
    ev_blocks = {}
    for thr in SPEED_THRESHOLDS:
        runs, evs = _events(speeds, thr)
        ev_blocks[str(thr)] = {
            "crossings": len(runs),
            "events": len(evs),
            "frames_over": sum(1 for s in speeds if s["speed"] > thr),
            "events_per_active_min": round(60 * len(evs) / active_s, 2) if active_s else None,
            "sample": evs[:40],
            "note": f"speed>{thr} frac/s is inside the implausible band: these are mostly "
                    "candidate teleports/re-picks, NOT verified passes/shots.",
        }
    band_runs, band = _events(speeds, PLAUSIBLE_EVENT_LO, PLAUSIBLE_MAX)
    ev_blocks["plausible_band"] = {
        "band_frac_s": [PLAUSIBLE_EVENT_LO, PLAUSIBLE_MAX],
        "crossings": len(band_runs),
        "events": len(band),
        "events_per_active_min": round(60 * len(band) / active_s, 2) if active_s else None,
        "sample": band[:40],
        "note": "fast-but-physically-plausible candidate motion (~7-45 m/s): the only band "
                "where real passes/shots could live; still a proxy pending P0c labels.",
    }
    ball["speed_events"] = ev_blocks
    out["radar"] = ball

    corr = {}
    for label, evs in (("thr_1.5", _events(speeds, 1.5)[1]),
                       ("thr_4.0", _events(speeds, 4.0)[1]),
                       ("plausible_band", band)):
        corr[label] = _correlate(cmd_ts, [e["t"] for e in evs], t_end, active_s)
    out["correlation_cmd_event"] = corr
    return out


def _md(rep: dict) -> str:
    L = []
    L.append(f"# Ball-event metrics (proxy) — {rep['run']}")
    L.append("")
    L.append(f"Generated: {rep['generated']}")
    L.append("")
    L.append(f"> {rep['proxy_notice']}")
    L.append("")
    c = rep["command_side"]
    L.append("## Command side (episode.jsonl)")
    L.append("")
    L.append(f"- episode rows: {c['episode_rows']}  active: {c['active_seconds']}s  t_end: {c['t_end_s']}s")
    L.append(f"- presses by button: {c['presses_by_button']}")
    L.append(f"- cmd presses ({'+'.join(c['cmd_buttons'])}): **{c['cmd_presses']}** "
             f"= {c['cmd_per_active_s']}/act-s = {c['cmd_per_active_min']}/act-min")
    L.append("")
    r = rep.get("radar", {})
    L.append("## Radar / ball-candidate side (radar.jsonl)")
    L.append("")
    if not r.get("available"):
        L.append(f"- **radar metrics skipped** — {r.get('reason')}")
    else:
        s = r["speed_stats_frac_s"]
        L.append(f"- rows: {r['radar_rows']} ok={r['ok_pct']}%  ball-candidate rows: {r['ball_rows']} "
                 f"({r['ball_coverage_pct']}% of ok)")
        L.append(f"- speed dist (frac/s): p50={s['p50']} p90={s['p90']} max={s['max']} "
                 f"mean={s['mean']} (pairs={r['speed_pairs']})")
        L.append(f"- implausible steps (>{PLAUSIBLE_MAX} frac/s ~ >45 m/s): "
                 f"{r['implausible_share_pct']}% — candidate re-picks, not real ball speed")
        L.append("")
        L.append("| threshold | crossings | events(merged) | /act-min | frames>thr | note |")
        L.append("|---|---|---|---|---|---|")
        for k, b in r["speed_events"].items():
            L.append(f"| {k} | {b['crossings']} | {b['events']} | {b.get('events_per_active_min')} | "
                     f"{b.get('frames_over', '-')} | {b['note'][:70]} |")
        L.append("")
        L.append("## Command ↔ event correlation (cmd = EAST+SOUTH rising edges)")
        L.append("")
        for label, cr in rep.get("correlation_cmd_event", {}).items():
            L.append(f"### events {label} ({cr['n_events']} events vs {cr['n_presses']} presses)")
            L.append("")
            L.append("| lag s | Pearson r | presses matched | frac | expected | lift |")
            L.append("|---|---|---|---|---|---|")
            pears = {p["lag_s"]: p["pearson_r"] for p in cr["pearson_binned"]}
            for m in cr["press_to_event"]:
                L.append(f"| {m['lag_s']} | {pears.get(m['lag_s'])} | {m['presses_matched']} | "
                         f"{m['frac']} | {m['expected_frac_uniform']} | {m['lift']} |")
            L.append("")
    v = rep.get("video_motion", {})
    L.append("## Video motion (video.mp4, 256px replay)")
    L.append("")
    if v.get("available"):
        L.append(f"- frames read: {v['frames_read']}  mean|diff| p50={v.get('motion_p50')} "
                 f"p90={v.get('motion_p90')} max={v.get('motion_max')}")
        L.append(f"- {v.get('note')}")
    else:
        L.append(f"- skipped — {v.get('reason')}")
    L.append("")
    L.append("## Caveats")
    L.append("")
    L.append("- pick_ball() is a heuristic ball CANDIDATE (radar '+', marker, fragments); "
             "teleports are re-picks, not ball speed.")
    L.append("- speed thresholds 1.5/4.0 frac/s are card-specified heuristics; at these speeds "
             "events are dominated by candidate re-picks. Real passes likely live in the "
             f"{PLAUSIBLE_EVENT_LO}-{PLAUSIBLE_MAX} frac/s band.")
    L.append("- Both sides are proxies: command presses are model outputs, not completed "
             "passes; correlation ≠ causation. Calibrate with ≥50 human labels (P0c).")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True, help="run dir (repeatable)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap episode/radar rows and video frames processed")
    ap.add_argument("--out", default=str(ANALYSIS_DIR))
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for d in args.dir:
        run = Path(d)
        if not (run / "episode.jsonl").exists():
            print(f"[skip] {run}: no episode.jsonl")
            rc = 2
            continue
        rep = score_run(run, args.max_frames)
        jpath = outdir / f"score_events_{run.name}.json"
        mpath = outdir / f"score_events_{run.name}.md"
        jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        mpath.write_text(_md(rep), encoding="utf-8")
        c = rep["command_side"]
        r = rep.get("radar", {})
        print(f"[score] {run.name}: cmd_presses={c['cmd_presses']} active_s={c['active_seconds']} "
              f"radar={'yes' if r.get('available') else 'skipped'}")
        print(f"[score] wrote {jpath} + {mpath}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
