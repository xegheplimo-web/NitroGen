"""Offline replay validation for the D-31 pick_ball fix (job fcp0).

Replays legacy pick_ball vs new BallPicker over recorded sequences and reports
the artifact metrics the gate checks:

  * frames-with-pick, top repeated pick coords (pitch marks dominate legacy)
  * static stretches: frames inside a run of >=3 consecutive picks at the
    BIT-IDENTICAL position (the metric that read ~15% before the fix)
  * near-static variant (picks within 1px of previous pick)

    .venv/Scripts/python.exe agent/replay_pickball.py \
        --radar out/fc/pad_run_s3_dc1/radar.jsonl
    .venv/Scripts/python.exe agent/replay_pickball.py --t1r2 out/fc/t1r2_live_defense
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from agent import radar
except ImportError:
    import radar

import cv2  # noqa: E402  (only needed for --t1r2 PNG re-extract)


def replay(pick, rows):
    """pick: callable(blobs, t) -> blob|None. rows: radar.jsonl dicts."""
    picks = []
    for r in rows:
        picks.append((r.get("t"), pick(r.get("blobs") or [], r.get("t"))
                      if r.get("ok") else None))
    return picks


def static_stretch_frames(picks, eps):
    """Indices of frames inside a run of >=3 consecutive picks at ~same pos."""
    out = set()
    run = []
    prev = None
    for k, (t, p) in enumerate(picks):
        same = (p is not None and prev is not None and prev[0] is not None
                and t - prev[1] < 0.5
                and abs(p["x"] - prev[0][0]) <= eps
                and abs(p["y"] - prev[0][1]) <= eps)
        if same:
            run.append(k)        # run holds continuation frames only
        else:
            if len(run) >= 2:    # start frame + >=2 continuations = >=3-run
                out.update([run[0] - 1] + run)
            run = []
        prev = ((p["x"], p["y"]) if p else None, t)
    if len(run) >= 2:
        out.update([run[0] - 1] + run)
    return out


def report(label, picks, n_rows):
    n_pick = sum(1 for _t, p in picks if p)
    top = Counter((p["x"], p["y"]) for _t, p in picks if p).most_common(8)
    ident = static_stretch_frames(picks, 0.0)
    near = static_stretch_frames(picks, 0.005)
    print(f"[{label}]")
    print(f"  picks: {n_pick}/{n_rows} ({100 * n_pick / n_rows:.1f}%)")
    print(f"  static stretches (identical, run>=3): {len(ident)} frames "
          f"= {100 * len(ident) / n_rows:.2f}%")
    print(f"  static stretches (<=1px, run>=3):     {len(near)} frames "
          f"= {100 * len(near) / n_rows:.2f}%")
    print(f"  top repeated coords: {top}")
    return {"picks": n_pick, "ident": len(ident), "near": len(near), "top": top}


def run_radar_jsonl(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    ok_rows = [r for r in rows if r.get("ok")]
    print(f"{path}: {len(rows)} rows, {len(ok_rows)} ok")
    n = len(ok_rows)

    legacy = replay(lambda blobs, t: radar.pick_ball(blobs), ok_rows)
    report("legacy pick_ball (stateless)", legacy, n)

    new_stateless = replay(lambda blobs, t: radar.pick_ball(blobs), ok_rows)
    del new_stateless  # same object; legacy IS stateless pick_ball

    picker = radar.BallPicker()
    fixed = replay(lambda blobs, t: picker.pick(blobs, t), ok_rows)
    res = report("BallPicker (temporal fix)", fixed, n)

    # how many picks sit at a confirmed artifact coordinate
    marks = [(0.085, 0.6651), (0.1806, 0.5424), (0.4742, 0.107)]
    for name, ps in (("legacy", legacy), ("BallPicker", fixed)):
        hit = sum(1 for _t, p in ps if p
                  and any(abs(p["x"] - mx) < 0.005 and abs(p["y"] - my) < 0.005
                          for mx, my in marks))
        print(f"  picks at top-3 artifact coords [{name}]: {hit}")
    return res


def run_t1r2(run_dir):
    """Re-extract blobs from the saved before-PNGs, feed BallPicker in trial
    order (before-PNG ~ t_cmd - 1s), compare legacy vs fixed picks at the
    artifact coords recorded live.

    The before-PNGs ARE the radar crop (defense gate evidence), so extract
    runs with box=(0,0,1,1) -- the live stream's default box would crop a
    sub-region of the crop and yield garbage blobs."""
    run_dir = Path(run_dir)
    recs = [json.loads(l) for l in (run_dir / "records.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{run_dir}: {len(recs)} records")
    marks = [(0.4742, 0.1162), (0.4742, 0.1166), (0.1725, 0.5321)]

    picker = radar.BallPicker()
    n_eval = n_live_mark = n_legacy_mark = n_fixed_mark = n_fixed_none = 0
    for rec in recs:
        png = run_dir / rec["png_before"]
        if not png.exists():
            continue
        img = cv2.imread(str(png))
        if img is None:
            continue
        res = radar.extract(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                            box=(0., 0., 1., 1.))
        if not res.get("ok"):
            continue
        n_eval += 1
        t = float(rec.get("t_cmd", 0.0)) - 1.0
        legacy = radar.pick_ball(res["blobs"])
        fixed = picker.pick(res["blobs"], t)
        at_mark = lambda p: bool(p) and any(abs(p["x"] - mx) < 0.005
                                            and abs(p["y"] - my) < 0.005
                                            for mx, my in marks)
        live_ball = (rec.get("defense_context") or {}).get("ball")
        n_live_mark += at_mark(live_ball)
        n_legacy_mark += at_mark(legacy)
        n_fixed_mark += at_mark(fixed)
        n_fixed_none += fixed is None
    print(f"  evaluable before-PNGs: {n_eval}")
    print(f"  live-stored ball at artifact coords: {n_live_mark}  (the bug, as recorded)")
    print(f"  legacy pick_ball re-pick at marks:   {n_legacy_mark}")
    print(f"  BallPicker at artifact coords:       {n_fixed_mark}")
    print(f"  BallPicker returned no pick:         {n_fixed_none}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--radar", default=str(REPO / "out/fc/pad_run_s3_dc1/radar.jsonl"))
    ap.add_argument("--t1r2", default=None, help="t1r2 run dir with records.jsonl+PNGs")
    args = ap.parse_args()
    if args.radar:
        run_radar_jsonl(args.radar)
        print()
    if args.t1r2:
        run_t1r2(args.t1r2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
