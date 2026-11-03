"""Per-button threshold calibration for the BC policy, honestly split (T-128).

Port of the logic proven in out/fc/kbd_trial/threshold_calib.py: a single 0.5
sigmoid cut under-fires low-base-rate buttons, so each button's cut is picked
on the FIRST HALF of the manifest val rows (max event F1 over a fixed grid)
and reported on the SECOND HALF -- the eval half never chooses anything.
Event precision/recall follows the compare_bench convention: press events are
maximal runs of held frames and a predicted event is correct when its time
interval overlaps a true one.

Eval rows resolve exactly like the offline bench: manifest val sessions via
compare_bench.load_eval_rows (--no-split-spec semantics) -> per-session
feature caches -> GRU teacher-forced probabilities. Holdout sessions are
rejected upstream by train_gru.guard_holdout inside load_eval_rows.

Writes --out in the agent/button_thresholds.py schema so
`agent/play_bc_pad.py --button-thresholds <out>` consumes it directly:

    {"schema_version": 1, "thresholds": {"SOUTH": 0.2, ...},
     "default": 0.5, "source": "val=<ids> calib=first-half eval=second-half"}

A token earns a non-default cut only when the honest eval half shows it
BEATING the 0.5 baseline -- a calibrated cut that measurably hurts stays
out of the file (the report keeps every candidate for evidence).

plus <out>.report.json with the full eval-halves detail, plus a printed table.

    python scripts/calibrate_buttons.py \
        --manifest data/manifests/train_manifest_20261103_kbdval.json \
        --ckpt out/fc/bc/gru_kbdval_s42 \
        --out out/fc/bc/button_thresholds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

from agent import compare_bench as cb              # noqa: E402
from agent import train_gru as tg                 # noqa: E402
from agent import button_thresholds as bt         # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS as TOK  # noqa: E402

GRID = (0.20, 0.80, 0.10)        # lo, hi, step -- the proven sweep
FPS_TAGS = ("_10fps", "_30fps")  # kbd lane: fps-variant cache name suffixes


def _cache_rows(path) -> int | None:
    """Row count of a feature-cache npz, or None when unreadable."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "t" in z:
                return int(len(z["t"]))
            if "files" in z:
                return int(len(z["files"]))
    except Exception:
        return None
    return None


def _cache_candidates(row, manifest, cache_dir) -> list:
    """Every cache path that could back one eval row: the canonical
    resolution first, then same-dir fps variants, then the central
    <root>/data/feature_cache/human dir the kbd pipeline promotes into."""
    sid = row["session_id"]
    res = Path(row["cache"])
    seen, out = set(), []

    def add(p):
        s = str(p)
        if s not in seen:
            seen.add(s)
            out.append(s)

    add(res)
    for tag in FPS_TAGS:
        add(res.with_name(res.stem + tag + res.suffix))
        add(res.with_name(sid + tag + ".npz"))
    for root in (manifest.get("root"), str(REPO)):
        if not root:
            continue
        d = Path(root) / "data" / "feature_cache" / "human"
        for name in (f"{sid}.npz", f"{sid}_10fps.npz", f"{sid}_30fps.npz"):
            add(d / name)
    if cache_dir:
        d = Path(cache_dir)
        for name in (f"{sid}.npz", f"{sid}_10fps.npz", f"{sid}_30fps.npz"):
            add(d / "human" / name)
            add(d / name)
    return out


def resolve_eval_cache(row, session, manifest, cache_dir) -> tuple:
    """(cache path, why). When the manifest pins the session's frame count
    and a sibling fps-variant matches it, the variant wins -- the canonical
    <sid>.npz is whatever campaign ran last (the 30fps promotion overwrote
    the 10fps file the kbdval manifest still describes). With no frames pin
    or no matching variant, the canonical resolution stands."""
    want = (session or {}).get("frames")
    cands = _cache_candidates(row, manifest, cache_dir)
    if want is not None:
        for p in cands:
            if _cache_rows(p) == want:
                return p, f"{want} rows == manifest frames"
    for p in cands:
        if Path(p).exists():
            return p, "canonical"
    return row["cache"], "canonical (file missing)"


def event_score(flags, truth, t):
    """compare_bench event-level P/R/F1 for one cut; None when the slice has
    no true events (nothing to be right about)."""
    r = cb.event_pr(flags, truth, t, gap_s=0.0)
    if not r["true_events"]:
        return None
    p = r["precision"] or 0.0
    rc = r["recall"] or 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {"precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1, 4),
            "pred": r["pred_events"], "true": r["true_events"]}


def calibrate(P, T, tt, grid):
    """First half of the concatenated val rows picks each token's cut by
    event F1; second half reports @0.5 and @cut. Returns
    (best {token: cut}, base_eval, cal_eval, halves)."""
    n = len(P)
    half = n // 2
    best, base, cal = {}, {}, {}
    for i, nm in enumerate(TOK):
        truth = T[:, i]
        if not truth[:half].any() and not truth[half:].any():
            continue                     # no presses anywhere in val
        b0 = event_score(P[half:, i] > 0.5, truth[half:], tt[half:])
        if b0:
            base[nm] = b0
        scores = []
        for th in grid:
            r = event_score(P[:half, i] > th, truth[:half], tt[:half])
            if r:
                scores.append((r["f1"], th, r))
        if not scores:
            continue                     # no true events in the calib half
        scores.sort(reverse=True, key=lambda x: x[0])
        best[nm] = round(scores[0][1], 2)
        r = event_score(P[half:, i] > best[nm], truth[half:], tt[half:])
        if r:
            cal[nm] = r
    return best, base, cal, (0, half, n)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Calibrate per-button sigmoid thresholds on the first "
                    "half of the manifest val rows; report the second half.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True,
                    help="TorchScript GRU-BC checkpoint; sibling .json meta "
                         "supplies feature_layout (fallback emb+radar)")
    ap.add_argument("--out", required=True,
                    help="threshold file in the agent/button_thresholds.py "
                         "schema (a <out>.report.json sibling carries the "
                         "eval detail)")
    ap.add_argument("--grid", default="%.2f:%.2f:%.2f" % GRID,
                    help="lo:hi:step threshold sweep (default %(default)s)")
    ap.add_argument("--cache-dir", default=None,
                    help="feature cache dir override (default: cache next to "
                         "each session, compare_bench convention)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import torch

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    # Same seam compare_bench uses with --no-split-spec: manifest val
    # sessions, holdout rejected by guard_holdout inside.
    cfg = argparse.Namespace(split_spec=None, no_split_spec=True,
                             gru=[args.ckpt], cache_dir=args.cache_dir)
    eval_rows, _src = cb.load_eval_rows(cfg, manifest)
    sess_by_id = {s["id"]: s for s in manifest.get("sessions") or []}
    cache_why = {}
    for r in eval_rows:
        r["cache"], why = resolve_eval_cache(
            r, sess_by_id.get(r["session_id"]), manifest, args.cache_dir)
        cache_why[r["session_id"]] = (r["cache"], why)
        print(f"[eval] {r['session_id']} rows {r['row_start']}:{r['row_end']} "
              f"cache={r['cache']} ({why})")
    blocks = cb.load_eval_blocks(eval_rows)
    if not blocks:
        print("[abort] no eval blocks (manifest has no val sessions?)")
        return 2

    meta = {}
    sib = Path(args.ckpt).with_suffix(".json")
    if sib.exists():
        try:
            meta = json.loads(sib.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    layout = meta.get("feature_layout") or "emb+radar"

    device = (args.device if args.device != "auto"
              else ("cuda" if torch.cuda.is_available() else "cpu"))
    mats = [tg.feature_matrix(
        b["_cache"], tg.resolve_layout(b["_cache"], layout)
    )[b["row_start"]:b["row_end"]] for b in blocks]
    P, _axes = cb.predict_gru(args.ckpt, mats, device)
    T = np.concatenate([b["truth_b"] for b in blocks]) > 0.5
    tt = np.concatenate([b["t"] for b in blocks])
    session_ids = [b["session_id"] for b in blocks]

    lo, hi, step = [float(x) for x in args.grid.split(":")]
    grid = [round(float(c), 4)
            for c in np.arange(lo, hi + 1e-9, step)]
    best, base, cal, (c0, half, n) = calibrate(P, T, tt, grid)
    print(f"val rows {n} (sessions: {', '.join(session_ids)}) "
          f"calibrate [{c0}:{half}] eval [{half}:{n}]  device={device} "
          f"layout={layout}")

    print("\n%-15s %6s | %-28s | %-28s"
          % ("button", "thr", "default@0.5 (prec/rec/f1)", "calibrated (prec/rec/f1)"))
    for nm in sorted(set(base) | set(cal),
                     key=lambda k: -(base.get(k, {}).get("true", 0) or 0)):
        def f(x):
            return ("%.2f/%.2f/%.2f (%d/%d)"
                    % (x["precision"], x["recall"], x["f1"],
                       x["pred"], x["true"])) if x else "n/a"
        print("%-15s %6s | %-28s | %-28s"
              % (nm, best.get(nm, 0.5), f(base.get(nm)), f(cal.get(nm))))

    # Only calibrated cuts that BEAT the 0.5 baseline on the held-out eval
    # half ship in the file -- a cut that measurably hurts (or cannot be
    # compared, no eval-half events) keeps the default.
    shipped = {nm: best[nm] for nm in TOK
               if nm in best and nm in cal and nm in base
               and cal[nm]["f1"] > base[nm]["f1"]}
    dropped = {nm: best[nm] for nm in best if nm not in shipped}
    if dropped:
        print("\nkept at default (calibrated cut did not beat 0.5 on the "
              f"eval half): {dropped}")

    doc = {"schema_version": bt.SCHEMA_VERSION,
           "thresholds": shipped,
           "default": 0.5,
           "source": (f"val={'+'.join(session_ids)} "
                      "calib=first-half eval=second-half")}
    bt.parse(doc)          # self-check: what we emit must pass the loader
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    report = {"kind": "button_threshold_calib", "schema_version": 1,
              "created_by": "scripts/calibrate_buttons.py (T-128)",
              "manifest": str(args.manifest), "ckpt": str(args.ckpt),
              "device": device, "feature_layout": layout, "grid": grid,
              "val_sessions": session_ids, "val_rows": n,
              "calib_rows": [c0, half], "eval_rows": [half, n],
              "caches": {sid: {"path": p, "why": w}
                         for sid, (p, w) in cache_why.items()},
              "thresholds": shipped, "candidates": best,
              "dropped": dropped, "default_eval": base,
              "calibrated_eval": cal}
    rep = out.with_suffix(out.suffix + ".report.json")
    rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n-> {out}")
    print(f"-> {rep}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
