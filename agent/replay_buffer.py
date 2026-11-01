"""Day 2 of the continuous-learning loop: assemble a training set from validated human sessions.

Only human-labelled episodes may enter training — a bot session is evidence for evaluation, never a label
(see PLAN_CL_V1.md). This script:

  * keeps only sessions whose `verdict.json` says VALID and whose provenance is human_* —
    `run_*` demo dirs count too, but only when their meta.json declares a human episode_type,
  * honours a locked, session-level holdout (`out/fc/bc/holdout.json`) so a checkpoint can never be scored
    on frames it trained on,
  * weights corrections above demos, so a handful of frames that fix a real failure are not drowned out by
    hours of ordinary play,
  * writes `<out>.npz` (files/buttons/axes/session_ids/weights) + `<out>.json` manifest.

    python agent/replay_buffer.py                       # auto-discover out/fc/dataset/*
    python agent/replay_buffer.py --correction-weight 3 --out out/fc/bc/replay_v2.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_bc_dataset import load_session  # noqa: E402

OUT = REPO / "out" / "fc"
DATASET = OUT / "dataset"
HOLDOUT_LOCK = OUT / "bc" / "holdout.json"


def _verdict(d: Path) -> dict:
    vf = d / "verdict.json"
    if vf.exists():
        try:
            return json.loads(vf.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _episode_type(d: Path, v: dict) -> str:
    if v.get("episode_type"):
        return str(v["episode_type"])
    mf = d / "meta.json"
    if mf.exists():
        try:
            return str(json.loads(mf.read_text(encoding="utf-8")).get("episode_type") or "")
        except Exception:
            pass
    if d.name.startswith("run_"):
        # run_* episodes (run_<date>_humandemo<n> and live bot runs alike) enter ONLY via
        # a readable meta.json episode_type above — never via the name heuristic below,
        # so an un-labelled run_* bot dir can never leak into training labels.
        return ""
    return "human_demo" if d.name.startswith(("session", "human", "corr")) else ""


def discover() -> list[dict]:
    rows = []
    for d in sorted(DATASET.iterdir()) if DATASET.is_dir() else []:
        if not d.is_dir() or not (d / "dataset.jsonl").exists():
            continue
        v = _verdict(d)
        rows.append({"dir": d, "name": d.name, "type": _episode_type(d, v),
                     "state": v.get("state"), "frames": (v.get("actions") or {}).get("frames")})
    return rows


def _load_lock() -> list[str]:
    if HOLDOUT_LOCK.exists():
        try:
            return list(json.loads(HOLDOUT_LOCK.read_text(encoding="utf-8")).get("sessions") or [])
        except Exception:
            return []
    return []


def _save_lock(names: list[str], reason: str) -> None:
    HOLDOUT_LOCK.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT_LOCK.write_text(json.dumps({"sessions": names, "reason": reason,
                                        "locked": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")},
                                       indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "bc" / "replay_current.npz"))
    ap.add_argument("--correction-weight", type=float, default=2.0)
    ap.add_argument("--correction-share", type=float, default=None,
                    help="target fraction of total sample weight owned by correction frames "
                         "(IWR-style ~0.5); overrides --correction-weight when set")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--allow-invalid", action="store_true",
                    help="include sessions without a VALID verdict (dev only — never for a real round)")
    ap.add_argument("--lock-holdout", default=None,
                    help="session name to lock as holdout (default: newest VALID human session when >=2 exist)")
    args = ap.parse_args()

    found = [r for r in discover() if r["type"] in ("human_demo", "human_correction")]
    if not found:
        print("[abort] không có phiên người chơi nào (out/fc/dataset/*/dataset.jsonl)")
        return 2
    usable = [r for r in found if r["state"] == "VALID" or args.allow_invalid]
    skipped = [r for r in found if r not in usable]
    for r in skipped:
        print(f"[skip] {r['name']}: verdict={r['state']} (dùng --allow-invalid để ép)")

    lock = _load_lock()
    if args.lock_holdout:
        lock = [args.lock_holdout]
        _save_lock(lock, "explicit --lock-holdout")
    elif not lock and len(usable) >= 2:
        lock = [usable[-1]["name"]]
        _save_lock(lock, "auto: newest VALID human session")
        print(f"[holdout] khoá phiên {lock[0]} (không bao giờ dùng để train)")
    elif not lock:
        print("[holdout] CHƯA khoá được holdout: cần >=2 phiên người VALID (hiện %d)" % len(usable))

    train_rows = [r for r in usable if r["name"] not in lock]
    hold_rows = [r for r in usable if r["name"] in lock]
    if not train_rows:
        print("[abort] không còn phiên nào để train sau khi trừ holdout")
        return 2

    def build(rows: list[dict], weight_map: dict[str, float]):
        files, buttons, axes, sids, weights = [], [], [], [], []
        for sid, r in enumerate(rows):
            f, b, a = load_session(r["dir"], args.stride)
            files += f
            buttons += b
            axes += a
            sids += [sid] * len(f)
            weights += [weight_map[r["name"]]] * len(f)
            print(f"  + {r['name']:<18s} {r['type']:<17s} {len(f):5d} frame  w={weight_map[r['name']]}")
        return (np.array(files), np.stack(buttons) if buttons else np.zeros((0, 21), np.float32),
                np.stack(axes).astype(np.float32) if axes else np.zeros((0, 2), np.float32),
                np.array(sids, dtype=np.int32), np.array(weights, dtype=np.float32))

    wmap = {r["name"]: (args.correction_weight if r["type"] == "human_correction" else 1.0) for r in train_rows}
    files, buttons, axes, sids, weights = build(train_rows, wmap)
    # IWR (Mandlekar 2020): interventions should own a target share of the batch (~50%), not a
    # fixed multiplier — a flat weight still drowns corrections once demo hours pile up.
    is_corr = np.array([train_rows[int(s)]["type"] == "human_correction" for s in sids])
    if args.correction_share is not None:
        n_corr, n_demo = int(is_corr.sum()), int((~is_corr).sum())
        if n_corr and n_demo and 0.0 < args.correction_share < 1.0:
            eff_w = args.correction_share * n_demo / ((1.0 - args.correction_share) * n_corr)
            weights = np.where(is_corr, eff_w, 1.0).astype(np.float32)
            print(f"[share] correction weight {eff_w:.1f}x/frame -> {args.correction_share:.0%} "
                  f"of total weight ({n_corr} corr vs {n_demo} demo frames)")
        else:
            print("[warn] --correction-share bỏ qua: cần correction+demo frames và share trong (0,1)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, files=files, buttons=buttons, axes=axes, session_ids=sids, weights=weights)

    demo_n = int((~is_corr).sum())
    corr_n = int(is_corr.sum())
    manifest = {"npz": str(out), "frames": int(len(files)), "sessions": len(train_rows),
                "demo_frames": demo_n, "correction_frames": corr_n,
                "correction_weight": args.correction_weight,
                "correction_share": args.correction_share,
                "correction_weight_effective": round(float(weights[is_corr].mean()), 3) if corr_n else None,
                "anchor_share": round(demo_n / max(1, len(files)), 3),
                "holdout": lock, "holdout_sessions": [r["name"] for r in hold_rows],
                "per_session": [{"name": r["name"], "type": r["type"], "frames": int((sids == i).sum())}
                                for i, r in enumerate(train_rows)]}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[replay] {out}  frames={len(files)} sessions={len(train_rows)} "
          f"demo={demo_n} correction={corr_n} anchor_share={manifest['anchor_share']}")
    if manifest["anchor_share"] < 0.15:
        print("[warn] anchor share < 15% — tăng dữ liệu demo gốc trước khi tin vòng incremental")

    if hold_rows:
        hfiles, hb, ha, hs, hw = build(hold_rows, {r["name"]: 1.0 for r in hold_rows})
        hout = out.with_name(out.stem + "_holdout.npz")
        np.savez_compressed(hout, files=hfiles, buttons=hb, axes=ha, session_ids=hs, weights=hw)
        print(f"[holdout] {hout}  frames={len(hfiles)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
