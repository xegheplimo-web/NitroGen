"""kb3: combined replay buffer (session1 + humandemo1_kb2) with idle-frame downweighting.

replay_buffer.py auto-discovery does not recognise run_20261101_humandemo1_kb2 (its name prefix is
not in ("session", "human", "corr")), and 40.1% of the two source sessions combined are fully idle
frames — so "stand still" is the majority class and the policy learns it. This script builds the
union explicitly and gives every fully-idle frame (no button AND no stick, |lx|,|ly| <= 0.01)
weight 0.25 while every other frame keeps 1.0. train_bc.py already honours npz["weights"].

Locked holdout (session2) and invalid sessions (session3: zero labels) are never touched here —
they are simply not in SOURCES.

    .venv/Scripts/python.exe agent/build_replay_kb3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

BC = REPO / "out" / "fc" / "bc"

# (source npz, session_id in output). Distinct session_ids keep train_bc.Session's frame stacks
# from crossing the session1 -> kb2 boundary.
SOURCES = [("session1.npz", 0), ("v1_kb2.npz", 1)]
STICK_EPS = 0.01
IDLE_WEIGHT = 0.25
OUT_NPZ = BC / "replay_kb3_idle01.npz"
OUT_JSON = BC / "replay_kb3_idle01.json"


def _abs(p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else (REPO / q).resolve())


def main() -> int:
    files, buttons, axes, sids, weights = [], [], [], [], []
    per_session = []
    for name, sid in SOURCES:
        d = np.load(BC / name)
        f = [_abs(p) for p in d["files"]]
        b = d["buttons"].astype(np.float32)
        a = d["axes"].astype(np.float32)
        n = len(f)
        active_btn = (b > 0.5).any(axis=1)
        stick = (np.abs(a[:, 0]) > STICK_EPS) | (np.abs(a[:, 1]) > STICK_EPS)
        idle = ~(active_btn | stick)
        files += f
        buttons.append(b)
        axes.append(a)
        sids.append(np.full(n, sid, np.int32))
        weights.append(np.where(idle, IDLE_WEIGHT, 1.0).astype(np.float32))
        per_session.append({"name": name, "session_id": sid, "frames": n,
                            "idle_frames": int(idle.sum()),
                            "idle_fraction": round(float(idle.mean()), 4)})
        print(f"  + {name:<14s} sid={sid} {n:6d} frames  idle={int(idle.sum())} ({idle.mean():.1%})")
        for p in (f[0], f[-1]):
            if not Path(p).exists():
                print(f"[warn] missing frame {p}")

    files = np.array(files)
    buttons = np.concatenate(buttons)
    axes = np.concatenate(axes)
    sids = np.concatenate(sids)
    weights = np.concatenate(weights)
    idle_mask = weights < 1.0
    wsum = float(weights.sum())
    vals, counts = np.unique(weights, return_counts=True)
    manifest = {
        "npz": str(OUT_NPZ), "frames": int(len(files)),
        "sources": per_session,
        "idle_weight": IDLE_WEIGHT, "stick_eps": STICK_EPS,
        "idle_frames": int(idle_mask.sum()),
        "idle_fraction_raw": round(float(idle_mask.mean()), 4),
        "idle_fraction_weighted": round(float(weights[idle_mask].sum() / wsum), 4),
        "weight_distribution": {str(float(v)): int(c) for v, c in zip(vals, counts)},
        "excluded": {"session2.npz": "LOCKED holdout", "session3.npz": "INVALID (0 labels)",
                     "session4": "tiny, no verdict", "kb3_lb_switch": "no verdict"},
        "buttons": {BUTTON_ACTION_TOKENS[i]: int(buttons[:, i].sum())
                    for i in np.where(buttons.sum(axis=0) > 0)[0]},
    }
    np.savez_compressed(OUT_NPZ, files=files, buttons=buttons, axes=axes,
                        session_ids=sids, weights=weights)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[replay] {OUT_NPZ} frames={len(files)} "
          f"idle_raw={manifest['idle_fraction_raw']:.1%} "
          f"idle_weighted={manifest['idle_fraction_weighted']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
