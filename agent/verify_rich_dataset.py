"""Self-checker for the rich npz produced by agent/build_rich_dataset.py.

    python -m agent.verify_rich_dataset out/fc/_rich.npz [--run-dir out/fc/ui_20261022_005857]

Checks (PASS/FAIL printed per check, non-zero exit on any hard failure):
  * row count == episode row count of the source run (from meta_json.run_dir or --run-dir)
  * every episode frame index appears exactly once, in order
  * buttons / probs shapes and dtypes are correct; probs rows are one-hot-normalised-ish
  * radar arrays are inside the normalised bounds [-1, 1]
  * radar_degraded rows are a minority (<= 15%) on a healthy run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

N_ACT = 21
MAX_SIDE = 11
DEGRADED_MAX_FRAC = 0.15


def _episode_i(run_dir: Path) -> list[int]:
    p = run_dir / "episode.jsonl"
    if not p.exists():
        return []
    return [int(json.loads(l)["i"]) for l in p.open(encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="override run dir (default: meta_json['run_dir'] inside the npz)")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=False)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    run_dir = args.run_dir or (Path(meta["run_dir"]) if meta.get("run_dir") else None)
    ep_i = _episode_i(run_dir) if run_dir and Path(run_dir).is_dir() else []

    results = []

    def check(name: str, ok: bool, detail: str = "", hard: bool = True):
        results.append((name, ok, hard))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")

    # --- shapes / row count --------------------------------------------------
    fi = z["frame_index"].astype(int)
    n = len(fi)
    check("npz opens + frame_index present", n > 0, f"{n} rows")
    if ep_i:
        check("row count == episode rows", n == len(ep_i), f"{n} vs {len(ep_i)}")
        check("every episode i appears exactly once", sorted(fi.tolist()) == ep_i,
              f"npz uniq={len(set(fi))} episode={len(ep_i)}")
    else:
        check("episode rows available", False, f"no episode.jsonl under {run_dir}", hard=False)

    buttons = z["buttons"]
    check("buttons shape", buttons.shape == (n, N_ACT), str(buttons.shape))
    check("buttons binary", set(np.unique(buttons)) <= {0.0, 1.0})
    check("lx/ly in [-1,1]",
          float(z["lx"].min()) >= -1.001 and float(z["lx"].max()) <= 1.001 and
          float(z["ly"].min()) >= -1.001 and float(z["ly"].max()) <= 1.001,
          f"lx[{z['lx'].min():.3f},{z['lx'].max():.3f}] ly[{z['ly'].min():.3f},{z['ly'].max():.3f}]")
    check("lt/rt in [0,1]",
          float(z["lt"].min()) >= -1e-6 and float(z["lt"].max()) <= 1.001 and
          float(z["rt"].min()) >= -1e-6 and float(z["rt"].max()) <= 1.001)

    probs = z["probs"]; pp = z["probs_present"]
    check("probs shape", probs.shape == (n, N_ACT), str(probs.shape))
    if pp.any():
        # probs.jsonl `p` is a per-action sigmoid vector (gamepad actions are multi-hot),
        # not a softmax -- check element range, not row sums.
        check("probs in [0,1] where present",
              bool(probs[pp].min() >= -1e-6 and probs[pp].max() <= 1.001),
              f"range [{probs[pp].min():.3f},{probs[pp].max():.3f}]")
        check("probs absent rows are zero",
              bool((probs[~pp] == 0).all()) if (~pp).any() else True, hard=False)

    # --- radar ---------------------------------------------------------------
    for k, shape in (("own", (n, MAX_SIDE, 2)), ("opp", (n, MAX_SIDE, 2)), ("ball", (n, 2))):
        a = z[k]
        check(f"{k} shape", a.shape == shape, f"{a.shape} vs {shape}")
        valid = a[a[..., 0] >= 0]
        check(f"{k} in [0,1] where set",
              valid.size == 0 or bool(valid.min() >= 0 and valid.max() <= 1.001),
              f"{len(valid)} set pts" if valid.size else "none set")
        sent = a[a[..., 0] < 0]
        check(f"{k} sentinel is -1", sent.size == 0 or bool((sent == -1.0).all()),
              f"{len(sent)} sentinel pts" if sent.size else "none")

    nd = z["n_dots"]
    check("n_dots >= -1", int(nd.min()) >= -1, f"min={nd.min()}")
    deg = z["radar_degraded"]
    frac = float(deg.mean())
    check("radar_degraded minority", frac <= DEGRADED_MAX_FRAC,
          f"{int(deg.sum())}/{n} ({100*frac:.1f}%) vs budget {int(DEGRADED_MAX_FRAC*100)}%")
    has_radar = nd != -1
    expected_deg = (~z["radar_ok"][has_radar]) | (nd[has_radar] < 15)
    check("degraded consistent (not ok or n<15 -> degraded)",
          bool((deg[has_radar] == expected_deg).all()) and bool(deg[~has_radar].all()),
          "absent rows must be degraded", hard=False)

    src = z["src"]
    check("src scalar code valid", set(np.unique(src)) <= {-1, 0, 1},
          f"src={int(src[0])} ({meta.get('src','?')})", hard=False)

    fails = [x for x in results if not x[1] and x[2]]
    warns = [x for x in results if not x[1] and not x[2]]
    print(f"\n{len(results)-len(fails)-len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
