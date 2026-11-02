"""A/B observability harness for the T-122 rule overlay (agent/rule_overlay.py).

Proof the wiring is observable BEFORE anyone flips it active: launch one
shadow-mode round, then count, straight from <record>/radar.jsonl, how often
the overlay would have taken the tick away from the BC policy and what it
would have pressed.

Live launch (needs the FC ONLINE window — play_bc_pad aborts rc=2 without it):

    python scripts/ab_rule_overlay.py --policy out/fc/bc/policy_s3.pt --seconds 60

Analyse an existing record dir without launching anything (synthetic-feed /
offline smoke path):

    python scripts/ab_rule_overlay.py --analyze <record_dir>

Every gated tick in an overlay run writes one arbitration row
{"type":"overlay","t_ms","src","reason","action","buttons","applied",...}
into radar.jsonl alongside the usual blob rows (distinguished by "ok").
"Disagreement" here = the arbitration picked a source OTHER than "bc" — in
shadow mode that is exactly what would have differed from pure-BC play.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "agent" / "play_bc_pad.py"


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze(record_dir: Path) -> dict:
    """Split radar.jsonl into blob rows vs arbitration rows and report."""
    radar_path = Path(record_dir) / "radar.jsonl"
    rows = load_rows(radar_path)
    blob_rows = [r for r in rows if "ok" in r]
    ovl = [r for r in rows if r.get("type") == "overlay" or "src" in r]

    src = Counter(r["src"] for r in ovl)
    owned = [r for r in ovl if r["src"] != "bc"]
    suppressed = [r for r in ovl if r.get("suppressed")]
    # Ticks where the overlay's button set differs from what BC pressed — the
    # closer proxy for "the pad would have done something else".
    changed = [r for r in owned
               if set(r.get("buttons") or []) != set((r.get("bc") or {}).get("buttons") or [])]
    ages = [r["age_ms"] for r in ovl if isinstance(r.get("age_ms"), (int, float))]

    return {
        "record": str(record_dir),
        "radar_rows_total": len(rows),
        "radar_blob_rows": len(blob_rows),
        "decision_ticks": len(ovl),
        "src_counts": dict(src),
        "overlay_would_own_ticks": len(owned),
        "disagreement_rate": round(len(owned) / max(len(ovl), 1), 4),
        "pad_change_ticks": len(changed),
        "pad_change_rate": round(len(changed) / max(len(ovl), 1), 4),
        "overlay_actions": dict(Counter(
            f'{r["src"].split(":")[-1]}:{r["action"]}' for r in owned)),
        "suppressed": dict(Counter(r["reason"] for r in suppressed)),
        "applied_ticks": sum(1 for r in ovl if r.get("applied")),
        "mode": (ovl[0].get("mode") if ovl else None),
        "age_ms_max": (round(max(ages), 1) if ages else None),
        "span_ms": (ovl[-1]["t_ms"] - ovl[0]["t_ms"]) if len(ovl) > 1 else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", default="out/fc/bc/policy_s3.pt")
    ap.add_argument("--seconds", type=float, default=60.0,
                    help="length of the shadow round to launch")
    ap.add_argument("--record", default=None,
                    help="record dir for the launched run "
                         "(default out/fc/ab_overlay_<ts>)")
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--analyze", default=None, metavar="RECORD_DIR",
                    help="skip the launch; analyse an existing record dir")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args passed through to play_bc_pad.py")
    args = ap.parse_args()

    if args.analyze:
        out = analyze(Path(args.analyze))
        print(json.dumps(out, indent=2))
        return 0 if out["decision_ticks"] else 2

    record = Path(args.record or
                  f"out/fc/ab_overlay_{time.strftime('%Y%m%d_%H%M%S')}")
    record.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(RUNNER),
           "--policy", args.policy, "--seconds", str(args.seconds),
           "--title", args.title, "--record", str(record),
           "--rule-overlay", "shadow", "--radar-log", *args.extra]
    print(f"[ab] launching shadow round: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=REPO)
    if rc != 0:
        print(f"[ab] runner exited rc={rc} — a live match window is required "
              f"for the launch path (use --analyze on a record dir instead)",
              flush=True)
        return rc
    out = analyze(record)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
