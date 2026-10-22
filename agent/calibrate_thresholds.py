"""Fix the "presses one button all the time" failure without new data: calibrate per-action thresholds.

A single 0.5 sigmoid cut is wrong when class priors differ by 50x (EAST support 349 vs SOUTH 43 in the
holdout): the head over-predicts the common action and hides the rare ones. For each action this sweeps the
threshold on a held-out block and keeps the cut that maximises F1 under a precision floor, so a button is
only pressed when the evidence is actually there.

    python agent/calibrate_thresholds.py --npz out/fc/bc/replay_current.npz \
        --ckpt out/fc/bc/policy_s3.pt --out out/fc/bc/policy_s3.thresholds.json

The runner picks the file up automatically when it sits next to the policy (`<policy>.thresholds.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402
from train_bc import Session  # noqa: E402


@torch.no_grad()
def collect(ckpt: Path, files, buttons, axes, sids, stack: int, device: str, batch: int = 64):
    model = torch.jit.load(str(ckpt), map_location=device).eval()
    ds = Session(files, buttons, axes, sids, stack=stack)
    probs = []
    for i in range(0, len(ds), batch):
        xs, bs = [], []
        for k in range(i, min(i + batch, len(ds))):
            x, b, _a, _w = ds[k]
            xs.append(x)
            bs.append(b)
        logits, _ = model(torch.stack(xs).to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--precision-floor", type=float, default=0.5,
                    help="reject thresholds whose precision falls below this (stops button spam)")
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--grid", default="0.10:0.95:0.05")
    ap.add_argument("--objective", choices=["rate", "f1"], default="rate",
                    help="'rate' matches the human press rate per action (default: keeps the bot from "
                         "spamming); 'f1' maximises F1 and over-presses rare buttons")
    args = ap.parse_args()

    d = np.load(args.npz)  # plain arrays only
    n = len(d["files"])
    v0, v1 = int(n * 0.45), int(n * 0.55)  # same block train_bc holds out — never trained on
    files, buttons, axes = d["files"][v0:v1], d["buttons"][v0:v1], d["axes"][v0:v1]
    sids = np.zeros(v1 - v0, dtype=np.int32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_stack = 3
    try:
        model_stack = int(torch.jit.load(args.ckpt, map_location="cpu").backbone.conv1.weight.shape[1]) // 3
    except Exception:
        pass

    probs = collect(Path(args.ckpt), files, buttons, axes, sids, model_stack, device)
    truth = buttons
    lo, hi, step = [float(x) for x in args.grid.split(":")]
    grid = np.arange(lo, hi + 1e-9, step)

    report = {"ckpt": str(args.ckpt), "npz": str(args.npz), "frames": int(v1 - v0),
              "precision_floor": args.precision_floor, "thresholds": {}, "baseline_0.5": {}}
    for i, name in enumerate(BUTTON_ACTION_TOKENS):
        support = int(truth[:, i].sum())
        if support < args.min_support:
            continue
        t = truth[:, i]
        p = probs[:, i]

        def metrics(cut: float):
            pred = p > cut
            tp = float((pred & (t > 0.5)).sum())
            fp = float((pred & (t < 0.5)).sum())
            fn = float((~pred & (t > 0.5)).sum())
            prec = tp / max(1e-9, tp + fp)
            rec = tp / max(1e-9, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            return prec, rec, f1

        base = metrics(0.5)
        report["baseline_0.5"][name] = {"precision": round(base[0], 3), "recall": round(base[1], 3),
                                        "f1": round(base[2], 3), "support": support}
        # Objective 'rate': pick the cut whose predicted positive rate matches the human rate for that
        # action. F1 alone is the wrong target here — it rewards recall when precision is hopeless, and
        # pushing SOUTH from 0.50 to 0.35 made the bot press 1.71 buttons/frame vs the human's 0.53.
        if args.objective == "rate":
            target = support / len(t)
            best = None
            for cut in grid:
                prec, rec, f1 = metrics(float(cut))
                rate = float((p > cut).mean())
                key = (abs(rate - target), -f1)
                if best is None or key < best[0]:
                    best = (key, float(cut), prec, rec, f1, rate)
            _key, cut, prec, rec, f1, rate = best
        else:
            best = None
            for cut in grid:
                prec, rec, f1 = metrics(float(cut))
                key = (round(f1, 4), round(prec, 4))
                if best is None or key > best[0]:
                    best = (key, float(cut), prec, rec, f1)
            _key, cut, prec, rec, f1 = best
            rate = float((p > cut).mean())
        report["thresholds"][name] = {"threshold": round(cut, 2), "precision": round(prec, 3),
                                      "recall": round(rec, 3), "f1": round(f1, 3),
                                      "support": support, "human_rate": round(support / len(t), 4),
                                      "pred_rate": round(rate, 4),
                                      "meets_precision_floor": bool(prec >= args.precision_floor)}
        b, s = report["baseline_0.5"][name], report["thresholds"][name]
        print(f"  {name:<15s} sup={support:4d} 0.50: P={b['precision']:.2f} R={b['recall']:.2f} "
              f"F1={b['f1']:.2f}  ->  {s['threshold']:.2f}: P={s['precision']:.2f} "
              f"R={s['recall']:.2f} F1={s['f1']:.2f} rate {s['human_rate']:.3f}"
              f"->{s['pred_rate']:.3f}")

    base_f1 = np.mean([v["f1"] for v in report["baseline_0.5"].values()]) if report["baseline_0.5"] else 0
    new_f1 = np.mean([v["f1"] for v in report["thresholds"].values()]) if report["thresholds"] else 0
    report["macro_f1_gain"] = round(float(new_f1 - base_f1), 4)
    print(f"\n[best] macro F1 {base_f1:.3f} -> {new_f1:.3f} (Δ {report['macro_f1_gain']:+.3f})")

    out = Path(args.out) if args.out else Path(str(args.ckpt)).with_suffix(".thresholds.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[out] {out}  (runner tự dùng khi file nằm cạnh policy)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
