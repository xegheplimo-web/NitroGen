"""Day 4 of the continuous-learning loop: score checkpoints on a fixed session-level holdout.

Offline numbers alone never prove the bot plays better — but they must not get worse either, and this is the
cheap gate that runs before anything gets promoted. It reports per-action precision/recall/F1 plus analogue
stick error, and marks a candidate PASS only when it improves the macro score without dropping any action
group beyond the tolerance (`--max-drop`, default 2 F1 points).

Spam guard (kb3 postmortem): a candidate may gain macro-F1 while collapsing into a degenerate policy —
cand_kb3_idle01 scored +0.0467 yet predicted SOUTH on 96% of holdout frames (human rate 12.7%). Each
scored checkpoint therefore also emits predicted_south_spam_rate / predicted_rt_spam_rate /
predicted_idle_ratio from the same inference pass, and a candidate whose predicted spam rate exceeds
--spam-factor x the holdout's true rate fails outright (CANDIDATE_FAIL), whatever the F1 gain.

    python agent/eval_checkpoint.py --npz out/fc/bc/replay_current_holdout.npz \
        --champion out/fc/bc/policy_s3.pt --candidate out/fc/bc/cand_01.pt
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


def _stack_of(model) -> int:
    """Channels of the first conv = 3 x number of stacked frames (3 = single frame, 9 = stack of 3)."""
    try:
        return int(model.backbone.conv1.weight.shape[1]) // 3
    except Exception:
        return 3


@torch.no_grad()
def score(ckpt: Path, data: dict, device: str, batch: int = 64, stick_eps: float = 0.15) -> dict:
    model = torch.jit.load(str(ckpt), map_location=device).eval()
    stack = _stack_of(model)
    ds = Session(data["files"], data["buttons"], data["axes"],
                 data["session_ids"] if "session_ids" in data else None, stack=stack)
    print(f"  [{Path(ckpt).name}] stack={stack} frames={len(ds)}")
    tp = np.zeros(len(BUTTON_ACTION_TOKENS))
    fp = np.zeros(len(BUTTON_ACTION_TOKENS))
    fn = np.zeros(len(BUTTON_ACTION_TOKENS))
    axis_err = []
    preds, axes = [], []
    hits = total = 0
    for i in range(0, len(ds), batch):
        xs, bs, as_ = [], [], []
        for k in range(i, min(i + batch, len(ds))):
            x, b, a, _w = ds[k]
            xs.append(x)
            bs.append(b)
            as_.append(a)
        x = torch.stack(xs).to(device)
        logits, pred_a = model(x)
        pred = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
        truth = torch.stack(bs).numpy()
        tp += (pred * truth).sum(axis=0)
        fp += (pred * (1 - truth)).sum(axis=0)
        fn += ((1 - pred) * truth).sum(axis=0)
        preds.append(pred)
        axes.append(pred_a.cpu().numpy())
        axis_err.append(np.abs(pred_a.cpu().numpy() - torch.stack(as_).numpy()))
        hits += int((pred == truth).sum())
        total += truth.size
    per_action = {}
    for i, name in enumerate(BUTTON_ACTION_TOKENS):
        p = tp[i] / max(1e-9, tp[i] + fp[i])
        r = tp[i] / max(1e-9, tp[i] + fn[i])
        f1 = 2 * p * r / max(1e-9, p + r)
        if tp[i] + fn[i] + fp[i] > 0:
            per_action[name] = {"precision": round(float(p), 3), "recall": round(float(r), 3),
                                "f1": round(float(f1), 3), "support": int(tp[i] + fn[i])}
    active = [v for v in per_action.values() if v["support"] >= 20]
    macro = float(np.mean([v["f1"] for v in active])) if active else 0.0
    mae = float(np.mean(np.concatenate(axis_err, axis=0)))
    # prediction-shape metrics from the same pass (kb3: macro-F1 cannot see a spamming policy)
    P = np.concatenate(preds, axis=0) if preds else np.zeros((0, len(BUTTON_ACTION_TOKENS)))
    A = np.concatenate(axes, axis=0) if axes else np.zeros((0, 2))
    n = max(1, len(P))
    i_south = BUTTON_ACTION_TOKENS.index("SOUTH")
    i_rt = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")
    no_btn = ~P.astype(bool).any(axis=1)
    no_stick = (np.abs(A[:, 0]) <= stick_eps) & (np.abs(A[:, 1]) <= stick_eps)
    idle = int((no_btn & no_stick).sum())
    return {"ckpt": str(ckpt), "stack": stack, "macro_f1": round(macro, 4),
            "button_acc": round(hits / max(1, total), 4), "axis_mae": round(mae, 4),
            "predicted_south_spam_rate": round(float(P[:, i_south].sum() / n), 4),
            "predicted_rt_spam_rate": round(float(P[:, i_rt].sum() / n), 4),
            "predicted_idle_ratio": round(idle / n, 4), "predicted_idle_frames": idle,
            "per_action": per_action}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="holdout npz from replay_buffer.py")
    ap.add_argument("--champion", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--stack", type=int, default=3)
    ap.add_argument("--max-drop", type=float, default=0.02, help="max F1 drop per action group (absolute)")
    ap.add_argument("--min-gain", type=float, default=0.01, help="min macro-F1 gain to call it a pass")
    ap.add_argument("--spam-factor", type=float, default=2.0,
                    help="candidate predicted spam rate > FACTOR x the holdout's true rate -> "
                         "CANDIDATE_FAIL regardless of the macro-F1 gain")
    ap.add_argument("--stick-eps", type=float, default=0.15,
                    help="|lx|,|ly| <= eps counts as 'no stick' for predicted_idle_ratio")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    # Plain arrays only (paths are <U dtype) — no pickle, no code execution surface.
    d = np.load(args.npz)  # plain arrays only; see note above
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval] holdout files={len(d['files'])} device={device}")

    base = score(Path(args.champion), d, device, stick_eps=args.stick_eps)
    cand = score(Path(args.candidate), d, device, stick_eps=args.stick_eps)
    if base["stack"] != cand["stack"]:
        print(f"[abort] champion stack={base['stack']} != candidate stack={cand['stack']} — không so được")
        return 2
    for row in (base, cand):
        print(f"  {Path(row['ckpt']).name:<22s} macro_f1={row['macro_f1']:.3f} "
              f"acc={row['button_acc']:.3f} axis_mae={row['axis_mae']:.3f} "
              f"south={row['predicted_south_spam_rate']:.3f} "
              f"rt={row['predicted_rt_spam_rate']:.3f} idle={row['predicted_idle_ratio']:.3f}")

    drops = []
    for name, v in cand["per_action"].items():
        b = base["per_action"].get(name)
        if b and v["support"] >= 20 and (v["f1"] - b["f1"]) < -args.max_drop:
            drops.append({"action": name, "champion_f1": b["f1"], "candidate_f1": v["f1"]})
    gain = cand["macro_f1"] - base["macro_f1"]
    verdict = "CANDIDATE_PASS" if (gain >= args.min_gain and not drops) else "REJECT"

    # spam guard: the F1 gate is blind to a degenerate policy — compare the candidate's predicted
    # spam rates with what a human actually pressed on this same holdout (true rate from labels).
    true_south = float(d["buttons"][:, BUTTON_ACTION_TOKENS.index("SOUTH")].mean())
    true_rt = float(d["buttons"][:, BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")].mean())
    spam = []
    if cand["predicted_south_spam_rate"] > args.spam_factor * true_south:
        spam.append(f"south_spam {cand['predicted_south_spam_rate']:.3f} > "
                    f"{args.spam_factor:g}x true {true_south:.3f}")
    if cand["predicted_rt_spam_rate"] > args.spam_factor * true_rt:
        spam.append(f"rt_spam {cand['predicted_rt_spam_rate']:.3f} > "
                    f"{args.spam_factor:g}x true {true_rt:.3f}")
    if spam:
        verdict = "CANDIDATE_FAIL"
    print(f"\n[verdict] {verdict}  Δmacro_f1={gain:+.4f}  drops>{args.max_drop}: {len(drops)}")
    for s in spam:
        print(f"    ! spam guard: {s}")
    for drow in drops:
        print(f"    - {drow['action']}: {drow['champion_f1']} -> {drow['candidate_f1']}")
    print("  (offline pass ≠ IMPROVED: gameplay evidence still required — PLAN_CL_V1.md)")

    report = {"holdout": args.npz, "verdict": verdict, "delta_macro_f1": round(gain, 4),
              "champion": base, "candidate": cand, "drops": drops,
              "spam_guard": {"reasons": spam, "factor": args.spam_factor,
                             "true_south_rate": round(true_south, 4),
                             "true_rt_rate": round(true_rt, 4), "stick_eps": args.stick_eps},
              "thresholds": {"min_gain": args.min_gain, "max_drop": args.max_drop}}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval] report -> {args.json}")
    return 0 if verdict == "CANDIDATE_PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
