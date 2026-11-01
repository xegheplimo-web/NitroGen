"""kb3 addendum: prediction-shape metrics eval_checkpoint.py does not emit.

eval_checkpoint.py reports per-action P/R/F1 but not *how much* a policy spams or freezes. For the
idle-downweighted kb3 round we also need, per checkpoint on the same holdout:

  predicted_idle_ratio       - frames where the model predicts no button AND |lx|,|ly| <= stick_eps
  predicted_south_spam_rate  - predicted SOUTH count / holdout frames
  predicted_rt_spam_rate     - predicted RIGHT_TRIGGER count / holdout frames

Reads the eval JSON written by eval_checkpoint.py, re-scores champion + candidate, merges the
metrics in, writes the JSON back. Read-only on checkpoints/holdout.

    .venv/Scripts/python.exe agent/eval_idle_metrics.py \
        --npz out/fc/bc/replay_s2run_holdout.npz --eval-json out/fc/bc/eval_kb3_idle01.json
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
from eval_checkpoint import _stack_of  # noqa: E402


@torch.no_grad()
def predict(ckpt: Path, data: dict, device: str, batch: int = 64):
    model = torch.jit.load(str(ckpt), map_location=device).eval()
    ds = Session(data["files"], data["buttons"], data["axes"],
                 data["session_ids"] if "session_ids" in data else None,
                 stack=_stack_of(model))
    pb, pa = [], []
    for i in range(0, len(ds), batch):
        xs = torch.stack([ds[k][0] for k in range(i, min(i + batch, len(ds)))]).to(device)
        logits, ax = model(xs)
        pb.append((torch.sigmoid(logits) > 0.5).cpu().numpy())
        pa.append(ax.cpu().numpy())
    return np.concatenate(pb), np.concatenate(pa)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--stick-eps", type=float, default=0.01)
    args = ap.parse_args()

    rep = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    d = np.load(args.npz)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = len(d["files"])
    i_south = BUTTON_ACTION_TOKENS.index("SOUTH")
    i_rt = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")

    for role in ("champion", "candidate"):
        ckpt = Path(rep[role]["ckpt"])
        if not ckpt.is_absolute():
            ckpt = REPO / ckpt
        pb, pa = predict(ckpt, d, device)
        no_btn = ~pb.any(axis=1)
        no_stick = (np.abs(pa[:, 0]) <= args.stick_eps) & (np.abs(pa[:, 1]) <= args.stick_eps)
        rep[role]["predicted_idle_ratio"] = round(float((no_btn & no_stick).mean()), 4)
        rep[role]["predicted_south_spam_rate"] = round(float(pb[:, i_south].sum() / n), 4)
        rep[role]["predicted_rt_spam_rate"] = round(float(pb[:, i_rt].sum() / n), 4)
        rep[role]["predicted_idle_frames"] = int((no_btn & no_stick).sum())
        print(f"  {role:<10s} idle={rep[role]['predicted_idle_ratio']:.4f} "
              f"south={rep[role]['predicted_south_spam_rate']:.4f} "
              f"rt={rep[role]['predicted_rt_spam_rate']:.4f}")

    rep["predicted_metrics_note"] = (
        "predicted_idle_ratio = no predicted button AND |pred lx|,|ly| <= stick_eps "
        f"({args.stick_eps}); spam rates = predicted count / {n} holdout frames")
    Path(args.eval_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[merge] -> {args.eval_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
