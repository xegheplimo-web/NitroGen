"""Train a small behaviour-cloning policy on a recorded FC Online session and export TorchScript.

Input: the .npz built by build_bc_dataset.py (JPEG paths + 21 button labels + 2 stick axes).
Model: ResNet-18 (ImageNet weights) with two heads -- 12 button logits (BCE) and 2 stick values (MSE).
The last 10 % of the session is held out by time, so the val score measures generalisation to later play,
not to shuffled neighbours of the same second.

    python agent/train_bc.py out/fc/bc/session1.npz --epochs 8 --out out/fc/bc/policy.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

# Tokens the recorder can actually produce; the rest would always be zero and only add noise.
ACTIVE = [i for i, n in enumerate(BUTTON_ACTION_TOKENS)
          if n in {"SOUTH", "EAST", "WEST", "NORTH", "LEFT_SHOULDER", "RIGHT_SHOULDER",
                   "LEFT_TRIGGER", "RIGHT_TRIGGER"}]


class Session(Dataset):
    def __init__(self, files, buttons, axes, session_ids=None, augment=False, stack=3, weights=None):
        self.files = files
        self.buttons = buttons
        self.axes = axes
        self.session_ids = (session_ids if session_ids is not None
                            else np.zeros(len(files), dtype=np.int32))
        self.augment = augment
        self.stack = stack
        # Per-sample importance (human corrections > demos). Needed so an incremental round can lean on
        # the few frames that fix a real failure without drowning them in hours of ordinary play.
        self.weights = (np.ones(len(files), dtype=np.float32) if weights is None
                        else np.asarray(weights, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, path: str, params=None) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            img = np.zeros((256, 256, 3), np.uint8)
        if params is not None:
            # Safe augmentation only: a horizontal flip would mirror the pitch and invert the meaning of
            # left/right passes, so it is deliberately absent. The same crop/jitter is applied to every
            # frame of the stack so the motion cue stays consistent.
            scale, fy, fx, alpha, beta = params
            h, w = img.shape[:2]
            ch, cw = max(1, int(h * scale)), max(1, int(w * scale))
            y0 = int(fy * (h - ch))
            x0 = int(fx * (w - cw))
            img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (256, 256), interpolation=cv2.INTER_AREA)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def __getitem__(self, i):
        sid = self.session_ids[i]
        window = []
        for k in range(self.stack - 1, -1, -1):  # oldest .. newest
            j = i - k
            if j < 0 or self.session_ids[j] != sid:
                j = i  # clamp at the session start instead of crossing into another session
            window.append(j)
        params = None
        if self.augment:
            params = (float(np.random.uniform(0.85, 1.0)), float(np.random.uniform(0, 1)),
                      float(np.random.uniform(0, 1)), float(np.random.uniform(0.85, 1.15)),
                      float(np.random.uniform(-12, 12)))
        frames = [self._load(self.files[j], params) for j in window]
        img = np.concatenate(frames, axis=2)  # (256, 256, 3 * stack)
        x = torch.from_numpy(img).permute(2, 0, 1)
        return (x, torch.from_numpy(self.buttons[i]), torch.from_numpy(self.axes[i]),
                torch.tensor(float(self.weights[i])))


def build_model(n_buttons: int, in_ch: int = 9) -> nn.Module:
    from torchvision.models import resnet18, ResNet18_Weights

    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if in_ch != 3:
        # Repeat the pretrained RGB filters over the stacked frames and average, so activation scale at
        # the first layer stays the same as ImageNet's.
        w = backbone.conv1.weight.data
        reps = in_ch // 3
        backbone.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        backbone.conv1.weight.data = w.repeat(1, reps, 1, 1) / reps
    feat = backbone.fc.in_features
    backbone.fc = nn.Identity()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.btn = nn.Linear(feat, n_buttons)
            self.axis = nn.Linear(feat, 2)

        def forward(self, x):
            f = self.backbone(x)
            return self.btn(f), torch.tanh(self.axis(f))

    return Net()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="out/fc/bc/policy.pt")
    ap.add_argument("--freeze", choices=["none", "layer4", "all"], default="none",
                    help="freeze backbone: 'all' = linear probe on frozen ImageNet features, 'layer4' = tune last block only")
    ap.add_argument("--patience", type=int, default=3, help="stop after N epochs without val improvement")
    ap.add_argument("--init-from", default=None,
                    help="warm-start from an existing TorchScript checkpoint (incremental round from champion)")
    ap.add_argument("--lr-backbone", type=float, default=None,
                    help="separate LR for the backbone when warm-starting (default = --lr/10)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--stack", type=int, default=3, help="frames stacked as channels (temporal context)")
    ap.add_argument("--val-mode", choices=["middle", "tail"], default="middle",
                    help="'tail' = last 10%% (keeps the newest play for test); 'middle' = a contiguous 10%% "
                         "block from the middle, which avoids the phase shift the tail often has")
    ap.add_argument("--pos-weight-cap", type=float, default=None,
                    help="cap for BCE pos_weight (default: 50.0)")
    args = ap.parse_args()

    # No pickle: every npz here is produced by our own scripts and holds plain numeric/str arrays
    # (files are <U dtype paths), so unpickling is never needed and never allowed.
    d = np.load(args.npz)
    files, buttons, axes = d["files"], d["buttons"], d["axes"]
    session_ids = d["session_ids"] if "session_ids" in d else None
    weights = d["weights"] if "weights" in d else None
    n = len(files)
    if args.val_mode == "middle":
        # A single 15-minute session drifts: the last 90 s had 64 % shoot vs 32 % in the rest, so a tail
        # split measures the phase change, not the model. Validate on a contiguous middle block instead.
        v0 = int(n * 0.45)
        v1 = int(n * 0.55)
        tr_idx = np.r_[0:v0, v1:n]
        va_idx = np.r_[v0:v1]
    else:
        split = max(1, int(n * 0.9))
        tr_idx = np.arange(split)
        va_idx = np.arange(split, n)
    tr_idx = np.asarray(tr_idx)
    va_idx = np.asarray(va_idx)

    def pick(arr):
        return arr[tr_idx] if arr is not None else None

    train = Session(files[tr_idx], buttons[tr_idx], axes[tr_idx], pick(session_ids),
                    augment=not args.no_augment, stack=args.stack,
                    weights=(weights[tr_idx] if weights is not None else None))
    val = Session(files[va_idx], buttons[va_idx], axes[va_idx],
                  pick(session_ids), stack=args.stack)
    print(f"[data] train={len(train)} val={len(val)} buttons={buttons.shape[1]} "
          f"stack={args.stack} val_mode={args.val_mode}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(buttons.shape[1], 3 * args.stack).to(device)
    if args.freeze != "none":
        for p in model.backbone.parameters():
            p.requires_grad = False
        if args.freeze == "layer4":
            for p in model.backbone.layer4.parameters():
                p.requires_grad = True
        print(f"[model] freeze={args.freeze} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    if args.init_from:
        try:
            ck = torch.jit.load(args.init_from, map_location=device)
        except Exception as exc:
            print(f"[warn] không load được {args.init_from}: {exc} — train từ ImageNet")
        else:
            missing, unexpected = model.load_state_dict(ck.state_dict(), strict=False)
            print(f"[model] warm-start {args.init_from} missing={len(missing)} unexpected={len(unexpected)}")
    bb_lr = args.lr_backbone if args.lr_backbone is not None else args.lr / 10.0
    g_backbone, g_head = [], []
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        (g_backbone if name.startswith("backbone.") else g_head).append(prm)
    opt = torch.optim.AdamW([{"params": g_backbone, "lr": bb_lr},
                             {"params": g_head, "lr": args.lr}], weight_decay=1e-4)
    print(f"[model] lr backbone={bb_lr:g} head={args.lr:g} "
          f"params backbone={sum(p.numel() for p in g_backbone)} head={sum(p.numel() for p in g_head)}")
    # Buttons are rare next to movement: without pos_weight the head learns to output zeros and gets a
    # great loss while never pressing anything (the exact failure mode zero-shot showed on this game).
    pos = buttons[tr_idx].sum(axis=0).astype(np.float64)
    neg = len(tr_idx) - pos
    pos_weight = np.clip(neg / np.maximum(pos, 1.0), 1.0,
                         args.pos_weight_cap if args.pos_weight_cap is not None else 50.0).astype(np.float32)
    print("[data] pos_weight:", {BUTTON_ACTION_TOKENS[i]: round(float(pos_weight[i]), 1)
                                 for i in np.where(pos > 0)[0]})
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device), reduction="none")
    mse = nn.MSELoss(reduction="none")

    tl = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    vl = DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(tl)))

    best = 1e9
    bad = 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    history = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        run = 0.0
        for x, b, a, w in tl:
            x, b, a, w = x.to(device), b.to(device), a.to(device), w.to(device)
            logits, pred_a = model(x)
            wb = w.unsqueeze(1)
            loss = (bce(logits, b) * wb).mean() + 0.5 * (mse(pred_a, a) * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        model.eval()
        vloss = 0.0
        hits = total = 0
        with torch.no_grad():
            for x, b, a, w in vl:
                x, b, a = x.to(device), b.to(device), a.to(device)
                logits, pred_a = model(x)
                # Validation stays unweighted so numbers remain comparable across rounds.
                vloss += (bce(logits, b).mean() + 0.5 * mse(pred_a, a).mean()).item()
                hits += int(((logits > 0).float() == b).sum().item())
                total += b.numel()
        vloss /= max(1, len(vl))
        acc = hits / max(1, total)
        history.append({"epoch": ep + 1, "train_loss": round(run / max(1, len(tl)), 4),
                        "val_loss": round(vloss, 4), "val_button_acc": round(acc, 4),
                        "seconds": round(time.time() - t0, 1)})
        print(json.dumps(history[-1]))
        if vloss < best:
            best = vloss
            bad = 0
            scripted = torch.jit.script(model.cpu())
            scripted.save(str(out))
            model.to(device)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[stop] no val improvement for {bad} epochs (best {best:.4f})")
                break

    meta = {"npz": str(args.npz), "frames": n, "epochs": args.epochs, "best_val_loss": round(best, 4),
            "buttons": [BUTTON_ACTION_TOKENS[i] for i in ACTIVE], "history": history,
            "exported": str(out)}
    # Per-button precision/recall on the held-out tail: the number that says whether the policy presses
    # the right button at the right time instead of hiding behind "always no".
    model.eval()
    tp = np.zeros(buttons.shape[1]); fp = np.zeros(buttons.shape[1])
    fn = np.zeros(buttons.shape[1]); pred_pos = np.zeros(buttons.shape[1])
    with torch.no_grad():
        for x, b, _a, _w in vl:
            p = (torch.sigmoid(model(x.to(device))[0]) > 0.5).float().cpu().numpy()
            t = b.numpy()
            tp += (p * t).sum(axis=0)
            fp += (p * (1 - t)).sum(axis=0)
            fn += ((1 - p) * t).sum(axis=0)
            pred_pos += p.sum(axis=0)
    per_button = {}
    for i in np.where((tp + fn) > 0)[0]:
        prec = tp[i] / max(tp[i] + fp[i], 1)
        rec = tp[i] / max(tp[i] + fn[i], 1)
        per_button[BUTTON_ACTION_TOKENS[i]] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
                                               "true": int(tp[i] + fn[i]), "predicted": int(pred_pos[i])}
    meta["per_button_val"] = per_button
    print("[eval] per-button:", json.dumps(per_button, ensure_ascii=False))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {out} (best val loss {best:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
