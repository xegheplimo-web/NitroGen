"""Temporal GRU-BC trainer (job T-110) per docs/gpt_consult_full_model_20261102.md.

Benchmark B of the GPT comparison protocol: a GRU over the T-109 feature cache
(frozen champion-encoder embeddings + radar features), window 32 (16 as
ablation), 2 layers x 128 hidden, batch 32, AMP fp16, grad clip 1.0, early-stop
patience 5 on val loss, max 50 epochs, fixed seeds (42/123/2026 via --seed).
Benchmark A stays the per-frame ResNet-18 champion (compare_bench.py evaluates
both on the identical split/rows/metrics).

Data layer (no duplicated loaders -- T-109 primitives are imported):
  * train/val session lists come from the frozen manifest
    (data/manifests/train_manifest_*.json); the holdout lock is never an input
    and guard_holdout() rejects any selected id found in it;
  * per-session features come from agent/feature_cache.py caches
    (radar_feat N x RADAR_DIM + optional emb N x 512 + labels N x 21 / N x 4);
    --reuse-cache (default ON) reuses a cache only when every pinned hash
    matches (feature_schema_hash, encoder_hash, source_sha256,
    normalizer_version -- feature_cache.cache_valid semantics); otherwise the
    cache is rebuilt through the T-109 builder, never silently trusted;
  * --split manifest (default): train = manifest train sessions, val = manifest
    val sessions. --split gap: the train+val sessions are pooled and
    agent/gap_split.py cuts one contiguous val span with >= --gap-s seconds of
    dead zone on both sides (GPT item 2);
  * windows never cross a segment boundary: segments break on timestamp gaps
    > --max-gap-s and on kept-index discontinuities (gap-split margins);
  * no-op frames (zero active button tokens AND every button dim observed)
    get loss weight --no-op-weight 0.35 vs 1.0 for action frames (GPT item 8:
    a frame is never 'idle' just because no button was detected); windows
    whose label frame presses a rare button (masked train rate <
    --rare-rate, TRAIN split only) are oversampled at most 3x;
  * normalization is fit on the TRAIN rows only (NORMALIZER_VERSION raw_v1 =
    cache stores raw features) and stored inside the exported model as
    buffers, so a checkpoint is self-contained.

Masked-loss contract (T-118, GPT items 4/6/7): every label row carries a
per-output-dim observed_mask + confidence + source_id via
agent/dataset_contract.py (25 dims = 21 buttons + lx/ly/lt/rt). The loss is
the normalized masked form

    L_button = sum_tj m*c*w_j*w_row * BCEWithLogits / (sum_tj m*c*w_j*w_row + eps)

where w_j are per-button class weights and w_row = w_src * w_noop the
sample-level weight -- all from agent/source_weights.yaml (human 1.0,
aligned overlay 0.8, licensed handcam 0.3, anything else weight 0 =
hard-excluded: no window is even sampled for those rows). Sticks get the
same masked SmoothL1 on observed axes only. A dim with mask 0 contributes
NOTHING -- it is not a zero label.

Heads audit (GPT item 8): the champion head emits 21 button logits + 2 stick
axes -- no trigger head exists, so the trigger term stays unwired (lt/rt
masks are already carried by the contract for when a head lands). All
buttons are independent modifiers (sprint+pass combos occur freely), so the
button loss is per-button BCEWithLogits, no mutually-exclusive CE group.
Total L = c_b * L_button + c_s * L_stick (+ c_t * L_trigger when a head
exists), coefficients from the weights file (default 1.0 / 0.5 / 0.25).

Stick head (T-124): single-frame frozen embeddings carry no stick signal
(kbd probe: a linear head on delta features halves in-sample stick MAE vs
static). Caches built with feature_cache --delta-lags carry
emb_delta<k>/radar_delta<k> blocks; layouts gain a "+delta" suffix
(emb+radar+delta = [emb|radar|per-lag emb_dk,radar_dk]) and the model takes
the FULL feature matrix but splits it internally: the GRU/button head only
ever sees the static prefix, while --stick-features
{auto,static,delta,both} picks which column block is concatenated to the
GRU hidden for the tanh axis head (auto = both when delta blocks exist,
else static; delta requests degrade to static when the cache lacks delta
blocks). --stick-loss controlled normalizes the stick SmoothL1 over rows
with |lx|>eps or |ly|>eps only, so no-op frames stop diluting the stick
gradient. Eval history reports per-axis corr, sign accuracy on controlled
rows, mean prediction on controlled rows, and controlled stick MAE next to
stick_mae.

Outputs next to --out (default out/fc/bc/gru_w<W>_s<seed>.pt):
  <out>.pt        TorchScript of the best-val-epoch model (self-normalizing)
  <out>.json      run meta: args, split spec (+eval_rows for compare_bench),
                  cache/manifest shas, normalizer, history, best_val_loss
  <out>.state.pt  resumable train state (model+opt+sched+scaler+rng+history)

    python -m agent.train_gru --manifest data/manifests/train_manifest_20261102.json
    python -m agent.train_gru --window 16 --seed 123      # ablation + seed loop
    python -m agent.train_gru --split gap --gap-s 90      # combined pool split
    python -m agent.train_gru --resume out/fc/bc/gru_w32_s42.state.pt

Module top stays stdlib+numpy (torch imports lazily inside the build/train
path) so the data-layer seams are testable without the game stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

from agent import feature_cache as fc  # noqa: E402
from agent import gap_split as gs     # noqa: E402
from agent import dataset_contract as dc  # noqa: E402

N_BUTTONS = 21          # BUTTON_ACTION_TOKENS width -- champion parity
DEFAULT_SEED = 42
SEEDS = (42, 123, 2026)  # GPT item 5 -- run as separate --seed invocations
CLIP = 1.0
NOOP_WEIGHT = 0.35      # GPT item 8
RARE_RATE = 0.10        # a button is "rare" below this masked train rate
OVERSAMPLE = 3.0        # GPT item 8 cap: windows may appear at most 3x
MAX_GAP_S = 1.0         # recorder pauses break a segment (dt > this)
L_BUTTON = 1.0
L_STICK = 0.5
L_TRIGGER = 0.25        # GPT item 7 -- wired when a trigger head exists
EPS = 1e-8              # masked-normalize epsilon
STICK_EPS = 0.15        # 'controlled' deadzone -- compare_bench parity
SOURCE_WEIGHTS = REPO / "agent" / "source_weights.yaml"


# ---------------------------------------------------------------- manifest
def load_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_manifest_sessions(m: dict) -> dict:
    """Manifest -> {train, val, holdout}: entries {id, dir, label_source}.

    Only train+val entries are returned with dirs; holdout is exposed as the
    bare id list so callers can assert it is never consumed.
    """
    split = m.get("split") or {}
    by_id = {s["id"]: s for s in m.get("sessions") or []}

    def entries(key):
        out = []
        for sid in split.get(key) or []:
            s = by_id.get(sid)
            if s is None:
                continue
            out.append({"id": sid, "dir": s.get("dir"),
                        "label_source": s.get("label_source") or "HUMAN",
                        "source_id": s.get("source_id")})
        return out

    return {"train": entries("train_sessions"),
            "val": entries("val_sessions"),
            "holdout": list(split.get("holdout_sessions") or [])}


def guard_holdout(holdout_ids, used_ids) -> None:
    """Hard invariant: no session selected for train or val may be a holdout
    session. Raises rather than warns -- this is the one rule that silently
    invalidates the whole campaign if violated."""
    bad = sorted(set(holdout_ids or []) & set(used_ids or []))
    if bad:
        raise ValueError(f"holdout session(s) selected for train/val: {bad}")


# -------------------------------------------------------------- cache npz
def load_cache(path) -> dict:
    """Read one T-109 feature cache npz into plain arrays + parsed meta."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        out = {"meta": json.loads(str(z["_meta"])) if "_meta" in z else {},
               "radar_feat": z["radar_feat"].astype(np.float32),
               "labels_buttons": z["labels_buttons"].astype(np.float32),
               "labels_axes": z["labels_axes"].astype(np.float32),
               "t": z["t"].astype(np.float64),
               "files": z["files"],
               "path": str(p)}
        out["i"] = z["i"] if "i" in z else np.arange(len(out["t"]))
        out["emb"] = z["emb"].astype(np.float32) if "emb" in z else None
        # T-124 delta blocks: emb_delta<k> / radar_delta<k> per lag k
        out["emb_delta"] = {int(k[len("emb_delta"):]): z[k].astype(np.float32)
                            for k in z.files if k.startswith("emb_delta")}
        out["radar_delta"] = {int(k[len("radar_delta"):]):
                              z[k].astype(np.float32)
                              for k in z.files
                              if k.startswith("radar_delta")}
        out["delta_lags"] = tuple(sorted(
            set(out["emb_delta"]) | set(out["radar_delta"])))
        # T-118 contract arrays (optional -- contract falls back to label
        # rows / human defaults when absent)
        if "observed_mask" in z:
            out["observed_mask"] = z["observed_mask"].astype(np.bool_)
        if "confidence" in z:
            out["confidence"] = z["confidence"].astype(np.float32)
        if "source_id" in z:
            out["source_id"] = z["source_id"]
    return out


def feature_matrix(cache: dict, layout: str) -> np.ndarray:
    """(N, F) per-frame feature rows. Base layouts: emb+radar | emb | radar;
    a "+delta" suffix appends the T-124 per-lag delta blocks in ascending
    lag order (emb_delta<k> then radar_delta<k> per k, sources matching the
    base parts) -- the same block order the kbd delta probe verified."""
    delta = layout.endswith("+delta")
    base = layout[:-len("+delta")] if delta else layout
    parts = []
    if "emb" in base:
        if cache.get("emb") is None:
            raise KeyError(f"layout {layout!r} requested but cache has no emb")
        parts.append(cache["emb"])
    if "radar" in base:
        parts.append(cache["radar_feat"])
    if not parts:
        raise ValueError(f"unknown feature layout {layout!r}")
    if delta:
        lags = sorted(set(cache.get("emb_delta") or {})
                      | set(cache.get("radar_delta") or {}))
        for k in lags:
            if "emb" in base and k in (cache.get("emb_delta") or {}):
                parts.append(cache["emb_delta"][k])
            if "radar" in base and k in (cache.get("radar_delta") or {}):
                parts.append(cache["radar_delta"][k])
        if len(parts) == (1 if base in ("emb", "radar") else 2):
            raise KeyError(f"layout {layout!r} requested but cache has no "
                           "delta blocks")
    return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]


def resolve_layout(cache: dict, want: str) -> str:
    """Graceful fallback when a cache lacks features: emb requests drop to
    radar-only; "+delta" requests drop the delta suffix when the cache
    carries no delta blocks for the requested parts. radar is always
    present."""
    delta = want.endswith("+delta")
    base = want[:-len("+delta")] if delta else want
    if "emb" in base and cache.get("emb") is None:
        base = "radar"                      # emb part gone -> radar[-only]
    if delta:
        if "emb" in base and not cache.get("emb_delta"):
            delta = False
        if "radar" in base and not cache.get("radar_delta"):
            delta = False
    return base + ("+delta" if delta else "")


# ------------------------------------------------------- windows / weights
def contiguous_segments(t, keep=None, max_gap_s: float = MAX_GAP_S):
    """[(start, end)) row ranges a window may live inside.

    Breaks on (a) kept-index discontinuity (gap-split margins / subset rows)
    and (b) timestamp gaps > max_gap_s (recorder paused on occlusion). Rows
    are positions in the session's own cache arrays.
    """
    t = np.asarray(t, dtype=np.float64)
    idxs = np.arange(len(t)) if keep is None else np.asarray(sorted(keep))
    if len(idxs) == 0:
        return []
    segs = []
    start = int(idxs[0])
    prev = int(idxs[0])
    for raw in idxs[1:]:
        k = int(raw)
        if k != prev + 1 or (t[k] - t[prev]) > max_gap_s:
            segs.append((start, prev + 1))
            start = k
        prev = k
    segs.append((start, prev + 1))
    return segs


def window_ends(segments, window: int):
    """Label positions a full window can end at -- end row e covers
    [e-window+1, e]; segment rows before start+window-1 have no full window."""
    out = []
    for s, e in segments:
        out.extend(range(s + window - 1, e))
    return out


def noop_mask(labels_buttons, btn_mask=None) -> np.ndarray:
    """GPT item 8 no-op: zero active button tokens AND every button dim
    observed -- a frame is never 'idle' just because no button was detected
    (partial-mask frames are not no-op)."""
    quiet = ~np.asarray(labels_buttons).astype(bool).any(axis=1)
    if btn_mask is None:
        return quiet
    return quiet & np.asarray(btn_mask, dtype=bool).all(axis=1)


def rare_button_set(labels_buttons, rare_rate: float = RARE_RATE,
                    btn_mask=None) -> set:
    """Button indices whose train positive rate is in (0, rare_rate). With
    btn_mask the rate is positives/observed per dim (masked rate); absent
    buttons are never rare -- an oversampler cannot synthesize what never
    ran."""
    b = np.asarray(labels_buttons, dtype=np.float32)
    if btn_mask is None:
        pos = b.sum(axis=0)
        obs = np.full(b.shape[1], float(len(b)))
    else:
        m = np.asarray(btn_mask, dtype=np.float32)
        pos = (b * m).sum(axis=0)
        obs = m.sum(axis=0)
    rate = pos / np.maximum(1.0, obs)
    return set(np.where((pos > 0) & (rate < rare_rate))[0].tolist())


def oversampled_indices(n: int, rare_flags, factor: float = OVERSAMPLE):
    """Window indices for the train pass: every window once, plus extra
    copies of rare-action windows up to the 3x cap (GPT item 8). Order is
    deterministic; the DataLoader's seeded shuffle mixes them."""
    base = list(range(n))
    copies = max(1, min(3, int(round(factor))))
    for k in np.where(np.asarray(rare_flags, dtype=bool))[0].tolist():
        base.extend([int(k)] * (copies - 1))
    return base


def row_sample_weights(labels_buttons, mask_b, w_src,
                       no_op_weight: float = NOOP_WEIGHT):
    """Per-row sample weight w_row = w_src * w_noop. Returns (w_row,
    noop_flags). Rows with w_src == 0 (unlicensed sources) keep weight 0:
    they contribute nothing anywhere."""
    b = np.asarray(labels_buttons)
    mb = np.asarray(mask_b, dtype=bool)
    quiet = ~b.astype(bool).any(axis=1)
    noop = quiet & mb.all(axis=1)
    w_row = np.asarray(w_src, dtype=np.float32) * \
        np.where(noop, float(no_op_weight), 1.0).astype(np.float32)
    return w_row.astype(np.float32), noop


def element_weights(mask_b, conf_b, mask_a, conf_a, w_row, weights: dict):
    """Full per-element loss weights m*c*w_j*w_row -> (eb (N,21), ea (N,4)).
    w_j comes from the weights table (per-token buttons, per-dim axes);
    ea's lt/rt columns ride for a future trigger head."""
    wb_vec = np.asarray([weights["buttons"].get(t, 1.0)
                         for t in dc.BUTTON_ACTION_TOKENS], np.float32)
    wa_vec = np.asarray([weights["axes"].get(d, 1.0)
                         for d in dc.AXES_DIMS], np.float32)
    row = np.asarray(w_row, dtype=np.float32)[:, None]
    eb = (np.asarray(mask_b, dtype=np.float32)
          * np.asarray(conf_b, dtype=np.float32) * wb_vec[None] * row)
    ea = (np.asarray(mask_a, dtype=np.float32)
          * np.asarray(conf_a, dtype=np.float32) * wa_vec[None] * row)
    return eb.astype(np.float32), ea.astype(np.float32)


def fit_normalizer(feat_rows) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) over the concatenated TRAIN feature rows; zero-variance
    dims get std=1 so normalization never divides by ~0."""
    X = np.concatenate(feat_rows, axis=0).astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def idx_to_spans(idxs) -> list[dict]:
    """Compress sorted row indices into {row_start,row_end} spans."""
    idxs = sorted(int(k) for k in idxs)
    if not idxs:
        return []
    spans, s, p = [], idxs[0], idxs[0]
    for k in idxs[1:]:
        if k != p + 1:
            spans.append({"row_start": s, "row_end": p + 1})
            s = k
        p = k
    spans.append({"row_start": s, "row_end": p + 1})
    return spans


def masked_weighted_loss(logits, pred_a, b, a, wb, wa, *, pred_tr=None,
                         eps: float = EPS, coefs=None,
                         stick_mode: str = "all",
                         stick_eps: float = STICK_EPS):
    """GPT item 7 masked normalized loss over the last-step outputs:

      L = c_b * sum(wb*BCE(logits,b)) / (sum(wb)+eps)
        + c_s * sum(wa[:,:2]*SL1(pred_a,a[:,:2])) / (sum(wa[:,:2])+eps)
        + c_t * sum(wa[:,2:4]*SL1(pred_tr,a[:,:4])) / (sum(wa[:,2:4])+eps)

    wb/wa are the full element weights m*c*w_j*w_row from element_weights().
    A head whose mask sums to zero contributes exactly 0 (0/eps). pred_tr is
    only passed when a trigger head exists -- the current model has none.

    stick_mode (T-124): "all" = normalize over every observed row;
    "controlled" = only rows with |true lx|>stick_eps or |true ly|>stick_eps
    enter the stick numerator AND denominator, so no-op frames do not
    dominate the axis head's gradient. Still mask-aware: an unobserved axis
    contributes nothing either way.
    """
    import torch
    c_b, c_s, c_t = (coefs if coefs is not None
                     else (L_BUTTON, L_STICK, L_TRIGGER))
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    sl1 = torch.nn.SmoothL1Loss(reduction="none")
    loss = c_b * ((bce(logits, b) * wb).sum() / (wb.sum() + eps))
    wa_s = wa[:, :2]
    if stick_mode == "controlled":
        ctrl = ((a[:, 0].abs() > stick_eps)
                | (a[:, 1].abs() > stick_eps)).to(wa_s.dtype)
        wa_s = wa_s * ctrl.unsqueeze(1)
    loss = loss + c_s * ((sl1(pred_a, a[:, :2]) * wa_s).sum()
                         / (wa_s.sum() + eps))
    if pred_tr is not None:
        loss = loss + c_t * ((sl1(pred_tr, a[:, 2:4]) * wa[:, 2:4]).sum()
                             / (wa[:, 2:4].sum() + eps))
    return loss


def stick_feature_mode(want: str, has_delta: bool) -> str:
    """Resolved axis-head feature mode. auto = best available in the loaded
    caches (both when delta blocks exist, else static); an explicit
    delta/both request degrades to static when the cache lacks them."""
    if want == "auto":
        return "both" if has_delta else "static"
    if want in ("delta", "both") and not has_delta:
        return "static"
    return want


def stick_sel(mode: str, static_dim: int, input_dim: int) -> tuple:
    """(lo, hi) input-column range concatenated to the GRU hidden for the
    axis head: static -> the static prefix, delta -> the suffix after the
    static prefix, both -> the full matrix."""
    if mode == "delta":
        return (static_dim, input_dim)
    if mode == "both":
        return (0, input_dim)
    return (0, static_dim)                 # static (and fallback)


class EarlyStop:
    """best/bad bookkeeping: step(score) -> True when patience is exhausted."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best = float("inf")
        self.bad = 0

    def step(self, score: float) -> bool:
        if score < self.best:
            self.best = score
            self.bad = 0
            return False
        self.bad += 1
        return self.bad >= self.patience


def build_model(input_dim: int, hidden: int = 128, layers: int = 2,
                n_buttons: int = N_BUTTONS, static_dim: int | None = None,
                stick_sel=None):
    """GRU-BC policy: GRU(static prefix->hidden x layers) -> per-step button
    logits + tanh stick head over [hidden | selected feature columns].

    T-124: the model consumes the FULL feature matrix but slices it
    internally -- the GRU (and therefore the button head) only ever sees
    x[:, :, :static_dim]; the axis head reads the GRU hidden concatenated
    with x[:, :, stick_sel[0]:stick_sel[1]] (static / delta / both blocks
    per --stick-features). feat_mean/feat_std buffers normalize inside
    forward, so the scripted checkpoint consumes raw cache features."""
    import torch
    import torch.nn as nn
    static_dim = int(static_dim or input_dim)
    lo, hi = (stick_sel if stick_sel is not None else (0, static_dim))
    axis_in = hidden + max(0, int(hi - lo))

    class Net(nn.Module):
        __constants__ = ["static_dim", "stick_lo", "stick_hi"]

        def __init__(self):
            super().__init__()
            self.static_dim = static_dim
            self.stick_lo = lo
            self.stick_hi = hi
            self.gru = nn.GRU(static_dim, hidden, num_layers=layers,
                              batch_first=True)
            self.btn = nn.Linear(hidden, n_buttons)
            self.axis = nn.Linear(axis_in, 2)
            self.register_buffer("feat_mean", torch.zeros(input_dim))
            self.register_buffer("feat_std", torch.ones(input_dim))

        def forward(self, x):
            x = (x - self.feat_mean) / self.feat_std
            h, _ = self.gru(x[:, :, :self.static_dim])
            ax_in = torch.cat(
                [h, x[:, :, self.stick_lo:self.stick_hi]], dim=2)
            return self.btn(h), torch.tanh(self.axis(ax_in))

    return Net()


# ------------------------------------------------------------------ caches
def ensure_caches(sessions, cache_dir, *, reuse: bool = True,
                  encoder_arg: str = "auto", root=None,
                  picker: str = "ballpicker", device=None, batch: int = 64,
                  stack: int = fc.STACK, delta_lags: tuple = (),
                  delta_max_gap_s: float = fc.DELTA_MAX_GAP_S,
                  accept_delta_lags=None, valid_fn=None, builder=None,
                  quiet: bool = False) -> list[dict]:
    """Resolve one cache npz per session via the T-109 layer.

    reuse (default True): a cache is reused only when feature_cache.cache_valid
    passes on every pinned hash (schema+encoder+source+normalizer); otherwise
    the session's cache is rebuilt through fc.build_session_cache with the same
    extractor/embedder the T-109 CLI uses. delta_lags is the T-124 build
    schema; accept_delta_lags lists EXTRA lag sets whose schema hash is also
    acceptable for reuse (--stick-features auto honours both delta and
    static caches). valid_fn/builder are injectable for tests -- production
    uses the real layer.
    """
    root = Path(root) if root else REPO
    embedder = enc_path = None
    fshs = encoder_hash = None

    def _resolve_encoder():
        nonlocal embedder, enc_path, fshs, encoder_hash
        if fshs is None:
            embedder, enc_path = fc._make_embedder(encoder_arg, root,
                                                   device=device, batch=batch)
            encoder_hash = fc.sha256_file(enc_path) if enc_path else None
            dim = fc.encoder_dim(enc_path)
            variants = [tuple(delta_lags)] + [
                tuple(l) for l in (accept_delta_lags or ())
                if tuple(l) != tuple(delta_lags)]
            fshs = [fc.feature_schema_hash(dim, picker=picker, delta_lags=l,
                                           delta_max_gap_s=delta_max_gap_s)
                    for l in variants]
        return fshs, encoder_hash

    def _default_builder(**kw):
        fshs_, eh_ = _resolve_encoder()
        return fc.build_session_cache(
            kw["session_dir"], kw["out_path"], label_source=kw["label_source"],
            source_sha256=kw["source_sha256"], encoder_hash=eh_, fsh=fshs_[0],
            extract_fn=fc._radar_extract_fn(picker), embedder=embedder,
            stack=stack, delta_lags=delta_lags,
            delta_max_gap_s=delta_max_gap_s)

    results = []
    for s in sessions:
        sid, d, src = s["id"], Path(s["dir"]), s.get("label_source") or "HUMAN"
        out_p = fc.cache_out_path(d, sid, src, cache_dir)
        _ln, _rows, label_path = fc._load_label_rows(d)
        src_sha = fc.sha256_file(label_path) if label_path else None
        ok = False
        if reuse:
            if valid_fn is not None:
                ok = bool(valid_fn(out_p, session_id=sid))
            else:
                fshs_, eh_ = _resolve_encoder()
                ok = any(fc.cache_valid(out_p, session_id=sid, fsh=h,
                                        encoder_hash=eh_,
                                        source_sha256=src_sha)
                         for h in fshs_)
        if ok:
            results.append({"id": sid, "cache": str(out_p), "status": "reused"})
            if not quiet:
                print(f"[cache] {sid:<36s} REUSED {out_p}")
            continue
        b = builder or _default_builder
        meta = b(session_dir=d, out_path=out_p, session_id=sid,
                 label_source=src, source_sha256=src_sha,
                 delta_lags=delta_lags)
        results.append({"id": sid, "cache": str(out_p),
                        "status": meta.get("status", "built"),
                        "meta": meta})
        if not quiet:
            print(f"[cache] {sid:<36s} {meta.get('status','?'):<12s} -> {out_p}")
    return results


# --------------------------------------------------------------- train core
def _val_eval(model, mats, segs, buttons, axes, mask_b, mask_a, device,
              stick_mode: str = "all", stick_eps: float = STICK_EPS):
    """Teacher-forced per-frame pass over the val segments (hidden starts
    empty per segment -- deployment-realistic). Returns (masked_loss,
    masked_button_acc, stick_stats): only observed dims count, mask-only
    weights (no confidence/source/no-op scaling on val). stick_stats is the
    T-124 axis battery: masked MAE (all + controlled rows), per-axis
    Pearson corr, sign accuracy and mean prediction on controlled rows --
    the numbers the blind-stick diagnosis is judged on."""
    import torch
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    sl1 = torch.nn.SmoothL1Loss(reduction="none")
    model.eval()
    bsum = bden = asum = aden = hits = obs = 0.0
    ctl_sum = ctl_den = 0.0
    pa_l, ta_l, ma_l = [], [], []
    with torch.no_grad():
        for si, s, e in segs:
            x = torch.from_numpy(mats[si][s:e]).unsqueeze(0).to(device)
            logits, pred = model(x)
            b = torch.from_numpy(buttons[si][s:e]).unsqueeze(0).to(device)
            a = torch.from_numpy(axes[si][s:e]).unsqueeze(0).to(device)
            mb = torch.from_numpy(mask_b[si][s:e]).unsqueeze(0).to(device)
            ma = torch.from_numpy(mask_a[si][s:e]).unsqueeze(0).to(device)
            bsum += float((bce(logits, b) * mb).sum().item())
            bden += float(mb.sum().item())
            ma2 = ma[:, :, :2]
            err = sl1(pred, a[:, :, :2])
            asum += float((err * ma2).sum().item())
            aden += float(ma2.sum().item())
            ctrl = ((a[:, :, 0].abs() > stick_eps)
                    | (a[:, :, 1].abs() > stick_eps)).to(ma2.dtype)
            ctl_el = ctrl.unsqueeze(2) * ma2
            ctl_sum += float((err * ctl_el).sum().item())
            ctl_den += float(ctl_el.sum().item())
            hits += int((((torch.sigmoid(logits) > 0.5) == (b > 0.5))
                         & (mb > 0.5)).sum().item())
            obs += float((mb > 0.5).sum().item())
            pa_l.append(pred[0].cpu().numpy())
            ta_l.append(a[0, :, :2].cpu().numpy())
            ma_l.append(ma2[0].cpu().numpy())
    stick_den = ctl_den if stick_mode == "controlled" else aden
    vloss = (L_BUTTON * bsum / max(EPS, bden)
             + L_STICK * (ctl_sum if stick_mode == "controlled" else asum)
             / max(EPS, stick_den))
    stats = {"stick_mae": asum / max(EPS, aden),
             "stick_mae_ctl": ctl_sum / max(EPS, ctl_den)}
    if pa_l:
        pa = np.concatenate(pa_l, axis=0)
        ta = np.concatenate(ta_l, axis=0)
        ma = np.concatenate(ma_l, axis=0) > 0.5
        ctrl_rows = (np.abs(ta[:, 0]) > stick_eps) \
            | (np.abs(ta[:, 1]) > stick_eps)
        stats["n_rows"] = int(len(ta))
        stats["n_ctrl"] = int(ctrl_rows.sum())
        for j, name in ((0, "lx"), (1, "ly")):
            obs_j = ma[:, j]
            pj, tj = pa[obs_j, j], ta[obs_j, j]
            if len(tj) > 1 and pj.std() > 0 and tj.std() > 0:
                stats[f"stick_corr_{name}"] = float(np.corrcoef(pj, tj)[0, 1])
            else:
                stats[f"stick_corr_{name}"] = 0.0
            ctl_j = obs_j & (np.abs(ta[:, j]) > stick_eps)
            if ctl_j.any():
                stats[f"stick_sign_{name}"] = float(
                    (np.sign(pa[ctl_j, j]) == np.sign(ta[ctl_j, j])).mean())
            else:
                stats[f"stick_sign_{name}"] = 0.0
            mp = obs_j & ctrl_rows
            stats[f"stick_mpred_ctl_{name}"] = float(
                pa[mp, j].mean()) if mp.any() else 0.0
    return vloss, hits / max(1.0, obs), stats


def _state_fingerprint(split_spec: dict) -> str:
    blob = json.dumps({"m": split_spec["method"],
                       "tr": split_spec["train_rows"],
                       "ev": split_spec["eval_rows"]},
                      sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def train(cfg, *, _ensure_caches=None) -> dict:
    """Full run: manifest -> caches -> split -> windows -> loop -> export.

    Returns the meta dict that is also written to <out>.json. `_ensure_caches`
    injects the cache layer for tests; production uses ensure_caches().
    """
    import torch
    from torch.utils.data import DataLoader

    seed = int(cfg.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    manifest_path = Path(cfg.manifest)
    manifest = load_manifest(manifest_path)
    manifest_sha = fc.sha256_file(manifest_path)
    sel = resolve_manifest_sessions(manifest)
    sessions = sel["train"] + sel["val"]
    guard_holdout(sel["holdout"], [s["id"] for s in sessions])

    root = Path(manifest.get("root") or cfg.root)
    ensure = _ensure_caches or ensure_caches
    # T-124 stick plan: which cache schema to require/accept, then which
    # feature blocks feed the axis head.
    lags = fc.parse_delta_lags(getattr(cfg, "delta_lags", None))
    accept = None
    if cfg.stick_features in ("delta", "both"):
        lags = lags or fc.DEFAULT_DELTA_LAGS
    elif cfg.stick_features == "auto":
        lags = lags or fc.DEFAULT_DELTA_LAGS
        accept = (lags, ())                # delta cache or static cache
    got = ensure(sessions, cfg.cache_dir or (root / "data" / "feature_cache"),
                 reuse=cfg.reuse_cache, encoder_arg=cfg.encoder, root=root,
                 device=(cfg.device if cfg.device != "auto" else None),
                 batch=cfg.cache_batch, delta_lags=lags,
                 delta_max_gap_s=getattr(cfg, "delta_max_gap_s",
                                         fc.DELTA_MAX_GAP_S),
                 accept_delta_lags=accept)
    caches = {}
    for row in got:
        if row["status"] in ("reused", "built", "rebuilt_stale"):
            caches[row["id"]] = load_cache(row["cache"])
        else:
            print(f"[abort] cache for {row['id']}: {row['status']} "
                  f"{(row.get('meta') or {}).get('reason', '')}")
    missing = [s["id"] for s in sessions if s["id"] not in caches]
    if missing:
        raise SystemExit(f"[abort] no usable cache for session(s): {missing}")

    want = cfg.features
    if cfg.stick_features != "static" and not want.endswith("+delta"):
        want += "+delta"
    layout = want
    for s in sessions:
        layout = resolve_layout(caches[s["id"]], layout)
    stick_mode_feat = stick_feature_mode(cfg.stick_features,
                                         "+delta" in layout)
    if cfg.stick_features in ("delta", "both") \
            and stick_mode_feat == "static":
        print(f"[stick] {cfg.stick_features} requested but resolved caches "
              f"carry no delta blocks -> static axis features")
    if layout != cfg.features:
        print(f"[features] {cfg.features} -> {layout} "
              f"(stick={stick_mode_feat})")
    # ---------------- contract: masks/conf/source per row ----------------
    sw_path = getattr(cfg, "source_weights", None)
    sw = dc.load_source_weights(sw_path)
    weights_sha = (fc.sha256_file(sw_path)
                   if sw_path and Path(sw_path).exists() else None)
    head_coefs = (float(sw["heads"]["button"]), float(sw["heads"]["stick"]),
                  float(sw["heads"]["trigger"]))

    mats, buttons, axes, ts = [], [], [], []
    sid_of = []
    contract_stats = {}
    mask_b_l, mask_a_l = [], []
    eb_l, ea_l, w_row_l = [], [], []
    for s in sessions:
        c = caches[s["id"]]
        mats.append(feature_matrix(c, layout))
        if mats[-1].shape[1] != mats[0].shape[1] \
                or ("+delta" in layout
                    and c["delta_lags"] != caches[sessions[0]["id"]]
                    .get("delta_lags")):
            raise SystemExit(
                f"[abort] feature width/lag mismatch: {s['id']} "
                f"{mats[-1].shape[1]} vs {mats[0].shape[1]} "
                f"(lags={c.get('delta_lags')})")
        buttons.append(c["labels_buttons"])
        ax = c["labels_axes"]
        if ax.shape[1] < 4:                    # older 2-col caches
            ax = np.pad(ax, ((0, 0), (0, 4 - ax.shape[1])))
        axes.append(ax[:, :4].astype(np.float32))
        ts.append(c["t"])
        sid_of.append(s["id"])
        ann = dc.session_label_arrays(
            c, s.get("dir"), weights=sw,
            ctx={"label_source": s.get("label_source"),
                 "source_id": s.get("source_id")})
        contract_stats[s["id"]] = ann["stats"]
        w_row, _noop = row_sample_weights(
            c["labels_buttons"], ann["mask_b"], ann["w_src"],
            cfg.no_op_weight)
        eb, ea = element_weights(ann["mask_b"], ann["conf_b"],
                                 ann["mask_a"], ann["conf_a"], w_row, sw)
        mask_b_l.append(ann["mask_b"])
        mask_a_l.append(ann["mask_a"])
        eb_l.append(eb)
        ea_l.append(ea)
        w_row_l.append(w_row)
    mask_b_f = [m.astype(np.float32) for m in mask_b_l]
    mask_a_f = [m.astype(np.float32) for m in mask_a_l]

    # ---------------- split ----------------
    train_keep: dict[str, list[int]] = {}
    val_keep: dict[str, list[int]] = {}
    gap_res = None
    if cfg.split == "gap":
        timelines = [{"session_id": sid_of[i], "t": ts[i].tolist()}
                     for i in range(len(sessions))]
        gap_res = gs.gap_split(timelines, val_frac=cfg.gap_frac,
                               gap_s=cfg.gap_s, anchor=cfg.gap_anchor,
                               val_session=cfg.gap_val_session)
        if not gap_res.get("ok"):
            raise SystemExit(f"[abort] gap split infeasible: "
                             f"{gap_res.get('reason')}")
        train_keep = {k: v for k, v in gap_res["train"].items()}
        val_keep = {k: v for k, v in gap_res["val"].items() if v}
    else:
        train_keep = {s["id"]: None for s in sel["train"]}
        val_keep = {s["id"]: None for s in sel["val"]}

    si_of = {sid: i for i, sid in enumerate(sid_of)}
    train_rows = [{"session_id": sid, **sp} for sid in train_keep
                  for sp in idx_to_spans(train_keep[sid] if train_keep[sid]
                                         is not None else range(len(ts[si_of[sid]])))]
    eval_rows = [{"session_id": sid, **sp} for sid in val_keep
                 for sp in idx_to_spans(val_keep[sid] if val_keep[sid]
                                        is not None else range(len(ts[si_of[sid]])))]
    gap_meta = None
    if gap_res is not None:
        gap_meta = {k: v for k, v in gap_res.items()
                    if k not in ("train", "val", "dropped")}
        gap_meta["counts"] = {
            "train": sum(len(v) for v in gap_res["train"].values()),
            "val": sum(len(v) for v in gap_res["val"].values()),
            "dropped": sum(len(v) for v in gap_res["dropped"].values())}
    split_spec = {"method": cfg.split, "train_rows": train_rows,
                  "eval_rows": eval_rows,
                  "val": [{"session_id": sid} for sid in val_keep],
                  "gap": gap_meta}
    for row in eval_rows:
        row["cache"] = caches[row["session_id"]]["path"]
    for row in train_rows:
        row["cache"] = caches[row["session_id"]]["path"]

    tr_segs = [(si_of[sid], s, e)
               for sid in train_keep
               for s, e in contiguous_segments(ts[si_of[sid]], train_keep[sid],
                                               cfg.max_gap_s)]
    va_segs = [(si_of[sid], s, e)
               for sid in val_keep
               for s, e in contiguous_segments(ts[si_of[sid]], val_keep[sid],
                                               cfg.max_gap_s)]
    tr_feat_rows = [mats[si][train_keep[sid_of[si]]]
                    if train_keep[sid_of[si]] is not None else mats[si]
                    for si in range(len(sessions)) if sid_of[si] in train_keep]
    mean, std = fit_normalizer(tr_feat_rows)

    # ---------------- windows / weights ----------------
    # Excluded rows (source weight 0) never even produce a window sample.
    samples = [(si, e) for si, s, e2 in tr_segs
               for e in window_ends([(s, e2)], cfg.window)
               if w_row_l[si][e] > 0.0]
    tr_keep_of = lambda si: train_keep[sid_of[si]]
    tr_btn_rows = np.concatenate(
        [buttons[si][tr_keep_of(si)]
         if tr_keep_of(si) is not None else buttons[si]
         for si in range(len(sessions)) if sid_of[si] in train_keep], axis=0)
    tr_msk_rows = np.concatenate(
        [mask_b_l[si][tr_keep_of(si)]
         if tr_keep_of(si) is not None else mask_b_l[si]
         for si in range(len(sessions)) if sid_of[si] in train_keep], axis=0)
    rare = rare_button_set(tr_btn_rows, cfg.rare_rate, btn_mask=tr_msk_rows)
    rare_cols = np.array(sorted(rare), dtype=np.int64)
    flags = np.array([bool(len(rare_cols))
                    and bool(((buttons[si][e][rare_cols] > 0)
                              & mask_b_l[si][e][rare_cols]).any())
                    for si, e in samples])
    order = oversampled_indices(len(samples), flags, cfg.oversample)
    n_rare_w = int(flags.sum())
    n_excl = int(sum(st["excluded"] for st in contract_stats.values()))
    print(f"[data] layout={layout} F={mats[0].shape[1]} sessions={len(sessions)} "
          f"train_rows={sum(e - s for _i, s, e in tr_segs)} "
          f"val_rows={sum(e - s for _i, s, e in va_segs)}")
    for sid in sid_of:
        st = contract_stats[sid]
        print(f"[contract] {sid:<36s} mode={st['mode']:<10s} "
              f"src={st['by_source']} excluded={st['excluded']} "
              f"defaulted={st['defaulted']} "
              f"obs_b={st['observed_button_frac']:.3f} "
              f"obs_a={st['observed_axis_frac']:.3f}")
    print(f"[data] windows={len(samples)} oversampled={len(order)} "
          f"rare_windows={n_rare_w} rare_buttons={sorted(rare)} "
          f"noop_w={cfg.no_op_weight} excluded_rows={n_excl}")

    device = (cfg.device if cfg.device != "auto"
              else ("cuda" if torch.cuda.is_available() else "cpu"))
    c0 = caches[sid_of[0]]
    static_dim = feature_matrix(
        c0, layout[:-len("+delta")] if layout.endswith("+delta")
        else layout).shape[1]
    ax_sel = stick_sel(stick_mode_feat, static_dim, mats[0].shape[1])
    model = build_model(mats[0].shape[1], hidden=cfg.hidden,
                        layers=cfg.layers, n_buttons=buttons[0].shape[1],
                        static_dim=static_dim, stick_sel=ax_sel).to(device)
    model.feat_mean.data = torch.from_numpy(mean).to(device)
    model.feat_std.data = torch.from_numpy(std).to(device)

    class WindowDS(torch.utils.data.Dataset):
        """One sample = a full window [e-window+1, e] of features + the label
        at e + that row's per-element loss weights (m*c*w_j*w_row). order
        carries oversampling duplicates."""
        def __init__(self, order):
            self.order = np.asarray(order, dtype=np.int64)

        def __len__(self):
            return len(self.order)

        def __getitem__(self, i):
            si, e = samples[self.order[i]]
            x = torch.from_numpy(
                np.ascontiguousarray(mats[si][e - cfg.window + 1:e + 1]))
            return (x, torch.from_numpy(buttons[si][e]),
                    torch.from_numpy(axes[si][e]),
                    torch.from_numpy(eb_l[si][e]),
                    torch.from_numpy(ea_l[si][e]))

    loader = DataLoader(WindowDS(order), batch_size=cfg.batch,
                        shuffle=True, num_workers=cfg.workers,
                        pin_memory=(device == "cuda"), drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs * max(1, len(loader))))
    amp = bool(cfg.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.pt")
    stop = EarlyStop(cfg.patience)
    start_epoch = 0
    history = []
    cfg_fp = {"window": cfg.window, "hidden": cfg.hidden, "layers": cfg.layers,
              "features": layout, "split_fp": _state_fingerprint(split_spec),
              "stick": stick_mode_feat, "stick_loss": cfg.stick_loss}
    if cfg.resume:
        st = torch.load(cfg.resume, map_location=device, weights_only=False)
        if st.get("cfg_fp") != cfg_fp:
            raise SystemExit(f"[abort] resume fingerprint mismatch: "
                             f"{st.get('cfg_fp')} != {cfg_fp}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_epoch = st["epoch"] + 1
        stop.best, stop.bad = st["best"], st["bad"]
        history = st["history"]
        torch.set_rng_state(st["rng"])
        if st.get("cuda_rng") and device == "cuda":
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])
        print(f"[resume] {cfg.resume} -> epoch {start_epoch + 1} "
              f"(best {stop.best:.4f})")

    epochs_done = start_epoch
    for ep in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        run = 0.0
        for x, b, a, wb, wa in loader:
            x, b, a, wb, wa = (x.to(device), b.to(device), a.to(device),
                               wb.to(device), wa.to(device))
            with torch.autocast("cuda", enabled=amp):
                logits, pred = model(x)
                loss = masked_weighted_loss(logits[:, -1], pred[:, -1],
                                            b, a, wb, wa, coefs=head_coefs,
                                            stick_mode=cfg.stick_loss)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        vloss, vacc, stick_stats = _val_eval(
            model, mats, va_segs, buttons, axes, mask_b_f, mask_a_f, device,
            stick_mode=cfg.stick_loss)
        row = {"epoch": ep + 1,
               "train_loss": round(run / max(1, len(loader)), 4),
               "val_loss": round(vloss, 4), "val_button_acc": round(vacc, 4),
               **{k: round(v, 4) if isinstance(v, float) else v
                  for k, v in stick_stats.items()},
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(json.dumps(row))
        epochs_done = ep + 1
        improved = vloss < stop.best
        if improved:
            scripted = torch.jit.script(model.cpu().eval())
            scripted.save(str(out))
            model.to(device)
        should_stop = stop.step(vloss)
        torch.save({"epoch": ep, "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best": stop.best, "bad": stop.bad,
                    "history": history, "cfg_fp": cfg_fp,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": (torch.cuda.get_rng_state_all()
                                 if device == "cuda" else None),
                    "np_rng": np.random.get_state(),
                    "py_rng": random.getstate()}, state_path)
        if should_stop:
            print(f"[stop] no val improvement for {stop.bad} epochs "
                  f"(best {stop.best:.4f})")
            break

    meta = {"status": "done", "kind": "gru_bc",
            "created_by": "agent.train_gru (T-110)",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "args": {k: v for k, v in vars(cfg).items()
                     if isinstance(v, (str, int, float, bool)) or v is None},
            "seed": seed, "seeds_plan": list(SEEDS),
            "window": cfg.window, "hidden": cfg.hidden, "layers": cfg.layers,
            "input_dim": int(mats[0].shape[1]), "feature_layout": layout,
            "stick": {"features": cfg.stick_features,
                      "mode": stick_mode_feat, "sel": list(ax_sel),
                      "static_dim": int(static_dim),
                      "delta_lags": list(lags), "loss": cfg.stick_loss},
            "normalizer_version": fc.NORMALIZER_VERSION,
            "normalizer": {"mean": mean.tolist(), "std": std.tolist()},
            "manifest": str(manifest_path), "manifest_sha256": manifest_sha,
            "cache_sha256": {sid: fc.sha256_file(caches[sid]["path"])
                             for sid in sid_of},
            "encoder": cfg.encoder,
            "split": split_spec,
            "split_fingerprint": cfg_fp["split_fp"],
            "contract": {"version": dc.CONTRACT_VERSION,
                         "source_weights": (str(sw_path) if sw_path
                                            else "builtin-defaults"),
                         "weights_sha256": weights_sha,
                         "head_coefs": {"button": head_coefs[0],
                                        "stick": head_coefs[1],
                                        "trigger": head_coefs[2]},
                         "no_op_weight": cfg.no_op_weight,
                         "sessions": contract_stats},
            "data": {"train_windows": len(samples),
                     "oversampled": len(order),
                     "rare_windows": n_rare_w,
                     "rare_buttons": sorted(rare),
                     "no_op_weight": cfg.no_op_weight,
                     "excluded_rows": n_excl,
                     "segments": {"train": len(tr_segs), "val": len(va_segs)}},
            "history": history, "epochs_completed": epochs_done,
            "best_val_loss": round(stop.best, 4),
            "eval": (min(history, key=lambda r: r["val_loss"])
                     if history else {}),
            "exported": str(out), "state": str(state_path)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2),
                                        encoding="utf-8")
    print(f"[done] {out} epochs={epochs_done} best_val={stop.best:.4f}")
    return meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m agent.train_gru",
        description="Temporal GRU-BC trainer on the T-109 feature cache.")
    ap.add_argument("--manifest", default=None,
                    help="frozen train manifest (default: newest "
                         "data/manifests/train_manifest_*.json under --root)")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--cache-dir", default=None,
                    help="feature cache dir (default <root>/data/feature_cache)")
    ap.add_argument("--encoder", default="auto",
                    help="cache embedding source: auto|none|path.pt")
    ap.add_argument("--reuse-cache", dest="reuse_cache",
                    action="store_true", default=True)
    ap.add_argument("--no-reuse-cache", dest="reuse_cache",
                    action="store_false")
    ap.add_argument("--cache-batch", type=int, default=64)
    ap.add_argument("--split", choices=["manifest", "gap"], default="manifest")
    ap.add_argument("--gap-frac", type=float, default=0.10)
    ap.add_argument("--gap-s", type=float, default=90.0,
                    help="dead zone each side of the val span (GPT item 2)")
    ap.add_argument("--gap-anchor", choices=["middle", "tail"], default="middle")
    ap.add_argument("--gap-val-session", default=None)
    ap.add_argument("--max-gap-s", type=float, default=MAX_GAP_S,
                    help="timestamp gaps above this break a segment")
    ap.add_argument("--features", choices=["emb+radar", "emb", "radar",
                                           "emb+radar+delta", "emb+delta",
                                           "radar+delta"],
                    default="emb+radar")
    ap.add_argument("--stick-features",
                    choices=["auto", "static", "delta", "both"],
                    default="auto",
                    help="which feature blocks feed the axis head (T-124); "
                         "the button head always uses static features")
    ap.add_argument("--delta-lags", default=None,
                    help="comma lags for the T-124 delta cache schema "
                         "(default: 1,2,4,8 whenever a delta/both/auto "
                         "stick plan needs a build)")
    ap.add_argument("--delta-max-gap-s", type=float,
                    default=fc.DELTA_MAX_GAP_S,
                    help="a delta never spans a timestamp break above this")
    ap.add_argument("--stick-loss", choices=["all", "controlled"],
                    default="controlled",
                    help="stick SmoothL1 normalization: controlled = only "
                         "rows with |lx|>eps or |ly|>eps count (T-124)")
    ap.add_argument("--window", type=int, default=32,
                    help="temporal window (16 = single ablation per GPT 4)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5,
                    help="early stop after N val-loss regressions")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=CLIP)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"campaign seeds: {SEEDS}")
    ap.add_argument("--source-weights", default=str(SOURCE_WEIGHTS),
                    help="source/per-dim weight table "
                         "(agent/source_weights.yaml)")
    ap.add_argument("--no-op-weight", type=float, default=NOOP_WEIGHT)
    ap.add_argument("--rare-rate", type=float, default=RARE_RATE)
    ap.add_argument("--oversample", type=float, default=OVERSAMPLE,
                    help="rare-window oversample factor, hard cap 3x")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers (0 = Windows-safe)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None,
                    help="checkpoint path (default out/fc/bc/gru_w<W>_s<seed>.pt)")
    ap.add_argument("--resume", default=None, help="state .pt to continue")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.manifest is None:
        mp = fc._latest_manifest(args.root)
        if mp is None:
            print("[abort] no manifest found (pass --manifest)")
            return 2
        args.manifest = str(mp)
    if args.out is None:
        args.out = str(REPO / "out" / "fc" / "bc"
                       / f"gru_w{args.window}_s{args.seed}.pt")
    try:
        train(args)
    except SystemExit as exc:
        print(exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
