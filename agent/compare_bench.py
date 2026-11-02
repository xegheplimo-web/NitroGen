"""Fair benchmark: per-frame BC champion vs temporal GRU-BC (job T-110, GPT
consult docs/gpt_consult_full_model_20261102.md items 9-10).

Runs the IDENTICAL evaluation over Benchmark A (the champion TorchScript --
ResNet-18 stack-N per-frame BC, loaded and inferred exactly like
agent/eval_checkpoint.py does) and Benchmark B (one or more scripted GRU-BC
checkpoints from agent/train_gru.py):

  * same eval rows: the --split-spec (a train_gru meta .json carries
    split.eval_rows) or, absent a spec, the manifest val sessions -- never the
    holdout list, enforced by train_gru.guard_holdout;
  * same labels/preprocessing/action mapping: truth comes from the same T-109
    feature-cache rows both models are scored on (champion consumes the same
    rows' JPEGs through train_bc.Session, GRU consumes the same rows' cached
    feature vectors -- each model's own deployment-realistic input encoding);
  * same metric battery from one implementation: per-element button accuracy,
    macro-F1 (support >= 20, eval_checkpoint convention), per-button frame
    P/R/F1, per-button EVENT precision/recall (press events = runs of held
    frames; a predicted event is correct when its time interval overlaps a
    true event), exact-action-match rate (button set + deadzone-binned stick),
    stick MAE (all rows + controlled rows |true lx| or |ly| > eps), and
    teacher-forced sequence metrics (windows fully correct). Champion and GRU
    are both evaluated teacher-forced -- predictions never feed back as
    inputs in either architecture.

Writes out/fc/bc/bench_report.json: per seed per model metrics, the seeds,
sha256 of every input (manifest, caches, checkpoints, spec, skill tags), the
offline thresholds, and a documented-but-not-executed offline verdict
(candidate selection happens BEFORE opening the locked holdout; the holdout
is evaluated once, later, by the promotion gate -- never here).

    python -m agent.compare_bench --champion out/fc/bc/policy_s3.pt \
        --gru out/fc/bc/gru_w32_s42.pt out/fc/bc/gru_w32_s123.pt \
        --manifest data/manifests/train_manifest_20261102.json \
        --out out/fc/bc/bench_report.json

Module top is stdlib+numpy; torch/cv2 import lazily inside the predictors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

from agent import feature_cache as fc  # noqa: E402
from agent import train_gru as tg      # noqa: E402
from agent import dataset_contract as dc  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

# Offline release thresholds -- GPT item 10 (documented here, applied in
# offline_verdict; promotion itself is out of scope for this card).
THRESHOLDS = {"button_acc": 0.94, "macro_f1": 0.75,
              "stick_mae_controlled": 0.15, "max_skill_drop": 0.02}
MIN_SUPPORT = 20        # eval_checkpoint convention for macro-F1 eligibility
STICK_EPS = 0.15        # 'controlled' = |true lx| or |ly| above this deadzone
EVENT_GAP_S = 0.0       # press events split on any release (no gap merging)


# ------------------------------------------------------------------ events
def _events_from_binary(flags, t, gap_s: float = 0.0):
    """Maximal runs of 1s -> [(i0, i1, t0, t1)]; consecutive runs separated by
    <= gap_s seconds merge into one event."""
    flags = np.asarray(flags, dtype=bool)
    t = np.asarray(t, dtype=np.float64)
    runs = []
    k = 0
    n = len(flags)
    while k < n:
        if not flags[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and flags[j + 1]:
            j += 1
        runs.append((k, j, float(t[k]), float(t[j])))
        k = j + 1
    if gap_s > 0:
        merged = []
        for r in runs:
            if merged and r[2] - merged[-1][3] <= gap_s:
                merged[-1] = (merged[-1][0], r[1], merged[-1][2], r[3])
            else:
                merged.append(r)
        runs = merged
    return runs


def event_pr(pred_flags, true_flags, t, gap_s: float = 0.0) -> dict:
    """Event-level precision/recall for one button: a predicted press event
    is correct when its [t0, t1] interval overlaps a true event's interval."""
    pev = _events_from_binary(pred_flags, t, gap_s)
    tev = _events_from_binary(true_flags, t, gap_s)
    tp_pred = sum(1 for p in pev
                  if any(p[2] <= te[3] and te[2] <= p[3] for te in tev))
    tp_true = sum(1 for te in tev
                  if any(p[2] <= te[3] and te[2] <= p[3] for p in pev))
    return {"precision": (round(tp_pred / len(pev), 4) if pev else None),
            "recall": (round(tp_true / len(tev), 4) if tev else None),
            "pred_events": len(pev), "true_events": len(tev)}


# ------------------------------------------------------------------ metrics
def evaluate_blocks(blocks, window: int = 32, stick_eps: float = STICK_EPS,
                    event_gap_s: float = EVENT_GAP_S) -> dict:
    """Metric battery over predicted-vs-true blocks. Each block:
    {probs (N,21), axes_pred (N,2), truth_b (N,21), truth_a (N,2), t (N),
    optional mask_b (N,21), mask_a (N,4), src (N,)}.

    Masked metrics (T-118): a dim/row with mask 0 contributes NOTHING -- it
    is not a zero label. Only observed elements enter tp/fp/fn/hits/mae,
    only fully-observed frames count as no-op evidence (GPT item 8), exact
    match ignores masked dims, and windows need every row evaluable. Frame
    metrics accumulate globally; event/sequence metrics stay inside block
    boundaries."""
    N_BTN = len(BUTTON_ACTION_TOKENS)
    tp = np.zeros(N_BTN)
    fp = np.zeros(N_BTN)
    fn = np.zeros(N_BTN)
    hits = total = exact = exact_n = 0
    mae_sum = mae_n = ctrl_sum = ctrl_n = 0.0
    win_full = win_n = 0
    ev_pred_n = np.zeros(N_BTN)
    ev_pred_hit = np.zeros(N_BTN)
    ev_true_n = np.zeros(N_BTN)
    ev_true_hit = np.zeros(N_BTN)
    idle = south_pred = rt_pred = 0
    full_obs_rows = true_noop_rows = pred_idle_full = partial_rows = 0
    i_south = BUTTON_ACTION_TOKENS.index("SOUTH")
    i_rt = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")

    for blk in blocks:
        probs = np.asarray(blk["probs"], dtype=np.float32)
        pa = np.asarray(blk["axes_pred"], dtype=np.float32)
        tb = np.asarray(blk["truth_b"], dtype=np.float32)
        ta = np.asarray(blk["truth_a"], dtype=np.float32)
        t = np.asarray(blk["t"], dtype=np.float64)
        n = len(t)
        pred = (probs > 0.5)
        true = tb.astype(bool)
        mb = (np.asarray(blk["mask_b"], dtype=bool)
              if blk.get("mask_b") is not None
              else np.ones((n, N_BTN), dtype=bool))
        ma = (np.asarray(blk["mask_a"], dtype=bool)
              if blk.get("mask_a") is not None
              else np.ones((n, 4), dtype=bool))
        assert mb.shape == true.shape, "mask_b shape must match truth"
        assert ma.shape == (n, 4), "mask_a must be (N,4)"
        ma2 = ma[:, :2]                            # lx, ly only
        tp += (pred & true & mb).sum(axis=0)
        fp += (pred & ~true & mb).sum(axis=0)
        fn += (~pred & true & mb).sum(axis=0)
        hits += int(((pred == true) & mb).sum())
        total += int(mb.sum())
        south_pred += int(pred[:, i_south].sum())
        rt_pred += int(pred[:, i_rt].sum())
        full_obs = mb.all(axis=1)
        quiet = ~true.any(axis=1)
        full_obs_rows += int(full_obs.sum())
        true_noop_rows += int((full_obs & quiet).sum())
        partial_rows += int((~full_obs).sum())
        no_btn = ~pred.any(axis=1)
        no_stick = (np.abs(pa[:, 0]) <= stick_eps) & (np.abs(pa[:, 1]) <= stick_eps)
        idle += int((no_btn & no_stick).sum())
        pred_idle_full += int((no_btn & no_stick & full_obs).sum())

        pred_bin = np.where(np.abs(pa) <= stick_eps, 0, np.sign(pa))
        true_bin = np.where(np.abs(ta) <= stick_eps, 0, np.sign(ta))
        row_ok = (((pred == true) | ~mb).all(axis=1)
                  & ((pred_bin == true_bin) | ~ma2).all(axis=1))
        row_ev = mb.any(axis=1) | ma2.any(axis=1)  # >=1 observed element
        exact += int((row_ok & row_ev).sum())
        exact_n += int(row_ev.sum())

        err = np.abs(pa - ta)
        mae_sum += float((err * ma2).sum())
        mae_n += int(ma2.sum())
        ctrl_rows = (np.abs(ta[:, 0]) > stick_eps) | (np.abs(ta[:, 1]) > stick_eps)
        ctrl_el = ctrl_rows[:, None] & ma2
        ctrl_sum += float((err * ctrl_el).sum())
        ctrl_n += int(ctrl_el.sum())

        for e in tg.window_ends([(0, len(t))], window):
            w0 = e - window + 1
            if not row_ev[w0:e + 1].all():
                continue               # a masked row makes the window inert
            win_n += 1
            if row_ok[w0:e + 1].all():
                win_full += 1

        for bi in range(N_BTN):
            obs = mb[:, bi]
            pev = _events_from_binary(pred[:, bi] & obs, t, event_gap_s)
            tev = _events_from_binary(true[:, bi] & obs, t, event_gap_s)
            ev_pred_n[bi] += len(pev)
            ev_true_n[bi] += len(tev)
            ev_pred_hit[bi] += sum(
                1 for p in pev
                if any(p[2] <= te[3] and te[2] <= p[3] for te in tev))
            ev_true_hit[bi] += sum(
                1 for te in tev
                if any(p[2] <= te[3] and te[2] <= p[3] for p in pev))

    per_button = {}
    per_button_events = {}
    for bi, name in enumerate(BUTTON_ACTION_TOKENS):
        support = int(tp[bi] + fn[bi])
        if tp[bi] + fp[bi] + fn[bi] > 0:
            p = tp[bi] / max(1e-9, tp[bi] + fp[bi])
            r = tp[bi] / max(1e-9, tp[bi] + fn[bi])
            per_button[name] = {"precision": round(float(p), 3),
                                "recall": round(float(r), 3),
                                "f1": round(2 * p * r / max(1e-9, p + r), 3),
                                "support": support}
        if ev_true_n[bi] or ev_pred_n[bi]:
            per_button_events[name] = {
                "precision": (round(float(ev_pred_hit[bi] / ev_pred_n[bi]), 3)
                              if ev_pred_n[bi] > 0 else None),
                "recall": (round(float(ev_true_hit[bi] / ev_true_n[bi]), 3)
                           if ev_true_n[bi] > 0 else None),
                "true_events": int(ev_true_n[bi]),
                "pred_events": int(ev_pred_n[bi])}
    active = [v for v in per_button.values() if v["support"] >= MIN_SUPPORT]
    n_rows = max(1, sum(len(b["t"]) for b in blocks))
    noop = {"fully_observed_rows": int(full_obs_rows),
            "partial_observed_rows": int(partial_rows),
            "true_noop": int(true_noop_rows),
            "pred_idle_fully_observed": int(pred_idle_full),
            "true_noop_rate": round(true_noop_rows / max(1, full_obs_rows), 4)}
    return {"frames": n_rows,
            "observed_button_elems": int(total),
            "button_acc": round(hits / max(1, total), 4),
            "macro_f1": (round(float(np.mean([v["f1"] for v in active])), 4)
                         if active else 0.0),
            "per_button": per_button,
            "event_per_button": per_button_events,
            "exact_action_match": round(exact / max(1, exact_n), 4),
            "stick_mae": round(mae_sum / max(1, mae_n), 4),
            "stick_mae_controlled": round(ctrl_sum / max(1, ctrl_n), 4),
            "controlled_frames_ratio": round(ctrl_n / max(1, mae_n), 4),
            "window_exact_match": round(win_full / max(1, win_n), 4),
            "windows": win_n,
            "noop": noop,
            "predicted_south_spam_rate": round(south_pred / n_rows, 4),
            "predicted_rt_spam_rate": round(rt_pred / n_rows, 4),
            "predicted_idle_ratio": round(idle / n_rows, 4)}


def per_source_metrics(blocks, metrics_of) -> dict:
    """{source_id: metrics} -- eval rows aggregated by contract source_id.

    Rows whose source resolved to weight 0 still appear in the breakdown
    (their dims are fully masked so the metrics are inert) -- the table
    never hides data that reached evaluation."""
    by_src = {}
    for blk in blocks:
        src = blk.get("src")
        if src is None:
            src = np.asarray(["unattributed"] * len(blk["t"]))
        for s in np.unique(src):
            sel = (src == s)
            sub = {k: (v[sel] if isinstance(v, np.ndarray)
                       and v.shape[0] == sel.shape[0] else v)
                   for k, v in blk.items()}
            by_src.setdefault(str(s), []).append(sub)
    res = {}
    for s, subs in sorted(by_src.items()):
        m = metrics_of(subs)
        res[s] = m
    return res


# ---------------------------------------------------------------- predictors
def predict_gru(ckpt, mats_list, device: str):
    """Scripted GRU -> (probs, axes) over each feature block; self-normalizing
    checkpoint consumes raw cache features, hidden starts empty per block."""
    import torch
    model = torch.jit.load(str(ckpt), map_location=device).eval()
    probs, axes = [], []
    with torch.no_grad():
        for F in mats_list:
            x = torch.from_numpy(np.asarray(F, np.float32)).unsqueeze(0).to(device)
            logits, pa = model(x)
            probs.append(torch.sigmoid(logits)[0].cpu().numpy())
            axes.append(pa[0].cpu().numpy())
    return (np.concatenate(probs, axis=0) if probs else np.zeros((0, 21)),
            np.concatenate(axes, axis=0) if axes else np.zeros((0, 2)))


def predict_champion(ckpt, rows, device: str, batch: int = 64):
    """Champion TorchScript -> (probs, axes) per frame. Same inference path as
    eval_checkpoint.score: stack detected from conv1, frames via train_bc
    .Session (clamped stack at each eval row's start)."""
    import torch
    from train_bc import Session
    from eval_checkpoint import _stack_of

    model = torch.jit.load(str(ckpt), map_location=device).eval()
    stack = _stack_of(model)
    probs, axes = [], []
    with torch.no_grad():
        for blk in rows:
            n = len(blk["files"])
            buttons = blk.get("buttons")
            axes_t = blk.get("axes")
            ds = Session(blk["files"],
                         (buttons if buttons is not None
                          else np.zeros((n, 21), np.float32)),
                         (axes_t if axes_t is not None
                          else np.zeros((n, 2), np.float32)),
                         np.zeros(n, dtype=np.int32), stack=stack)
            for i in range(0, n, batch):
                xs = torch.stack([ds[k][0] for k in range(i, min(i + batch, n))])
                logits, pa = model(xs.to(device))
                probs.append(torch.sigmoid(logits).cpu().numpy())
                axes.append(pa.cpu().numpy())
    return (np.concatenate(probs, axis=0) if probs else np.zeros((0, 21)),
            np.concatenate(axes, axis=0) if axes else np.zeros((0, 2)))


# --------------------------------------------------------------- eval input
def load_eval_rows(cfg, manifest: dict) -> tuple[list[dict], str]:
    """The rows both benchmarks are scored on. Priority: --split-spec file
    (a train_gru meta json) > first --gru sibling .json's eval_rows >
    manifest val sessions (--no-split-spec forces the last). Every returned
    row: {session_id, dir, cache, row_start, row_end}."""
    def _rows_from_meta(meta: dict):
        return [dict(r) for r in ((meta.get("split") or {}).get("eval_rows") or [])]

    spec_rows, source = [], "manifest"
    spec_path = getattr(cfg, "split_spec", None)
    if spec_path and not getattr(cfg, "no_split_spec", False):
        meta = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        spec_rows, source = _rows_from_meta(meta), "split_spec"
    elif not getattr(cfg, "no_split_spec", False):
        for g in cfg.gru or []:
            sibling = Path(g).with_suffix(".json")
            if sibling.exists():
                meta = json.loads(sibling.read_text(encoding="utf-8"))
                spec_rows = _rows_from_meta(meta)
                if spec_rows:
                    source = "split_spec"
                    break
    sel = tg.resolve_manifest_sessions(manifest)
    if not spec_rows:
        for s in sel["val"]:
            spec_rows.append({"session_id": s["id"], "dir": s["dir"],
                              "cache": None, "row_start": 0, "row_end": None})
    by_id = {s["id"]: s for s in sel["train"] + sel["val"]}
    cache_dir = cfg.cache_dir
    out = []
    for r in spec_rows:
        sid = r["session_id"]
        sess = by_id.get(sid)
        if sess is None and not r.get("dir"):
            raise ValueError(f"eval row references unknown session {sid!r}")
        d = Path(r.get("dir") or (sess or {}).get("dir") or "")
        cache = r.get("cache")
        if not cache:
            cache = str(fc.cache_out_path(d, sid,
                                          (sess or {}).get("label_source")
                                          or "HUMAN", cache_dir))
        out.append({"session_id": sid, "dir": str(d), "cache": str(cache),
                    "row_start": int(r.get("row_start") or 0),
                    "row_end": r.get("row_end"),
                    "label_source": (sess or {}).get("label_source") or "HUMAN",
                    "source_id": r.get("source_id")
                    or (sess or {}).get("source_id")})
    tg.guard_holdout(sel["holdout"], [r["session_id"] for r in out])
    return out, source


def load_eval_blocks(eval_rows, weights=None) -> list[dict]:
    """Slice the eval rows out of their caches -> eval blocks with truth
    labels, timestamps, absolute frame paths and the T-118 contract arrays
    (mask_b/mask_a/src) so metrics are masked, never zero-filled."""
    sw = weights if weights is not None else dc.load_source_weights(None)
    blocks = []
    for r in eval_rows:
        c = tg.load_cache(r["cache"])
        n = len(c["t"])
        s, e = r["row_start"], (r["row_end"] if r["row_end"] is not None else n)
        e = min(int(e), n)
        d = Path(r["dir"])
        ann = dc.session_label_arrays(
            c, d, ctx={"label_source": r.get("label_source"),
                       "source_id": r.get("source_id")}, weights=sw)
        blocks.append({"session_id": r["session_id"], "dir": r["dir"],
                       "cache": r["cache"], "row_start": s, "row_end": e,
                       "files": [str(d / f) for f in c["files"][s:e]],
                       "truth_b": c["labels_buttons"][s:e],
                       "truth_a": c["labels_axes"][s:e, :2],
                       "t": c["t"][s:e],
                       "mask_b": ann["mask_b"][s:e],
                       "mask_a": ann["mask_a"][s:e],
                       "src": ann["source"][s:e],
                       "_cache": c})
    return blocks


# ------------------------------------------------------------------ verdict
def offline_verdict(metrics: dict, champion: dict | None,
                    skill_drops: list[dict]) -> dict:
    """GPT item 10 thresholds -- documented gate, reports PASS/FAIL only."""
    failed = []
    if metrics["button_acc"] < THRESHOLDS["button_acc"]:
        failed.append("button_acc")
    if metrics["macro_f1"] < THRESHOLDS["macro_f1"]:
        failed.append("macro_f1")
    if metrics["stick_mae_controlled"] > THRESHOLDS["stick_mae_controlled"]:
        failed.append("stick_mae_controlled")
    if skill_drops:
        failed.append("skill_regression")
    return {"offline_gate": "FAIL" if failed else "PASS",
            "failed": failed, "thresholds": dict(THRESHOLDS),
            "note": ("offline gate only -- holdout + closed-loop + switch + "
                     "set-piece criteria still apply before any promotion")}


def _skill_metrics(blocks, tags_path, metrics_of) -> dict:
    """Per-skill metrics for every tag with >= MIN_SUPPORT covered eval rows.
    metrics_of(blocks) -> an evaluate_blocks-shaped dict; subsets are
    segment-clipped (rows outside the tag's time span are dropped)."""
    tags = []
    p = Path(tags_path)
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    tags.append(json.loads(line))
                except Exception:
                    continue
    per_tag = {}
    for tag in sorted({t.get("skill_tag") for t in tags if t.get("skill_tag")}):
        sub = []
        for blk in blocks:
            mask = np.zeros(len(blk["t"]), dtype=bool)
            for tr in tags:
                if tr.get("skill_tag") != tag or tr.get("session") != blk["session_id"]:
                    continue
                mask |= ((blk["t"] >= tr.get("t0", -1e18))
                         & (blk["t"] <= tr.get("t1", 1e18)))
            if mask.any():
                sub.append({k: (v[mask] if isinstance(v, np.ndarray)
                                and v.shape[0] == mask.shape[0] else v)
                            for k, v in blk.items()})
        n = sum(len(s["t"]) for s in sub)
        if n >= MIN_SUPPORT:
            per_tag[tag] = metrics_of(sub)
            per_tag[tag]["frames"] = n
    return per_tag


def run_bench(cfg) -> dict:
    import torch
    manifest = json.loads(Path(cfg.manifest).read_text(encoding="utf-8"))
    manifest_sha = fc.sha256_file(cfg.manifest)
    eval_rows, source = load_eval_rows(cfg, manifest)
    blocks = load_eval_blocks(eval_rows)
    for blk in blocks:
        blk["buttons"] = blk["truth_b"]
        blk["axes"] = blk["truth_a"]

    device = (cfg.device if cfg.device != "auto"
              else ("cuda" if torch.cuda.is_available() else "cpu"))

    report_results = {}
    inputs = {"manifest": str(cfg.manifest), "manifest_sha256": manifest_sha,
              "eval_source": source, "eval_rows": [
                  {k: blk[k] for k in ("session_id", "dir", "cache",
                                       "row_start", "row_end")}
                  for blk in blocks],
              "cache_sha256": {blk["session_id"]: fc.sha256_file(blk["cache"])
                               for blk in blocks},
              "champion": {"ckpt": str(cfg.champion),
                           "sha256": fc.sha256_file(cfg.champion)},
              "gru": [], "skill_tags": None,
              "thresholds": dict(THRESHOLDS),
              "metric_conventions": {
                  "macro_f1_min_support": MIN_SUPPORT,
                  "masked": True, "contract_version": dc.CONTRACT_VERSION,
                  "stick_eps": STICK_EPS, "event_gap_s": cfg.event_gap_s,
                  "window": cfg.window, "device": device}}

    m_of = lambda b: evaluate_blocks(
        b, window=cfg.window, stick_eps=cfg.stick_eps,
        event_gap_s=cfg.event_gap_s)

    # -- Benchmark A: champion (per-frame stack-N BC)
    print(f"[bench] champion {cfg.champion} on {len(blocks)} block(s)")
    c_probs, c_axes = predict_champion(cfg.champion, blocks, device,
                                       batch=cfg.batch)
    per_model_blocks = {"champion": []}
    off = 0
    for blk in blocks:
        n = len(blk["t"])
        per_model_blocks["champion"].append(
            {"probs": c_probs[off:off + n], "axes_pred": c_axes[off:off + n],
             "truth_b": blk["truth_b"], "truth_a": blk["truth_a"],
             "t": blk["t"], "session_id": blk["session_id"],
             "mask_b": blk["mask_b"], "mask_a": blk["mask_a"],
             "src": blk["src"]})
        off += n
    champ_metrics = evaluate_blocks(per_model_blocks["champion"],
                                    window=cfg.window, stick_eps=cfg.stick_eps,
                                    event_gap_s=cfg.event_gap_s)
    champ_metrics["per_source"] = per_source_metrics(
        per_model_blocks["champion"], m_of)
    champ_metrics["name"] = "champion"
    champ_metrics["ckpt"] = str(cfg.champion)
    champ_metrics["model"] = "per-frame ResNet-18 BC (stack-N)"
    report_results["champion"] = champ_metrics
    print(f"  champion button_acc={champ_metrics['button_acc']} "
          f"macro_f1={champ_metrics['macro_f1']} "
          f"stick_mae_ctrl={champ_metrics['stick_mae_controlled']}")

    # -- Benchmark B: each GRU checkpoint (one per seed)
    skill_tags_path = cfg.skill_tags
    champ_skill = None
    for g in cfg.gru:
        gpath = Path(g)
        meta = {}
        sib = gpath.with_suffix(".json")
        if sib.exists():
            try:
                meta = json.loads(sib.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        name = f"gru_seed{meta['seed']}" if meta.get("seed") is not None \
            else gpath.stem
        layout = meta.get("feature_layout") or cfg.features
        mats = [tg.feature_matrix(blk["_cache"], tg.resolve_layout(
            blk["_cache"], layout))[blk["row_start"]:blk["row_end"]]
                for blk in blocks]
        g_probs, g_axes = predict_gru(str(gpath), mats, device)
        gblocks = []
        off = 0
        for blk in blocks:
            n = len(blk["t"])
            gblocks.append({"probs": g_probs[off:off + n],
                            "axes_pred": g_axes[off:off + n],
                            "truth_b": blk["truth_b"], "truth_a": blk["truth_a"],
                            "t": blk["t"], "session_id": blk["session_id"],
                            "mask_b": blk["mask_b"], "mask_a": blk["mask_a"],
                            "src": blk["src"]})
            off += n
        gm = evaluate_blocks(gblocks, window=cfg.window,
                             stick_eps=cfg.stick_eps,
                             event_gap_s=cfg.event_gap_s)
        gm["per_source"] = per_source_metrics(gblocks, m_of)
        gm["name"] = name
        gm["ckpt"] = str(gpath)
        gm["model"] = "GRU-BC"
        gm["seed"] = meta.get("seed")
        gm["feature_layout"] = layout
        gm["window_trained"] = meta.get("window")
        if skill_tags_path:
            if champ_skill is None:
                champ_skill = _skill_metrics(per_model_blocks["champion"],
                                             skill_tags_path, m_of)
            g_skill = _skill_metrics(gblocks, skill_tags_path, m_of)
            gm["per_skill"] = g_skill
            drops = []
            for tag, m2 in g_skill.items():
                m1 = (champ_skill or {}).get(tag)
                if m1 and (m2["button_acc"] - m1["button_acc"]) \
                        < -THRESHOLDS["max_skill_drop"]:
                    drops.append({"skill": tag, "champion": m1["button_acc"],
                                  "candidate": m2["button_acc"],
                                  "delta": round(m2["button_acc"]
                                                 - m1["button_acc"], 4)})
            gm["skill_drops"] = drops
        else:
            gm["skill_drops"] = None
        gm["verdict"] = offline_verdict(gm, champ_metrics,
                                        gm["skill_drops"] or [])
        report_results[name] = gm
        inputs["gru"].append({"ckpt": str(gpath), "meta": str(sib),
                              "sha256": fc.sha256_file(gpath),
                              "seed": meta.get("seed")})
        print(f"  {name:<16s} button_acc={gm['button_acc']} "
              f"macro_f1={gm['macro_f1']} "
              f"stick_mae_ctrl={gm['stick_mae_controlled']} "
              f"gate={gm['verdict']['offline_gate']}")

    if skill_tags_path:
        report_results["champion"]["per_skill"] = champ_skill
        inputs["skill_tags"] = {"path": str(skill_tags_path),
                                "sha256": fc.sha256_file(skill_tags_path)}

    report = {"kind": "bench_report", "schema_version": 1,
              "created_by": "agent.compare_bench (T-110)",
              "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "inputs": inputs, "results": report_results,
              "notes": [
                  "identical eval rows/labels/metrics for both benchmarks",
                  "holdout sessions are never inputs (guard_holdout)",
                  "offline_gate is documentation, not promotion: the locked "
                  "holdout runs once after candidate selection, then "
                  "closed-loop / switch / set-piece gates apply"]}
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[bench] report -> {out}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m agent.compare_bench",
        description="Identical-protocol eval: champion per-frame BC vs GRU-BC.")
    ap.add_argument("--manifest", default=None,
                    help="frozen train manifest (default: newest under --root)")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--champion", required=True)
    ap.add_argument("--gru", nargs="+", required=True,
                    help="GRU checkpoint .pt(s), one per seed; sibling .json "
                         "meta supplies seed/layout/eval_rows")
    ap.add_argument("--split-spec", default=None,
                    help="train_gru meta .json whose split.eval_rows define "
                         "the eval rows (default: first --gru meta)")
    ap.add_argument("--no-split-spec", action="store_true",
                    help="ignore split specs; eval on manifest val sessions")
    ap.add_argument("--features", default="emb+radar",
                    help="GRU layout fallback when a meta lacks feature_layout")
    ap.add_argument("--skill-tags", default=None,
                    help="skill_tags.jsonl for per-skill metrics")
    ap.add_argument("--window", type=int, default=32,
                    help="window for sequence metrics")
    ap.add_argument("--stick-eps", type=float, default=STICK_EPS)
    ap.add_argument("--event-gap-s", type=float, default=EVENT_GAP_S)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="out/fc/bc/bench_report.json")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.manifest is None:
        mp = fc._latest_manifest(args.root)
        if mp is None:
            print("[abort] no manifest found (pass --manifest)")
            return 2
        args.manifest = str(mp)
    try:
        run_bench(args)
    except ValueError as exc:
        print(f"[abort] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
