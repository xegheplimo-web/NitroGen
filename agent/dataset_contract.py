"""Dataset/table contract for masked-loss training (job T-118).

Authority: docs/gpt_consult_padlab_fifa_20261102.md items 4/6/7/8/12.

One output-dimension contract shared by every label row the trainer or the
benchmark may consume, regardless of producer (T-109 human feature caches,
T-117 overlay_export episode rows, future handcam adapters):

    OUTPUT_DIMS = BUTTON_ACTION_TOKENS (21) + [lx, ly, lt, rt] = 25 dims

Per row t and output dim j the contract carries:

    observed_mask[t, j]  bool   -- dim j was actually observed on this frame.
                                  UNKNOWN is NEVER a label: an unobserved
                                  button is not "released", an unobserved
                                  stick axis is not "centered". Masked-off
                                  dims contribute nothing to loss/metrics.
    confidence[t, j]     float  -- optional label confidence, 1.0 by default
                                  when observed (0.0 when not).
    label[t, j]          float  -- the label value (buttons 0/1, lx/ly in
                                  [-1,1], lt/rt raw 0..255 or 0..1).
    source_id            str    -- canonical source identifier, resolved
                                  through the aliases table of
                                  agent/source_weights.yaml.
    label_source         str    -- producer vocabulary (HUMAN,
                                  overlay_observed, bot_observation, ...);
                                  row-level value wins over the session ctx.

Strict validation (ContractError, never silent):
  * observed_mask true on a dim with no real label evidence (button dim
    without a buttons/keys label stream or an observed extractor state;
    axis dim whose value is None / non-finite);
  * unknown dim names / wrong lengths in explicit observed_mask or
    confidence, unknown action tokens in buttons[];
  * duplicate `i` keys or a cache row without a matching label row on a
    NON-human source (for human sources the recorder observes everything,
    so a missing row safely defaults to fully-observed).

Exclusion (not an error -- the row simply contributes nothing):
  * label_source unresolvable -> excluded "missing_label_source";
  * source_id resolves to no entry in source_weights.yaml ->
    excluded "unlicensed_source:<id>", weight 0, mask all-false
    (GPT item 4: unlicensed sources never enter training).

DATA_GATE (draft, offline-only):
    python -m agent.dataset_contract --gate <dataset_dir> [--manifest m]
                                       [--profile overlay_profile.yaml]

Runs the pure pre-train checks (GPT item 12 hard blockers): contract parse,
timestamp monotonicity, stick range [-1,1], button-mapping coverage vs the
overlay profile, session-split leakage and provenance (source id + sha).
Prints one line per check + a final PASS/FAIL; exit code 0/2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

CONTRACT_VERSION = 1
N_BUTTONS = len(BUTTON_ACTION_TOKENS)               # 21
AXES_DIMS = ("lx", "ly", "lt", "rt")
OUTPUT_DIMS = list(BUTTON_ACTION_TOKENS) + list(AXES_DIMS)
N_DIMS = len(OUTPUT_DIMS)                           # 25
_DIM_INDEX = {d: k for k, d in enumerate(OUTPUT_DIMS)}

LABEL_FILES = ("episode.jsonl", "dataset.jsonl")
DEFAULT_WEIGHTS_PATH = REPO / "agent" / "source_weights.yaml"

# Extractor-side vocabulary (agent/overlay_extract/core.py BUTTONS/AXES,
# inlined so this module stays importable without cv2/av).
EXTRACTOR_BUTTONS = ("A", "B", "X", "Y", "LB", "RB", "LT", "RT",
                     "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
                     "L3", "R3", "BACK", "START", "GUIDE")
# extractor validity_mask field -> contract axis dim
EXTRACTOR_AXIS_DIM = {"left_stick_x": "lx", "left_stick_y": "ly",
                      "left_trigger": "lt", "right_trigger": "rt"}
EXTRACTOR_UNKNOWN = "UNKNOWN"
EXTRACTOR_IGNORE = "IGNORE"

DEFAULT_WEIGHTS = {
    "schema_version": 1,
    "default_source_weight": 0.0,
    "sources": {"human_demo": 1.0, "human_pilot": 1.0,
                "human_correction": 1.0, "overlay_observed": 0.8,
                "handcam_licensed": 0.3, "keyboard_mapped": 0.9},
    "aliases": {"HUMAN": "human_demo", "human": "human_demo",
                "human_demo": "human_demo", "human_pilot": "human_pilot",
                "human_correction": "human_correction",
                "overlay_observed": "overlay_observed",
                "observed_overlay": "overlay_observed",
                "handcam_licensed": "handcam_licensed",
                "keyboard_mapped": "keyboard_mapped",
                "synthetic_test": "synthetic_test"},
    "buttons": {t: 1.0 for t in BUTTON_ACTION_TOKENS},
    "axes": {"lx": 1.0, "ly": 1.0, "lt": 1.0, "rt": 1.0},
    "heads": {"button": 1.0, "stick": 0.5, "trigger": 0.25},
}

_STICK_TOL = 1e-3      # |lx|,|ly| may not exceed 1.0 + tol at the gate


class ContractError(ValueError):
    """Strict schema violation -- louder than exclusion, never silent."""


# --------------------------------------------------------------- weights
def load_source_weights(path=None) -> dict:
    """source_weights.yaml -> normalized dict; missing file falls back to
    DEFAULT_WEIGHTS so tests/tools never depend on repo layout. Values are
    validated (numeric weights, known dims, string aliases)."""
    out = json.loads(json.dumps(DEFAULT_WEIGHTS))     # deep copy
    p = Path(path) if path else DEFAULT_WEIGHTS_PATH
    if p.exists():
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ContractError(f"{p}: weights file must be a mapping")
        for key in ("sources", "aliases", "buttons", "axes"):
            sec = data.get(key)
            if sec is None:
                continue
            if not isinstance(sec, dict):
                raise ContractError(f"{p}: section {key!r} must be a mapping")
            if key == "aliases":
                out[key].update({str(k): str(v) for k, v in sec.items()})
            else:
                out[key].update({str(k): float(v) for k, v in sec.items()})
        if data.get("heads"):
            out["heads"].update({str(k): float(v)
                                 for k, v in data["heads"].items()})
        if data.get("default_source_weight") is not None:
            out["default_source_weight"] = float(
                data["default_source_weight"])
    bad = set(out["buttons"]) - set(BUTTON_ACTION_TOKENS)
    if bad:
        raise ContractError(f"button weights for unknown tokens: {sorted(bad)}")
    bad = set(out["axes"]) - set(AXES_DIMS)
    if bad:
        raise ContractError(f"axis weights for unknown dims: {sorted(bad)}")
    for tok in BUTTON_ACTION_TOKENS:                 # fill sparse tables
        out["buttons"].setdefault(tok, 1.0)
    for d in AXES_DIMS:
        out["axes"].setdefault(d, 1.0)
    for h in ("button", "stick", "trigger"):
        out["heads"].setdefault(h, DEFAULT_WEIGHTS["heads"][h])
    return out


def canonical_source_id(value, weights: dict) -> str | None:
    """label_source/source_id/legacy tag -> canonical source_id via aliases."""
    if value is None:
        return None
    v = str(value)
    return (weights.get("aliases") or {}).get(v, v)


def source_weight(value, weights: dict) -> float:
    """Resolved source weight; unlisted ids get default_source_weight (0.0
    = hard-excluded, GPT item 4)."""
    c = canonical_source_id(value, weights)
    if c is None:
        return float(weights.get("default_source_weight", 0.0))
    return float((weights.get("sources") or {}).get(
        c, weights.get("default_source_weight", 0.0)))


def _is_human_source(canonical: str | None) -> bool:
    """Recorder-direct sources observe every dim by hardware -- a missing
    label row can safely default to fully-observed."""
    return bool(canonical) and str(canonical).startswith("human")


# ------------------------------------------------------------- primitives
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite(v) -> bool:
    return _num(v) and bool(np.isfinite(float(v)))


def _idx(v) -> int | None:
    """Row-index coercion for `i` keys -- accepts python and numpy ints."""
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)) and np.isfinite(float(v)):
        return int(v)
    return None


def _load_label_rows(d: Path):
    """Same discovery order as feature_cache._load_label_rows."""
    for name in LABEL_FILES:
        p = Path(d) / name
        if p.exists():
            rows = [json.loads(l) for l in
                    p.read_text(encoding="utf-8", errors="replace")
                    .splitlines() if l.strip()]
            return name, rows, p
    return None, [], None


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _buttons_vec(tokens) -> np.ndarray:
    b = np.zeros(N_BUTTONS, dtype=np.float32)
    for tok in tokens or []:
        tok = str(tok)
        if tok not in _DIM_INDEX or _DIM_INDEX[tok] >= N_BUTTONS:
            raise ContractError(f"unknown action token {tok!r}")
        b[_DIM_INDEX[tok]] = 1.0
    return b


def _label_tokens(row: dict) -> tuple[list, float, float, float, float]:
    """(tokens, lx, ly, lt, rt) -- the feature_cache._label_tokens parse:
    buttons[] when no keys held; keys mapped through build_bc_dataset
    otherwise."""
    held = set(row.get("keys") or [])
    if isinstance(row.get("buttons"), list) and not held:
        return (list(row.get("buttons") or []),
                row.get("lx"), row.get("ly"), row.get("lt"), row.get("rt"))
    if held:
        from agent import build_bc_dataset as bcd
        tokens, arrows = bcd._key_entries(held)
        lx, ly = bcd._axes_from_arrows(arrows)
        return (sorted(tokens), lx, ly, row.get("lt"), row.get("rt"))
    return ([], row.get("lx"), row.get("ly"), row.get("lt"), row.get("rt"))


def _axis_values(row: dict) -> list:
    """[lx, ly, lt, rt] raw label values (None when absent)."""
    toks, lx, ly, lt, rt = _label_tokens(row)
    return [lx, ly, lt, rt]


def _explicit_vec(v, what: str) -> dict:
    """observed_mask/confidence given as {dim: val} dict or a 25-list."""
    if v is None:
        return {}
    if isinstance(v, dict):
        bad = set(v) - set(OUTPUT_DIMS)
        if bad:
            raise ContractError(
                f"{what} names outside OUTPUT_DIMS: {sorted(bad)}")
        return dict(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = list(v)
        if len(arr) != N_DIMS:
            raise ContractError(
                f"{what} list must have {N_DIMS} entries, got {len(arr)}")
        return {d: arr[k] for k, d in enumerate(OUTPUT_DIMS)}
    raise ContractError(f"{what} must be a dim dict or a {N_DIMS}-list")


def _evidence_mode(row: dict) -> bool:
    """True when the row carries observability evidence fields (overlay /
    T-117 style); then dims with no evidence are UNOBSERVED, never
    fabricated. Plain human rows (no evidence fields) trust their label
    stream -- the recorder sees everything."""
    return any(k in row for k in ("validity_mask", "token_valid",
                                  "button_states", "observed_mask"))


# ------------------------------------------------------------ contract row
def contract_row(row: dict, *, ctx: dict | None = None,
                 weights: dict | None = None) -> dict:
    """One dataset/episode row -> per-dim contract annotation.

    Returns {mask (25,) bool, conf (25,) f32, label_b (21,) f32,
    label_a (4,) f32, source_id, label_source, source_weight, excluded}.
    ctx carries session-level defaults: label_source, source_id, button_map.
    """
    ctx = ctx or {}
    weights = weights or DEFAULT_WEIGHTS
    mask = np.zeros(N_DIMS, dtype=np.bool_)
    conf = np.zeros(N_DIMS, dtype=np.float32)
    out = {"mask": mask, "conf": conf,
           "label_b": np.zeros(N_BUTTONS, dtype=np.float32),
           "label_a": np.zeros(4, dtype=np.float32),
           "source_id": None, "label_source": None,
           "source_weight": 0.0, "excluded": None}

    label_source = row.get("label_source") or ctx.get("label_source")
    if not label_source:
        out["excluded"] = "missing_label_source"
        return out
    raw_src = (row.get("source_id") or ctx.get("source_id") or label_source)
    sid = canonical_source_id(raw_src, weights)
    w = source_weight(raw_src, weights)
    out.update(source_id=sid, label_source=str(label_source),
               source_weight=w)
    if w <= 0.0:
        out["excluded"] = f"unlicensed_source:{raw_src}"
        return out

    button_map = ctx.get("button_map") or {}
    evidence = _evidence_mode(row)
    toks, lx, ly, lt, rt = _label_tokens(row)
    axes_vals = [lx, ly, lt, rt]
    out["label_b"] = _buttons_vec(toks)
    for k, v in enumerate(axes_vals):
        out["label_a"][k] = float(v) if _finite(v) else 0.0

    exp_mask = _explicit_vec(row.get("observed_mask"), "observed_mask")
    exp_conf = _explicit_vec(row.get("confidence"), "confidence")
    token_valid = row.get("token_valid") or {}
    validity = row.get("validity_mask") or {}
    states = row.get("button_states") or {}
    has_btn_stream = (isinstance(row.get("buttons"), list)
                      or isinstance(row.get("keys"), list))

    # ---- per-dim observed_mask ----
    for j, tok in enumerate(BUTTON_ACTION_TOKENS):
        if tok in exp_mask:
            mask[j] = bool(exp_mask[tok])
            continue
        if not evidence:
            mask[j] = True                   # human rows: fully observed
            continue
        if tok in token_valid:
            mask[j] = bool(token_valid[tok])
            continue
        contributors = [b for b, t in button_map.items() if t == tok]
        mask[j] = (any(bool(validity.get(b)) for b in contributors)
                   if contributors else False)
    for k, dim in enumerate(AXES_DIMS):
        j = N_BUTTONS + k
        if dim in exp_mask:
            mask[j] = bool(exp_mask[dim])
            continue
        if not evidence:
            mask[j] = _finite(axes_vals[k])
            continue
        fld = [f for f, d in EXTRACTOR_AXIS_DIM.items() if d == dim]
        mask[j] = (bool(validity.get(fld[0])) if fld else False)

    # ---- strict validation of masked-in dims ----
    strict_btns = evidence or bool(exp_mask)
    for j, tok in enumerate(BUTTON_ACTION_TOKENS):
        if not mask[j] or not strict_btns:
            continue
        if has_btn_stream:
            continue
        contributors = [b for b, t in button_map.items() if t == tok]
        if any(states.get(b) not in (None, EXTRACTOR_UNKNOWN)
               for b in contributors):
            continue
        raise ContractError(
            f"observed_mask true on {tok} but no label evidence "
            "(UNKNOWN is not a label)")
    for k, dim in enumerate(AXES_DIMS):
        j = N_BUTTONS + k
        if mask[j] and not _finite(axes_vals[k]):
            raise ContractError(
                f"observed_mask true on {dim} but label is "
                f"{axes_vals[k]!r} (not a finite number)")

    # ---- per-dim confidence (default 1.0 when observed) ----
    fconf = row.get("field_confidence") or {}
    for j, tok in enumerate(BUTTON_ACTION_TOKENS):
        if not mask[j]:
            conf[j] = float(exp_conf[tok]) if tok in exp_conf else 0.0
            continue
        if tok in exp_conf:
            conf[j] = float(exp_conf[tok])
            continue
        vals = [float(fconf[b]) for b, t in button_map.items()
                if t == tok and _num(fconf.get(b))]
        conf[j] = max(vals) if vals else 1.0
    for k, dim in enumerate(AXES_DIMS):
        j = N_BUTTONS + k
        if not mask[j]:
            conf[j] = float(exp_conf[dim]) if dim in exp_conf else 0.0
            continue
        if dim in exp_conf:
            conf[j] = float(exp_conf[dim])
            continue
        fld = [f for f, d in EXTRACTOR_AXIS_DIM.items() if d == dim]
        conf[j] = (float(fconf[fld[0]]) if fld and _num(fconf.get(fld[0]))
                   else 1.0)
    return out


# --------------------------------------------------------- session arrays
def session_label_arrays(cache: dict, session_dir=None, *,
                         ctx: dict | None = None,
                         weights: dict | None = None) -> dict:
    """Per-cache-row contract arrays for one session.

    Precedence: (1) observed_mask/confidence/source_id arrays already inside
    the cache npz; (2) the session's label rows aligned to cache rows via
    the `i` key; (3) human-source default = fully observed, conf 1.0.
    Labels themselves always come from the cache -- this layer only answers
    'was dim j observed, at what confidence, under which source weight'.

    Returns {mask_b (N,21), conf_b, mask_a (N,4), conf_a, w_src (N,),
    source (N,) str, excluded (N,) bool, stats}.
    """
    ctx = ctx or {}
    weights = weights or DEFAULT_WEIGHTS
    n = len(cache["t"])
    cache_i = cache.get("i")
    if cache_i is None:
        cache_i = np.arange(n)
    mask25 = np.zeros((n, N_DIMS), dtype=np.bool_)
    conf25 = np.zeros((n, N_DIMS), dtype=np.float32)
    source = np.full(n, "", dtype="<U48")
    w_src = np.zeros(n, dtype=np.float32)
    excluded = np.zeros(n, dtype=np.bool_)
    stats = {"rows": n, "defaulted": 0, "excluded": 0, "label_rows": 0,
             "mode": None, "by_source": {}}

    meta = cache.get("meta") or {}
    ctx_ls = ctx.get("label_source") or meta.get("label_source")
    ctx_raw = ctx.get("source_id") or ctx_ls
    ctx_sid = canonical_source_id(ctx_raw, weights)
    ctx_w = source_weight(ctx_raw, weights)

    def _finish(mode):
        stats["mode"] = mode
        stats["excluded"] = int(excluded.sum())
        obs_b = mask25[:, :N_BUTTONS]
        obs_a = mask25[:, N_BUTTONS:]
        stats["observed_button_frac"] = round(
            float(obs_b.sum()) / max(1, obs_b.size), 4)
        stats["observed_axis_frac"] = round(
            float(obs_a.sum()) / max(1, obs_a.size), 4)
        return {"mask_b": mask25[:, :N_BUTTONS].copy(),
                "conf_b": conf25[:, :N_BUTTONS].copy(),
                "mask_a": mask25[:, N_BUTTONS:].copy(),
                "conf_a": conf25[:, N_BUTTONS:].copy(),
                "w_src": w_src, "source": source,
                "excluded": excluded, "stats": stats}

    # Whole session hard-excluded: never touch row parsing.
    if ctx_ls is not None and ctx_w <= 0.0:
        source[:] = str(ctx_sid or ctx_raw)
        excluded[:] = True
        stats["by_source"][str(ctx_sid or ctx_raw)] = n
        return _finish("excluded_source")

    def _default_observed():
        """Synthesized row for human sources: the recorder observes every
        dim by hardware, so a missing label row means fully-observed."""
        return {"mask": np.ones(N_DIMS, dtype=np.bool_),
                "conf": np.ones(N_DIMS, dtype=np.float32),
                "label_b": np.zeros(N_BUTTONS, dtype=np.float32),
                "label_a": np.zeros(4, dtype=np.float32),
                "source_id": ctx_sid, "label_source": ctx_ls,
                "source_weight": ctx_w, "excluded": None}

    def _record(k, res):
        if res["excluded"]:
            excluded[k] = True
            source[k] = str(res["source_id"] or res["excluded"])
            return
        mask25[k] = res["mask"]
        conf25[k] = res["conf"]
        w_src[k] = res["source_weight"]
        source[k] = str(res["source_id"])
        stats["by_source"][str(res["source_id"])] = \
            stats["by_source"].get(str(res["source_id"]), 0) + 1

    if "observed_mask" in cache or "source_id" in cache:
        if "observed_mask" in cache:
            om = np.asarray(cache["observed_mask"])
            if om.shape != (n, N_DIMS):
                raise ContractError(
                    f"cache observed_mask shape {om.shape} != {(n, N_DIMS)}")
        else:
            om = np.ones((n, N_DIMS), dtype=np.bool_)
        cf = cache.get("confidence")
        cf = (np.asarray(cf, dtype=np.float32) if cf is not None
              else np.where(om, 1.0, 0.0).astype(np.float32))
        if cf.shape != (n, N_DIMS):
            raise ContractError(
                f"cache confidence shape {cf.shape} != {(n, N_DIMS)}")
        srcs = cache.get("source_id")
        for k in range(n):
            raw = (str(srcs[k]) if srcs is not None else ctx_raw)
            sid = canonical_source_id(raw, weights)
            w = source_weight(raw, weights)
            if w <= 0.0:
                excluded[k] = True
                source[k] = str(sid or raw)
                continue
            mask25[k] = om[k].astype(bool)
            conf25[k] = cf[k]
            w_src[k] = w
            source[k] = str(sid or raw)
            stats["by_source"][str(sid or raw)] = \
                stats["by_source"].get(str(sid or raw), 0) + 1
        return _finish("npz")

    rows = []
    if session_dir is not None:
        _ln, rows, _lp = _load_label_rows(Path(session_dir))
    stats["label_rows"] = len(rows)
    if rows:
        by_i = {}
        for k, r in enumerate(rows):
            key = _idx(r.get("i"))
            key = k if key is None else key
            if key in by_i:
                raise ContractError(f"duplicate label-row i={key}")
            by_i[key] = r
        row_ctx = dict(ctx)
        row_ctx["label_source"] = ctx_ls
        for k in range(n):
            key = _idx(cache_i[k])
            key = k if key is None else key
            row = by_i.get(key)
            if row is None:
                if not _is_human_source(ctx_sid):
                    raise ContractError(
                        f"cache row {k} (i={key}) has no label row and "
                        f"source {ctx_sid!r} is not human-observed")
                stats["defaulted"] += 1
                res = _default_observed()
            else:
                res = contract_row(row, ctx=row_ctx, weights=weights)
            _record(k, res)
        return _finish("labels")

    if ctx_ls is None:
        excluded[:] = True
        source[:] = "missing_label_source"
        stats["by_source"]["missing_label_source"] = n
        return _finish("default")
    if not _is_human_source(ctx_sid):
        raise ContractError(
            f"no label rows for non-human source {ctx_sid!r} "
            "-- refusing to fabricate observation")
    for k in range(n):
        _record(k, _default_observed())
    return _finish("default")


# -------------------------------------------------------------- DATA_GATE
def _session_dirs(dataset_dir: Path) -> list[Path]:
    """dataset_dir itself if it holds a label file, else any child/grandchild
    dir that does."""
    if any((dataset_dir / f).exists() for f in LABEL_FILES):
        return [dataset_dir]
    out = []
    for pat in ("*", "*/*"):
        for p in sorted(dataset_dir.glob(pat)):
            if p.is_dir() and any((p / f).exists() for f in LABEL_FILES):
                out.append(p)
    return out


def _load_profile(profile) -> dict | None:
    """-> {"button_map": {extractor: token|UNKNOWN|IGNORE}} or None."""
    if profile is None:
        return None
    if isinstance(profile, dict):
        bm = profile.get("button_map") or {}
        return {"button_map": {b: str(bm.get(b, EXTRACTOR_UNKNOWN))
                               for b in EXTRACTOR_BUTTONS}}
    p = Path(profile)
    if not p.exists():
        return None
    import yaml
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    bm = data.get("button_map") or {}
    return {"button_map": {b: str(bm.get(b, EXTRACTOR_UNKNOWN))
                           for b in EXTRACTOR_BUTTONS}}


def _row_t(row: dict) -> float | None:
    if _num(row.get("t")):
        return float(row["t"])
    if _num(row.get("timestamp_ms")):
        return float(row["timestamp_ms"]) / 1000.0
    return None


def _check(status, name, session=None, reason=""):
    c = {"name": name, "status": status}
    if session:
        c["session"] = session
    if reason:
        c["reason"] = reason
    return c


def run_gate(dataset_dir, *, profile=None, manifest=None,
             weights: dict | None = None) -> dict:
    """Offline DATA_GATE over a dataset dir of session dirs.

    Checks (GPT item 12 hard blockers): contract parse (incl. excluded
    rows), timestamp monotonicity, stick range [-1,1], button-mapping
    coverage vs overlay_profile.yaml (overlay sessions only), provenance
    (source id + sha) and session-split leakage (manifest only).
    """
    dataset_dir = Path(dataset_dir)
    weights = weights or DEFAULT_WEIGHTS
    checks = []
    if not dataset_dir.is_dir():
        return {"gate": "FAIL", "dataset_dir": str(dataset_dir),
                "sessions": 0,
                "checks": [_check("FAIL", "dataset_dir",
                                  reason=f"not a directory: {dataset_dir}")]}

    manifest_path = None
    if manifest:
        manifest_path = Path(manifest)
    else:
        for cand in (dataset_dir / "manifest.json",
                     dataset_dir / "train_manifest.json"):
            if cand.exists():
                manifest_path = cand
                break
        else:
            found = sorted(dataset_dir.glob("train_manifest_*.json"))
            manifest_path = found[-1] if found else None
    manifest_doc = None
    if manifest_path and manifest_path.exists():
        try:
            manifest_doc = json.loads(
                manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            checks.append(_check("FAIL", "manifest",
                                 reason=f"unreadable: {exc}"))

    if profile is None and (dataset_dir / "overlay_profile.yaml").exists():
        profile = dataset_dir / "overlay_profile.yaml"
    prof = _load_profile(profile)

    m_sessions = {}
    if manifest_doc:
        for s in manifest_doc.get("sessions") or []:
            m_sessions[str(s.get("id"))] = s
            d = s.get("dir")
            if d:
                m_sessions.setdefault(Path(d).name, s)

    sessions = _session_dirs(dataset_dir)
    if not sessions:
        checks.append(_check("FAIL", "sessions",
                             reason="no session dirs with a label file"))

    # When a manifest is given it defines the dataset: only sessions it
    # references are gated; stray dirs are flagged, never silently gated nor
    # silently ignored. Every train/val session must be present under the dir.
    if m_sessions:
        keep, skipped = [], []
        for d in sessions:
            (keep if d.name in m_sessions else skipped).append(d)
        sessions = keep
        if skipped:
            checks.append(_check(
                "SKIP", "scope",
                reason=f"{len(skipped)} dir(s) outside manifest: "
                       + ", ".join(sorted(x.name for x in skipped)[:6])))
        split = manifest_doc.get("split") or {}
        need = sorted(set(split.get("train_sessions") or [])
                      | set(split.get("val_sessions") or []))
        have = {str(s.get("id")) for d in sessions
                for s in [m_sessions.get(d.name)] if s}
        missing = [x for x in need if x not in have]
        if missing:
            checks.append(_check(
                "FAIL", "manifest_coverage",
                reason=f"train/val session(s) missing from gate dir: "
                       f"{missing}"))

    for d in sessions:
        sid = d.name
        name, rows, lpath = _load_label_rows(d)
        mctx = m_sessions.get(sid) or {}
        ctx = {"label_source": mctx.get("label_source"),
               "source_id": mctx.get("source_id"),
               "button_map": (prof or {}).get("button_map")}

        # -- contract parse: every row must validate; exclusions reported --
        n_excl = 0
        err = None
        for r in rows:
            try:
                res = contract_row(r, ctx=ctx, weights=weights)
                if res["excluded"]:
                    n_excl += 1
            except ContractError as exc:
                err = f"row i={r.get('i')}: {exc}"
                break
        if err:
            checks.append(_check("FAIL", "contract", sid, err))
        elif n_excl:
            checks.append(_check("FAIL", "contract", sid,
                                 f"{n_excl}/{len(rows)} rows excluded"))
        else:
            checks.append(_check("PASS", "contract", sid,
                                 f"{len(rows)} rows"))

        # -- timestamp monotonic (strictly increasing within a session) --
        ts = [_row_t(r) for r in rows]
        bad = [k for k in range(1, len(ts))
               if ts[k] is None or ts[k - 1] is None or ts[k] <= ts[k - 1]]
        if bad:
            k = bad[0]
            checks.append(_check(
                "FAIL", "timestamp_monotonic", sid,
                f"{sid} row {k}: t {ts[k]} <= {ts[k - 1]}"))
        else:
            checks.append(_check("PASS", "timestamp_monotonic", sid,
                                 f"{len(ts)} rows strictly increasing"))

        # -- stick range + sign conventions --
        viol = []
        ly_pos = ly_neg = 0
        for r in rows:
            for fld in ("lx", "ly"):
                v = r.get(fld)
                if _finite(v):
                    if abs(float(v)) > 1.0 + _STICK_TOL:
                        viol.append(f"{fld}={v}@i{r.get('i')}")
                    elif fld == "ly":
                        ly_pos += float(v) > _STICK_TOL
                        ly_neg += float(v) < -_STICK_TOL
            for fld in ("lt", "rt"):
                v = r.get(fld)
                if _finite(v) and not (0.0 - _STICK_TOL <= float(v) <= 255.0):
                    viol.append(f"{fld}={v}@i{r.get('i')}")
            st = r.get("sticks") or {}
            for side in ("left", "right"):
                for comp in ("x", "y"):
                    v = ((st.get(side) or {}).get(comp))
                    if _finite(v) and abs(float(v)) > 1.0 + _STICK_TOL:
                        viol.append(f"{side}_stick_{comp}={v}@i{r.get('i')}")
        if viol:
            checks.append(_check("FAIL", "stick_range", sid,
                                 f"out of range: {viol[0]} "
                                 f"({len(viol)} violations)"))
        else:
            checks.append(_check("PASS", "stick_range", sid,
                                 f"in range (ly {ly_pos}+/{ly_neg}-)"))

        # -- button-mapping coverage (overlay sessions only) --
        is_overlay = any(
            any(k in r for k in ("button_states", "validity_mask",
                                 "token_valid"))
            or str(r.get("label_source") or "").startswith("overlay")
            or str(mctx.get("label_source") or "").startswith("overlay")
            for r in rows)
        if not is_overlay:
            checks.append(_check("SKIP", "button_mapping", sid,
                                 "not overlay-typed"))
        elif prof is None:
            checks.append(_check("FAIL", "button_mapping", sid,
                                 "overlay rows but no button_map profile"))
        else:
            bm = prof["button_map"]
            unmapped = []
            for r in rows:
                states = r.get("button_states") or {}
                held = set(r.get("held") or [])
                for b in EXTRACTOR_BUTTONS:
                    pressed = states.get(b) == "PRESSED" or b in held
                    observed = bool((r.get("validity_mask") or {}).get(b))
                    if pressed and observed and \
                            bm.get(b) in (EXTRACTOR_UNKNOWN, None):
                        unmapped.append(f"{b}@i{r.get('i')}")
            coverage = sum(1 for b in EXTRACTOR_BUTTONS
                           if bm.get(b) not in (EXTRACTOR_UNKNOWN,
                                                EXTRACTOR_IGNORE, None))
            if unmapped:
                checks.append(_check(
                    "FAIL", "button_mapping", sid,
                    f"observed press on unmapped button "
                    f"{unmapped[0]} ({len(unmapped)} rows)"))
            else:
                checks.append(_check(
                    "PASS", "button_mapping", sid,
                    f"{coverage}/{len(EXTRACTOR_BUTTONS)} extractor "
                    "buttons mapped"))

        # -- provenance: source id + sha of the source artifact --
        src_id = (mctx.get("source_id") or mctx.get("label_source")
                  or next((r.get("source_id") or r.get("label_source")
                           for r in rows if
                           r.get("source_id") or r.get("label_source")),
                          None))
        sha = (_sha256_file(lpath) if lpath else None) or next(
            (r.get(k) for r in rows for k in
             ("video_sha256", "source_sha256", "profile_sha256")
             if r.get(k)), None)
        if not src_id:
            checks.append(_check("FAIL", "provenance", sid,
                                 "no source_id/label_source anywhere"))
        elif not sha:
            checks.append(_check("FAIL", "provenance", sid,
                                 "no sha of the source artifact"))
        else:
            checks.append(_check("PASS", "provenance", sid,
                                 f"source={src_id} sha={str(sha)[:12]}"))

    # -- leakage: manifest split lists must be pairwise disjoint --
    if manifest_doc is None:
        checks.append(_check("SKIP", "leakage", reason="no manifest"))
    else:
        split = manifest_doc.get("split") or {}
        tr = set(split.get("train_sessions") or [])
        va = set(split.get("val_sessions") or [])
        ho = set(split.get("holdout_sessions") or [])
        overlap = sorted((tr & va) | (tr & ho) | (va & ho))
        dirs = [s.get("dir") for s in (manifest_doc.get("sessions") or [])
                if s.get("dir")]
        dup_dir = len(dirs) != len(set(dirs))
        reasons = []
        if overlap:
            reasons.append(f"session(s) in multiple splits: {overlap}")
        if dup_dir:
            reasons.append("two sessions share one dir")
        if reasons:
            checks.append(_check("FAIL", "leakage",
                                 reason="; ".join(reasons)))
        else:
            checks.append(_check("PASS", "leakage",
                                 reason=f"train={len(tr)} val={len(va)} "
                                        f"holdout={len(ho)} disjoint"))

    gate = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    return {"gate": gate, "kind": "data_gate", "schema_version": 1,
            "dataset_dir": str(dataset_dir),
            "manifest": str(manifest_path) if manifest_path else None,
            "sessions": len(sessions), "checks": checks,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m agent.dataset_contract",
        description="T-118 dataset contract: observed_mask/confidence/"
                    "source-weight schema + offline DATA_GATE.")
    ap.add_argument("--gate", default=None, metavar="DATASET_DIR",
                    help="run the offline data gate over a dataset dir")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--profile", default=None,
                    help="overlay_profile.yaml for the mapping check")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write the gate report to this path")
    args = ap.parse_args(argv)
    if not args.gate:
        ap.print_help()
        return 2
    rep = run_gate(args.gate, profile=args.profile, manifest=args.manifest)
    for c in rep["checks"]:
        line = f"[{c['status']:<4s}] {c['name']:<22s}"
        if c.get("session"):
            line += f" {c['session']:<32s}"
        if c.get("reason"):
            line += f" -- {c['reason']}"
        print(line)
    print(f"[gate] {rep['gate']} sessions={rep['sessions']} "
          f"checks={len(rep['checks'])}")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        print(f"[gate] report -> {p}")
    return 0 if rep["gate"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
