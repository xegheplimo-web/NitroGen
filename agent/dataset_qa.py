"""Dataset QA + frozen train manifest for the GRU-BC data layer (job T-109, GPT
consult docs/gpt_consult_training_20261101.md P0 top-1).

This card builds the data layer T-110 (GRU-BC train) consumes -- no training here.

What it does, read-only on every source dir:

  1. DISCOVERY -- reuses agent/auto_train.py's session resolution verbatim
     (read_ledger + human_train_sessions, imported): the D-018 VALID human set is
     the set of ledger rows with state==VALID and episode_type human_demo, or
     human_correction carrying "train" in usable_for. Decision taken in-card:
     reuse-by-IMPORT (not re-implementation) so the definition can never drift.

  2. PER-SESSION QA -- the G1-style checks of agent/round_evaluator.py (T-107)
     are CALLED, not re-implemented:
       * dirs carrying episode.jsonl (bot rounds, takeover sessions) get the full
         evaluate_round() G1 verdict verbatim;
       * human record dirs (dataset.jsonl, no episode.jsonl) get the SAME checks
         run through the evaluator's own helpers on the dataset rows:
         _load_jsonl / _monotonic_regressions / _clock_offset /
         _find_stdout_logs / TRACKER_RECORD_KEYS and the shared thresholds
         MONO_EPS_S / SAME_CLOCK_WARN_S / GAP_WARN_S. The schema check mirrors
         _schema_bad's missing:/type: convention against the human record
         contract ({t,file} + keys|buttons) -- the T-107 EPISODE_REQUIRED table
         cannot apply because recorder rows carry keys[]/file instead of
         gate/lat_ms.
     Checks: schema fields, monotonic timestamps (same clock on aux files),
     frame gaps, radar sample coverage, pad ownership (>1 VX360 owner = FAIL),
     record completeness vs the T-106 tracker contract (a row carrying SOME
     tracker keys must carry ALL ten).

  3. LABEL SOURCE -- each session is classified HUMAN | human_correction |
     bot_observation and the tag is never merged: label_source travels with the
     session row, the manifest entry and the feature cache metadata.

  4. SPLIT + LEAKAGE -- session-level split ONLY (D-46(e)); frame-random splits
     are rejected outright. Convention (documented in agent_report.md):
     holdout = sessions locked in out/fc/bc/holdout.json (the
     auto_train/replay_buffer mechanism); val = the newest VALID human
     session(s) not in holdout; train = the rest. Leakage checks: no session id
     in two splits, no two ledger ids sharing one source dir, and no identical
     frame bytes (per-frame sha256) across split boundaries.

  5. MANIFEST -- data/manifests/train_manifest_<date>.json: train/val/holdout
     session lists, sha256 of every record source file + a merkle root over all
     frame files, counts (frames/episodes/duration), created_by, created_at,
     feature_schema_hash, encoder_hash (when an encoder reference resolves),
     normalizer_version.

    python -m agent.dataset_qa                          # qa + manifest
    python -m agent.dataset_qa --json out.json          # also dump report
    python -m agent.dataset_qa --root E:/NitroGen-main  # audit another checkout
    python -m agent.dataset_qa --no-manifest            # qa only, write nothing

Pure stdlib on purpose (numpy/cv2/torch never needed): same contract as
agent/round_evaluator.py -- importable and testable without the game stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

# --- discovery: the auto_train resolution, imported READ-ONLY (decision logged
# --- in the module docstring + agent_report.md). auto_train imports
# --- bot_ui._scan_external at module load; bot_ui is import-safe.
try:
    from agent.auto_train import read_ledger, human_train_sessions
except Exception:  # pragma: no cover - flat/standalone import
    try:
        from auto_train import read_ledger, human_train_sessions
    except Exception:
        read_ledger = human_train_sessions = None

# --- QA primitives: the T-107 evaluator, imported as the single implementation
# --- of the G1 checks (evaluate_round) and of every shared helper/threshold.
try:
    from agent import round_evaluator as re_eval
except Exception:  # pragma: no cover
    try:
        import round_evaluator as re_eval
    except Exception:
        re_eval = None

SCHEMA_VERSION = 1
NORMALIZER_VERSION = "raw_v1"   # cache stores raw features; T-110 normalizes
                                # with train-split statistics (GPT spec §4).

OUT = REPO / "out" / "fc"
LEDGER = OUT / "ledger.jsonl"
HOLDOUT_LOCK = OUT / "bc" / "holdout.json"
MANIFEST_DIR = REPO / "data" / "manifests"

# label_source vocabulary -- the three sources are never merged anywhere.
LABEL_HUMAN = "HUMAN"
LABEL_CORRECTION = "human_correction"
LABEL_BOT = "bot_observation"
LABEL_UNKNOWN = "unknown"
EPISODE_TYPE_TO_LABEL = {"human_demo": LABEL_HUMAN,
                         "human_correction": LABEL_CORRECTION,
                         "bot_eval": LABEL_BOT}

# Human record contract (record_fc.py / record_pad.py / record_takeover.py):
# every row needs a timestamp + the frame file it describes + a label stream.
# keys[] (keyboard names / VK codes) and buttons[] (action tokens) are the two
# historical label spellings; at least one must be a list on every row.
DATASET_REQUIRED = {"t": "num", "file": "str"}
DATASET_LABEL_KEYS = ("keys", "buttons")

# Record files a manifest fingerprints individually. Frames are committed via
# merkle root (per-frame sha256 feeds the leakage check; the manifest stays a
# readable fingerprint instead of a 10k-entry dump).
RECORD_FILES = ("dataset.jsonl", "episode.jsonl", "keys.jsonl", "probs.jsonl",
                "radar.jsonl", "records.jsonl", "trials.jsonl", "tracker.jsonl",
                "dc_log.jsonl", "meta.json", "verdict.json", "summary.json",
                "score.json", "score_events.json")

SPLIT_METHOD = "session"        # the only method this toolchain will ever emit


# --------------------------------------------------------------- primitives
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _merkle_root(hex_hashes: list[str]) -> str | None:
    """Deterministic root over sorted per-frame sha256s (pairwise fold)."""
    if not hex_hashes:
        return None
    level = sorted(hex_hashes)
    while len(level) > 1:
        nxt = []
        for k in range(0, len(level), 2):
            pair = level[k:k + 2]
            nxt.append(hashlib.sha256("".join(pair).encode()).hexdigest())
        level = nxt
    return level[0]


def label_source_of(episode_type: str | None, dir_name: str = "") -> str:
    """HUMAN | human_correction | bot_observation -- never merged downstream."""
    src = EPISODE_TYPE_TO_LABEL.get(str(episode_type or ""))
    if src:
        return src
    if dir_name.startswith("bot_round"):
        return LABEL_BOT
    return LABEL_UNKNOWN


def _dataset_schema_bad(row: dict) -> list[str]:
    """missing:/type: errors vs the human record contract (mirrors T-107
    _schema_bad conventions for the dataset.jsonl schema)."""
    errs = []
    for k, kind in DATASET_REQUIRED.items():
        if k not in row:
            errs.append(f"missing:{k}")
            continue
        v = row[k]
        ok = _num(v) if kind == "num" else isinstance(v, str)
        if not ok:
            errs.append(f"type:{k}")
    if not any(isinstance(row.get(k), list) for k in DATASET_LABEL_KEYS):
        errs.append("missing:keys|buttons")
    return errs


# ------------------------------------------------------------------ loading
def _label_file(d: Path) -> Path | None:
    """The per-frame label stream: dataset.jsonl (human) or episode.jsonl (bot)."""
    for name in ("dataset.jsonl", "episode.jsonl"):
        p = d / name
        if p.exists():
            return p
    return None


def _frame_hashes(d: Path) -> dict:
    """sha256 of every frame file under <d>/frames (sorted). Missing dir -> empty."""
    fdir = d / "frames"
    out: dict[str, str] = {}
    if not fdir.is_dir():
        return out
    for p in sorted(fdir.iterdir()):
        if p.is_file():
            h = sha256_file(p)
            if h:
                out[p.name] = h
    return out


def _source_hashes(d: Path) -> dict:
    return {name: h for name in RECORD_FILES
            if (h := sha256_file(d / name)) is not None}


def _tracker_completeness(rows: list[dict], src: str = "dataset") -> dict:
    """T-106 contract, reused: a row carrying SOME tracker keys must carry ALL
    ten (same conditional rule as round_evaluator's record_completeness check)."""
    trk = re_eval.TRACKER_RECORD_KEYS if re_eval else ()
    bearing, incomplete, ex = 0, 0, []
    for r in rows:
        if not any(k in r for k in trk):
            continue
        bearing += 1
        missing = [k for k in trk if k not in r]
        if missing:
            incomplete += 1
            if len(ex) < 5:
                ex.append({"src": src, "i": r.get("i"), "missing": missing})
    return {"ok": incomplete == 0, "tracker_records": bearing,
            "incomplete": incomplete, "examples": ex,
            "contract": list(trk)}


def _pad_owners(d: Path, meta: dict | None) -> dict:
    """T-107 pad-lifecycle rule: >1 VX360 owner over the run's evidence = FAIL.
    Human keyboard sessions legitimately report 0 owners."""
    banners = 0
    logs = re_eval._find_stdout_logs(d) if re_eval else []
    for lp in logs:
        try:
            banners += lp.read_text(encoding="utf-8", errors="replace") \
                .count("[pad] policy=")
        except OSError:
            pass
    meta_pad = bool((meta or {}).get("pad"))
    owners = banners if banners else (1 if meta_pad else 0)
    return {"ok": owners <= 1, "owners": owners, "flagged": owners > 1,
            "evidence": ([f"{len(logs)} stdout log(s), {banners} [pad] policy= banner(s)"]
                         + (["meta.json pad field"] if meta_pad else [])
                         + ([] if (banners or meta_pad) else
                            ["no pad-owner evidence found"]))}


# ------------------------------------------------------------------ QA core
def qa_dataset_dir(d, ledger_row: dict | None = None) -> dict:
    """QA one record dir. Returns a JSON-serialisable verdict dict:

      verdict  PASS | FAIL | NOT_EVALUABLE
      checks   the per-check dicts (schema, timestamps, frame_gaps,
               pad_lifecycle, record_completeness, radar_coverage, frames)
      t107_g1  evaluate_round() verbatim when episode.jsonl exists (full reuse)

    A dir is FAIL when any check fails; NOT_EVALUABLE only when there is no
    label stream at all (nothing to judge)."""
    d = Path(d)
    rep = {"dir": str(d), "name": d.name,
           "episode_type": (ledger_row or {}).get("episode_type"),
           "label_source": label_source_of((ledger_row or {}).get("episode_type"),
                                           d.name),
           "state": (ledger_row or {}).get("state"),
           "verdict": None, "reasons": [], "checks": {}}
    if not d.is_dir():
        rep.update(verdict="NOT_EVALUABLE", reasons=["dir missing"])
        return rep

    meta = None
    mp = d / "meta.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            meta = None
    rep["checks"]["pad_lifecycle"] = _pad_owners(d, meta)
    if rep["checks"]["pad_lifecycle"]["flagged"]:
        rep["reasons"].append(
            f"pad lifecycle: {rep['checks']['pad_lifecycle']['owners']} VX360 owners (>1)")

    # T-107 G1 verbatim whenever the episode stream exists (bot rounds,
    # takeover sessions). Full reuse -- no re-implementation.
    if re_eval is not None and (d / "episode.jsonl").exists():
        rep["t107_g1"] = re_eval.evaluate_round(d)
        g1 = rep["t107_g1"].get("g1") or {}
        if g1.get("verdict") == "FAIL":
            rep["reasons"] += [f"t107_g1: {r}" for r in g1.get("reasons") or []]

    lf = _label_file(d)
    if lf is None:
        rep["verdict"] = ("FAIL" if rep["reasons"] else "NOT_EVALUABLE")
        rep["reasons"].append("missing dataset.jsonl/episode.jsonl")
        return rep
    rep["label_file"] = lf.name

    rows, bad = (re_eval._load_jsonl(lf) if re_eval else ([], 0))
    is_dataset = lf.name == "dataset.jsonl"

    # --- schema: T-107 EPISODE_REQUIRED applies to episode.jsonl rows; the
    # --- human dataset contract applies to dataset.jsonl rows (same
    # --- missing:/type: reporting convention).
    bad_rows, err_samples = 0, []
    for r in rows:
        errs = (_dataset_schema_bad(r) if is_dataset
                else (re_eval._schema_bad(r) if re_eval else []))
        if errs:
            bad_rows += 1
            if len(err_samples) < 5:
                err_samples.append({"i": r.get("i"), "errors": errs})
    rep["checks"]["schema"] = {"ok": bad_rows == 0 and bad == 0,
                               "contract": lf.name, "rows": len(rows),
                               "bad_rows": bad_rows, "unparseable_lines": bad,
                               "errors": err_samples}
    if bad_rows or bad:
        rep["reasons"].append(f"{lf.name} schema: {bad_rows} bad rows + "
                              f"{bad} unparseable lines")

    # --- timestamps monotonic, same clock (reused helpers + thresholds)
    regs = len(re_eval._monotonic_regressions(rows)) if re_eval else 0
    clock_offsets = {}
    ep_by_i = {r["i"]: r for r in rows if _num(r.get("i")) and _num(r.get("t"))}
    clock_mismatch = False
    for aux in ("keys.jsonl", "probs.jsonl", "radar.jsonl"):
        aux_rows, aux_bad = (re_eval._load_jsonl(d / aux) if re_eval else ([], 0))
        if not aux_rows:
            continue
        regs += len(re_eval._monotonic_regressions(aux_rows)) + aux_bad
        off = re_eval._clock_offset(ep_by_i, aux_rows)
        clock_offsets[aux] = off
        if off["median_offset_s"] is not None and \
                off["median_offset_s"] > re_eval.SAME_CLOCK_WARN_S:
            clock_mismatch = True
    rep["checks"]["timestamps"] = {
        "ok": regs == 0 and not clock_mismatch, "regressions": regs,
        "same_clock": not clock_mismatch, "clock_offsets": clock_offsets}
    if regs:
        rep["reasons"].append(f"timestamp regressions: {regs}")
    if clock_mismatch:
        rep["reasons"].append("aux file on a different clock")

    # --- frame gaps (shared GAP_WARN_S threshold; reported, not failed -- the
    # --- runner deliberately pauses on focus loss) + frame-index completeness
    # --- (missing i values = holes in the evidence -> FAIL).
    ts = [float(r["t"]) for r in rows if _num(r.get("t"))]
    dts = [b - a for a, b in zip(ts, ts[1:])]
    gaps = [dt for dt in dts if dt > (re_eval.GAP_WARN_S if re_eval else 1.0)]
    iseq = []
    for idx, r in enumerate(rows):
        v = r.get("i")
        iseq.append(int(v) if _num(v) else idx)
    uniq = len(set(iseq))
    missing_i = max(0, (max(iseq) - min(iseq) + 1 - uniq)) if iseq else 0
    dup_i = len(iseq) - uniq
    rep["checks"]["frame_gaps"] = {
        "ok": missing_i == 0 and dup_i == 0, "rows": len(rows),
        "dt_median_s": re_eval._pct(dts, 50) if re_eval else None,
        "dt_max_s": round(max(dts), 4) if dts else 0.0,
        "gaps_over_warn": len(gaps),
        "warn_s": re_eval.GAP_WARN_S if re_eval else 1.0,
        "missing_i": missing_i, "duplicate_i": dup_i}
    if missing_i:
        rep["reasons"].append(f"frame index gaps: {missing_i} missing i values")
    if dup_i:
        rep["reasons"].append(f"frame index duplicates: {dup_i}")

    # --- radar sample coverage: radar.jsonl rows matched on i (T-107 rule);
    # --- without the log, the frames themselves are the radar source so
    # --- coverage is NOT_MEASURED and frame presence is checked instead.
    radar_rows, _ = (re_eval._load_jsonl(d / "radar.jsonl") if re_eval else ([], 0))
    radar_by_i = {r["i"] for r in radar_rows if _num(r.get("i"))}
    matched = sum(1 for r in rows if r.get("i") in radar_by_i)
    if not radar_rows:
        cov = {"status": "NOT_MEASURED",
               "reason": "no radar.jsonl (features extract from frames/)"}
    elif not matched:
        cov = {"status": "NOT_MEASURED",
               "reason": "radar.jsonl present but no rows align to label i"}
    else:
        cov = {"status": "MEASURED", "value": round(matched / len(rows), 4)}
    rep["checks"]["radar_coverage"] = {"coverage": cov, "radar_rows": len(radar_rows)}

    # --- frames present on disk for every label row
    fdir = d / "frames"
    missing_files, checked = 0, 0
    for r in rows:
        fn = r.get("file")
        if not isinstance(fn, str):
            fn = f"frames/{int(r['i']):06d}.jpg" if _num(r.get("i")) else None
        if fn is None:
            continue
        checked += 1
        rel = fn if fn.startswith("frames") else f"frames/{Path(fn).name}"
        if not (d / rel).exists() and not (d / fn).exists():
            missing_files += 1
    rep["checks"]["frames"] = {"ok": missing_files == 0, "checked": checked,
                               "missing": missing_files,
                               "frames_dir": fdir.is_dir()}
    if missing_files:
        rep["reasons"].append(f"frames: {missing_files} label rows without a JPEG")

    # --- T-106 record completeness (conditional contract, reused)
    rep["checks"]["record_completeness"] = _tracker_completeness(rows, lf.stem)
    if not rep["checks"]["record_completeness"]["ok"]:
        rep["reasons"].append(
            f"tracker contract: {rep['checks']['record_completeness']['incomplete']}"
            " incomplete records")

    rep["frames"] = len(rows)
    rep["duration_s"] = round(ts[-1] - ts[0], 2) if len(ts) > 1 else 0.0
    rep["verdict"] = "FAIL" if rep["reasons"] else "PASS"
    return rep


# ---------------------------------------------------------------- discovery
def discover_human_sessions(ledger_path=LEDGER) -> list[dict]:
    """The D-018 VALID human set, exactly as auto_train resolves it."""
    if read_ledger is None or human_train_sessions is None:
        return []
    return human_train_sessions(read_ledger(Path(ledger_path)))


def load_holdout_lock(path=HOLDOUT_LOCK) -> list[str]:
    """replay_buffer's session-level holdout lock -- read-only, never written."""
    p = Path(path)
    if p.exists():
        try:
            return list(json.loads(p.read_text(encoding="utf-8")).get("sessions") or [])
        except Exception:
            return []
    return []


def assign_splits(sessions: list[dict], holdout_lock: list[str],
                  val_count: int = 1) -> dict:
    """Session-level split (never frame-random):

      holdout = sessions named in out/fc/bc/holdout.json (auto_train /
                replay_buffer convention -- untouched for train AND early stop)
      val     = the newest `val_count` VALID sessions not in holdout
                (by ledger `checked` timestamp)
      train   = every remaining discovered session
    """
    by_id = {s["id"]: s for s in sessions}
    holdout = [i for i in holdout_lock if i in by_id]
    missing_lock = [i for i in holdout_lock if i not in by_id]
    pool = sorted((s for s in sessions if s["id"] not in holdout),
                  key=lambda s: s.get("checked") or "", reverse=True)
    val = [s["id"] for s in pool[:max(0, val_count)]]
    train = [s["id"] for s in pool[max(0, val_count):]]
    warnings = []
    if missing_lock:
        warnings.append(f"holdout lock names undiscovered sessions: {missing_lock}")
    if not train:
        warnings.append("train_sessions is empty after val/holdout exclusion")
    return {"method": SPLIT_METHOD, "train_sessions": train,
            "val_sessions": val, "holdout_sessions": holdout,
            "warnings": warnings,
            "rule": ("holdout=out/fc/bc/holdout.json lock; "
                     "val=newest VALID human session(s) not in holdout; "
                     "train=remaining VALID human sessions")}


def check_split_spec(spec: dict) -> list[str]:
    """Frame-random splits are prohibited. Returns a list of violations."""
    violations = []
    method = spec.get("method")
    if method != SPLIT_METHOD:
        violations.append(
            f"split method {method!r} prohibited: splits must be session-level "
            "(frame-random leaks near-duplicate frames across train/val)")
    splits = [spec.get("train_sessions") or [], spec.get("val_sessions") or [],
              spec.get("holdout_sessions") or []]
    seen: dict[str, int] = {}
    for ids in splits:
        for sid in ids:
            seen[sid] = seen.get(sid, 0) + 1
    dup = sorted(k for k, v in seen.items() if v > 1)
    if dup:
        violations.append(f"session(s) in more than one split: {dup}")
    return violations


def leakage_report(sessions: list[dict], splits: dict,
                   frame_hashes: dict[str, dict[str, str]]) -> dict:
    """Cross-split leakage: shared dirs, shared session ids, identical frame
    bytes (per-frame sha256 intersection) between train and val/holdout."""
    findings = []
    dir_seen: dict[str, str] = {}
    for s in sessions:
        dd = str(Path(s.get("dir") or ""))
        prev_dirs = [d for d, sid in dir_seen.items() if sid == s["id"]]
        if dd in dir_seen or prev_dirs:
            findings.append({"kind": "shared_dir",
                             "sessions": sorted({dir_seen.get(dd) or s["id"],
                                                 s["id"]}),
                             "dir": dd,
                             "also_seen_as": prev_dirs})
        dir_seen[dd] = s["id"]
    findings += [{"kind": "split_spec", "detail": v}
                 for v in check_split_spec(splits)]

    split_of = {}
    for name, key in (("train", "train_sessions"), ("val", "val_sessions"),
                      ("holdout", "holdout_sessions")):
        for sid in splits.get(key) or []:
            split_of[sid] = name
    dup_frames = []
    ids = list(split_of)
    for a_i in range(len(ids)):
        for b_i in range(a_i + 1, len(ids)):
            a, b = ids[a_i], ids[b_i]
            if split_of[a] == split_of[b]:
                continue
            ha, hb = frame_hashes.get(a) or {}, frame_hashes.get(b) or {}
            shared = sorted(set(ha.values()) & set(hb.values()))
            if shared:
                dup_frames.append({"sessions": [a, b], "splits": [split_of[a], split_of[b]],
                                   "duplicate_frames": len(shared),
                                   "sample": shared[:5]})
    findings += [{"kind": "duplicate_frames", **x} for x in dup_frames]
    return {"verdict": "FAIL" if findings else "PASS", "findings": findings}


# ------------------------------------------------------------------ manifest
def build_manifest(sessions: list[dict], qa: dict[str, dict], splits: dict,
                   source_hashes: dict, frame_info: dict, leakage: dict, *,
                   root, feature_schema_hash: str | None, encoder_hash: str | None,
                   now: str | None = None) -> dict:
    """Deterministic manifest: same inputs -> identical bytes (created_at is
    injectable for the stability test)."""
    split_of = {}
    for name, key in (("train", "train_sessions"), ("val", "val_sessions"),
                      ("holdout", "holdout_sessions")):
        for sid in splits.get(key) or []:
            split_of[sid] = name

    entries = []
    for s in sorted(sessions, key=lambda x: x["id"]):
        sid = s["id"]
        q = qa.get(sid) or {}
        entries.append({
            "id": sid, "dir": s.get("dir"), "state": s.get("state"),
            "episode_type": s.get("episode_type"),
            "label_source": q.get("label_source") or
            label_source_of(s.get("episode_type"), sid),
            "split": split_of.get(sid),
            "frames": q.get("frames") or (s.get("actions") or {}).get("frames"),
            "episodes": 1,   # one continuous recording = one episode (no
                             # in-session episode boundaries are recorded)
            "duration_s": q.get("duration_s"),
            "usable_for": s.get("usable_for") or [],
            "checked": s.get("checked"),
            "sources": source_hashes.get(sid) or {},
            "frames_files": frame_info.get(sid) or {},
            "qa": {"verdict": q.get("verdict"), "reasons": q.get("reasons") or []}})

    def _counts(key):
        rows = [e for e in entries
                if e["split"] == key.removesuffix("_sessions")]
        return {"sessions": len(rows), "episodes": sum(e["episodes"] for e in rows),
                "frames": sum(e["frames"] or 0 for e in rows),
                "duration_s": round(sum(e["duration_s"] or 0 for e in rows), 2)}

    return {
        "schema_version": SCHEMA_VERSION, "kind": "train_manifest",
        "created_by": "agent.dataset_qa (T-109)",
        "created_at": now or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "feature_schema_hash": feature_schema_hash,
        "encoder_hash": encoder_hash,
        "normalizer_version": NORMALIZER_VERSION,
        "split": {**splits,
                  "counts": {"train": _counts("train_sessions"),
                             "val": _counts("val_sessions"),
                             "holdout": _counts("holdout_sessions")}},
        "sessions": entries,
        "leakage": leakage,
        "notes": [
            "split is session-level only; frame-random splits are prohibited (D-46e)",
            "holdout sessions are never consumed for train or early stopping",
            "bot_observation caches live separately and are never BC labels (D-44)",
            "frames_files.merkle_sha256 commits to every frame's sha256 "
            "(per-frame hashes feed the leakage check; kept out of the manifest "
            "to stay a readable fingerprint)"]}


# -------------------------------------------------------------------- audit
def audit(root=REPO, ledger_path=None, holdout_path=None, val_count: int = 1,
          hash_frames: bool = True) -> dict:
    """Full pass: discovery -> per-session QA -> split -> leakage -> report."""
    root = Path(root)
    ledger_path = Path(ledger_path) if ledger_path else root / "out" / "fc" / "ledger.jsonl"
    holdout_path = Path(holdout_path) if holdout_path else \
        root / "out" / "fc" / "bc" / "holdout.json"
    sessions = discover_human_sessions(ledger_path)
    qa, sources, f_info, f_hash = {}, {}, {}, {}
    for s in sessions:
        d = Path(s["dir"])
        q = qa_dataset_dir(d, s)
        qa[s["id"]] = q
        sources[s["id"]] = _source_hashes(d)
        fh = _frame_hashes(d) if hash_frames else {}
        f_hash[s["id"]] = fh
        f_info[s["id"]] = {"dir": "frames", "count": len(fh),
                           "label_rows": q.get("frames") or 0,
                           "missing": max(0, (q.get("checks") or {})
                                          .get("frames", {}).get("missing", 0)),
                           "merkle_sha256": _merkle_root(list(fh.values()))}
    lock = load_holdout_lock(holdout_path)
    splits = assign_splits(sessions, lock, val_count=val_count)
    leakage = leakage_report(sessions, splits, f_hash)
    return {"schema_version": SCHEMA_VERSION, "kind": "dataset_qa",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "root": str(root), "ledger": str(ledger_path),
            "holdout_lock": str(holdout_path), "holdout_lock_sessions": lock,
            "sessions_discovered": len(sessions),
            "sessions": [{"id": s["id"], "dir": s["dir"],
                          "episode_type": s.get("episode_type"),
                          "state": s.get("state"),
                          "checked": s.get("checked"),
                          "usable_for": s.get("usable_for") or [],
                          "frames": (s.get("actions") or {}).get("frames")}
                         for s in sessions],
            "qa": qa, "sources": sources, "frames_files": f_info,
            "split": splits, "leakage": leakage}


def _feature_hashes(root) -> tuple[str | None, str | None]:
    """feature_schema_hash + encoder_hash via agent.feature_cache (lazy import
    keeps this module stdlib-pure; failure -> (None, None), never fatal)."""
    try:
        from agent import feature_cache as fc
    except Exception:
        try:
            import feature_cache as fc
        except Exception:
            return None, None
    try:
        enc = fc.resolve_encoder(root)
        enc_hash = fc.sha256_file(enc) if enc else None
        return fc.feature_schema_hash(fc.encoder_dim(enc) if enc else None), enc_hash
    except Exception:
        return None, None


def _print_report(rep: dict) -> None:
    print(f"== dataset_qa v{rep['schema_version']}: root={rep['root']}")
    print(f"ledger={rep['ledger']}  holdout_lock={rep['holdout_lock_sessions']}")
    print(f"discovered {rep['sessions_discovered']} VALID human session(s):")
    for s in rep["sessions"]:
        q = rep["qa"].get(s["id"]) or {}
        mark = {"PASS": "PASS", "FAIL": "FAIL"}.get(q.get("verdict"), "N/E ")
        print(f"  [{mark}] {s['id']:<32s} {s['episode_type'] or '?':<17s} "
              f"{q.get('label_source') or '?':<17s} {s.get('frames')}f "
              f"{q.get('duration_s')}s")
        for rsn in q.get("reasons") or []:
            print(f"        ! {rsn}")
    sp = rep["split"]
    print(f"split ({sp['method']}): train={sp['train_sessions']} "
          f"val={sp['val_sessions']} holdout={sp['holdout_sessions']}")
    for w in sp.get("warnings") or []:
        print(f"  warn: {w}")
    lk = rep["leakage"]
    print(f"leakage: {lk['verdict']} ({len(lk['findings'])} finding(s))")
    for f in lk["findings"]:
        print(f"  ! {f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m agent.dataset_qa",
        description="Human dataset QA + frozen session-level train manifest "
                    "(read-only on all source dirs).")
    ap.add_argument("--root", default=str(REPO),
                    help="repo root holding out/fc (default: this checkout)")
    ap.add_argument("--ledger", default=None, help="ledger.jsonl override")
    ap.add_argument("--holdout-lock", default=None, help="holdout.json override")
    ap.add_argument("--val-count", type=int, default=1,
                    help="newest VALID non-holdout sessions assigned to val")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write the full QA report JSON here")
    ap.add_argument("--manifest-out", default=None,
                    help="manifest path (default <root>/data/manifests/"
                         "train_manifest_<date>.json)")
    ap.add_argument("--no-manifest", action="store_true",
                    help="qa only -- do not write a manifest")
    ap.add_argument("--no-hash-frames", action="store_true",
                    help="skip per-frame sha256 (fast dry pass; disables "
                         "duplicate-frame leakage detection)")
    args = ap.parse_args(argv)

    root = Path(args.root)
    rep = audit(root, args.ledger, args.holdout_lock, args.val_count,
                hash_frames=not args.no_hash_frames)
    _print_report(rep)

    manifest_path = None
    if not args.no_manifest:
        fsh, eh = _feature_hashes(root)
        manifest = build_manifest(
            [s for s in rep["sessions"]], rep["qa"], rep["split"],
            rep["sources"], rep["frames_files"], rep["leakage"],
            root=root, feature_schema_hash=fsh, encoder_hash=eh)
        manifest_path = Path(args.manifest_out) if args.manifest_out else \
            root / "data" / "manifests" / \
            f"train_manifest_{time.strftime('%Y%m%d')}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2,
                                            ensure_ascii=False) + "\n",
                                 encoding="utf-8")
        rep["manifest_path"] = str(manifest_path)
        print(f"manifest: {manifest_path}")
        print(f"  feature_schema_hash={fsh} encoder_hash={eh} "
              f"normalizer={manifest['normalizer_version']}")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        print(f"report: {p}")

    fails = [s for s in rep["sessions"]
         if (rep["qa"].get(s["id"]) or {}).get("verdict") == "FAIL"]
    return 1 if fails or rep["leakage"]["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
