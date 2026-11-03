"""Deterministic per-session feature cache for the GRU-BC data layer (job T-109).

For each train/val session in the frozen manifest this extracts, per label row:

  * radar features -- the same radar state construction the live loop uses:
    agent/radar.py extract() on the saved 256x256 frame (the exact pixels the
    policy saw), with a shared BallPicker for temporal pitch-mark rejection
    (D-33; the picker choice is pinned inside feature_schema_hash so a change
    invalidates every cache);
  * encoder embeddings -- when an encoder reference resolves (--encoder or the
    champion pointer out/fc/bc/champion.json): the TorchScript ResNet-18
    backbone's 512-d output on the SAME stacked input play_bc_pad/train_bc feed
    the net (stack=3 RGB frames clamped at session start);
  * labels -- the session's own action targets (21-button vector + lx/ly/lt/rt),
    parsed exactly like agent/build_bc_dataset.py parses them for training.

Output: one .npz per session carrying arrays + a `_meta` JSON record with
session_id, timestamp, feature_schema_hash, encoder_hash, normalizer_version,
source_sha256 and label_source. A cache is only reused when ALL of those hashes
match -- any encoder or preprocessing change mints a new hash and the stale
cache is rebuilt, never silently trusted.

Temporal delta blocks (T-124): --delta-lags 1,2,4,8 appends per-lag arrays
`emb_delta<k>` = emb[t]-emb[t-k] and `radar_delta<k>` = radar[t]-radar[t-k]
(zero at segment starts and across >delta_max_gap_s timestamp breaks -- a
delta never spans a pause). The lag list participates in
feature_schema_hash, so a delta cache is never silently reused as a static
one nor vice versa. With the flag off the cache is byte-identical to the
pre-T-124 layout.

Placement (D-44: bot self-play is never a BC label):
  * human sessions -> <session>/feature_cache.npz            (or <out>/human/)
  * bot rounds     -> <round>/feature_cache.bot_observation.npz (or <out>/bot/)
    Bot rounds (out/fc/bot_round_*) are cacheable for error/uncertainty
    analysis only; their label_source tag and separate path keep them out of
    the BC training set forever.

    python -m agent.feature_cache                     # train+val from newest manifest
    python -m agent.feature_cache --out out/fc/feature_cache
    python -m agent.feature_cache --manifest data/manifests/train_manifest_20261102.json
    python -m agent.feature_cache --bot-rounds out/fc/bot_round_v4_r1 ...
    python -m agent.feature_cache --sessions out/fc/dataset/session1 --encoder none

Module top stays stdlib-pure (numpy/cv2/torch load lazily inside the build
path) so metadata/invalidation logic is testable without the game stack.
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

SCHEMA_VERSION = 1
NORMALIZER_VERSION = "raw_v1"           # shared with dataset_qa.NORMALIZER_VERSION
STACK = 3                               # train_bc/play_bc_pad frame-stack convention
EMB_DIM = 512                           # ResNet-18 backbone output (verified policy_s3)
LABEL_BOT = "bot_observation"
MANIFEST_GLOB = "train_manifest_*.json"
DEFAULT_DELTA_LAGS = (1, 2, 4, 8)       # verified lags (kbd delta probe, T-124)
DELTA_MAX_GAP_S = 1.0                   # a delta never spans a >1s timestamp break

# --- radar feature layout (v1). Every value derives deterministically from one
# --- radar.extract() result (+ the previous processed frame for velocities).
# --- Positions are radar-fraction coords, distances clamped to [0, 1.5],
# --- velocities clamped to [-2, 2] frac/s. Absent entities emit their neutral
# --- defaults so every row has the full width.
MAX_DIST = 1.5
MAX_VEL = 2.0
N_RADAR_MAX = 45                        # radar.N_MAX
RADAR_FEATURE_NAMES = [
    "ok", "n_norm", "n_own_norm", "n_opp_norm", "n_marker_norm",
    "ball_present", "ball_x", "ball_y", "ball_area_norm",
    "marker_present", "marker_x", "marker_y", "marker_ball_dist",
    "own_cx", "own_cy", "opp_cx", "opp_cy",
    "own_spread_x", "opp_spread_x",
    "nearest_own_ball_dist", "nearest_opp_ball_dist",
    "ball_vx", "ball_vy", "marker_vx", "marker_vy",
    "dt_norm",
]
RADAR_DIM = len(RADAR_FEATURE_NAMES)

NEUTRAL_XY = (0.5, 0.5)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _centroid(blobs: list) -> tuple[float, float]:
    if not blobs:
        return NEUTRAL_XY
    return (sum(float(b["x"]) for b in blobs) / len(blobs),
            sum(float(b["y"]) for b in blobs) / len(blobs))


def _spread_x(blobs: list) -> float:
    if len(blobs) < 2:
        return 0.0
    xs = [float(b["x"]) for b in blobs]
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def _nearest_marker(blobs: list, ball: dict | None) -> dict | None:
    """Marker convention shared with defense_controller: the '+' nearest the
    ball is the controlled-player cursor."""
    markers = [b for b in blobs if b.get("cls") == "marker"]
    if not markers:
        return None
    if ball is None:
        return markers[0]
    bx, by = float(ball["x"]), float(ball["y"])
    return min(markers, key=lambda m: (float(m["x"]) - bx) ** 2
               + (float(m["y"]) - by) ** 2)


def _min_dist(blobs: list, x: float, y: float) -> float:
    if not blobs:
        return MAX_DIST
    import math
    return _clamp(min(math.hypot(float(b["x"]) - x, float(b["y"]) - y)
                      for b in blobs), 0.0, MAX_DIST)


def radar_state_to_vec(res: dict | None, prev: dict | None = None,
                       dt: float | None = None) -> list[float]:
    """One radar.extract() result (+ previous frame's pick state) -> the fixed
    RADAR_FEATURE_NAMES vector. Pure python, no numpy needed."""
    res = res or {}
    ok = bool(res.get("ok"))
    blobs = res.get("blobs") or []
    own = [b for b in blobs if b.get("cls") == "own"]
    opp = [b for b in blobs if b.get("cls") == "opp"]
    markers = [b for b in blobs if b.get("cls") == "marker"]
    ball = res.get("ball") if ok else None
    marker = _nearest_marker(blobs, ball) if ok else None

    bx, by = ((float(ball["x"]), float(ball["y"])) if ball else NEUTRAL_XY)
    mx, my = ((float(marker["x"]), float(marker["y"]))
              if marker else NEUTRAL_XY)
    import math
    mbd = _clamp(math.hypot(mx - bx, my - by), 0.0, MAX_DIST) \
        if (marker and ball) else MAX_DIST
    ocx, ocy = _centroid(own)
    pcx, pcy = _centroid(opp)

    # velocities from the previous PROCESSED frame's ball/marker pick
    ball_vx = ball_vy = marker_vx = marker_vy = 0.0
    eff_dt = dt if _num(dt) and dt and dt > 0 else None
    if prev is not None and eff_dt is not None:
        pball, pmark = prev.get("ball"), prev.get("marker")
        if ball and pball:
            ball_vx = _clamp((bx - pball[0]) / eff_dt, -MAX_VEL, MAX_VEL)
            ball_vy = _clamp((by - pball[1]) / eff_dt, -MAX_VEL, MAX_VEL)
        if marker and pmark:
            marker_vx = _clamp((mx - pmark[0]) / eff_dt, -MAX_VEL, MAX_VEL)
            marker_vy = _clamp((my - pmark[1]) / eff_dt, -MAX_VEL, MAX_VEL)

    return [
        1.0 if ok else 0.0,
        _clamp(len(blobs) / N_RADAR_MAX, 0.0, 1.0),
        _clamp(len(own) / 11.0, 0.0, 1.0),
        _clamp(len(opp) / 11.0, 0.0, 1.0),
        _clamp(len(markers) / 2.0, 0.0, 1.0),
        1.0 if ball else 0.0, bx, by,
        _clamp(float(ball["area"]) / 160.0, 0.0, 1.0) if ball else 0.0,
        1.0 if marker else 0.0, mx, my, mbd,
        ocx, ocy, pcx, pcy, _spread_x(own), _spread_x(opp),
        _min_dist(own, bx, by) if ball else MAX_DIST,
        _min_dist(opp, bx, by) if ball else MAX_DIST,
        ball_vx, ball_vy, marker_vx, marker_vy,
        _clamp((eff_dt or 0.0) / 0.2, 0.0, 1.0),
    ]


def _pick_state(res: dict | None, prev_vec_state: dict) -> dict:
    """Track ball/marker positions across processed frames for the velocity
    channels (independent of ok=False rows -- a lost frame freezes the track)."""
    res = res or {}
    blobs = res.get("blobs") or []
    ball = res.get("ball") if res.get("ok") else None
    marker = _nearest_marker(blobs, ball) if res.get("ok") else None
    return {"ball": (float(ball["x"]), float(ball["y"])) if ball
            else prev_vec_state.get("ball"),
            "marker": (float(marker["x"]), float(marker["y"])) if marker
            else prev_vec_state.get("marker")}


# ------------------------------------------------------------ schema / hash
def feature_schema_dict(encoder_dim: int | None = EMB_DIM,
                        picker: str = "ballpicker",
                        delta_lags: tuple = (),
                        delta_max_gap_s: float = DELTA_MAX_GAP_S) -> dict:
    """The frozen description of what a cache contains. Any change here mints
    a new feature_schema_hash -> every old cache is stale. Delta keys are
    only present when lags are built, so a no-delta schema (and its hash)
    stays identical to the pre-T-124 schema."""
    d = {"schema_version": SCHEMA_VERSION,
         "radar_feature_names": RADAR_FEATURE_NAMES,
         "radar_dim": RADAR_DIM,
         "picker": picker,
         "stack": STACK,
         "preprocess": "squash-256x256-rgb/255",
         "encoder": ({"kind": "torchscript-backbone", "dim": encoder_dim}
                     if encoder_dim else None)}
    if delta_lags:
        d["delta_lags"] = [int(k) for k in sorted(delta_lags)]
        d["delta_max_gap_s"] = delta_max_gap_s
    return d


def feature_schema_hash(encoder_dim: int | None = EMB_DIM,
                        picker: str = "ballpicker",
                        delta_lags: tuple = (),
                        delta_max_gap_s: float = DELTA_MAX_GAP_S) -> str:
    d = feature_schema_dict(encoder_dim, picker, delta_lags, delta_max_gap_s)
    blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def parse_delta_lags(s) -> tuple:
    """'1,2,4,8' (or a list) -> sorted unique positive-int lag tuple.
    None/''/'none'/'off' -> () = delta blocks disabled."""
    if s is None:
        return ()
    if isinstance(s, (list, tuple)):
        vals = [int(v) for v in s]
    else:
        s = str(s).strip().lower()
        if s in ("", "none", "off", "0"):
            return ()
        vals = [int(p.strip()) for p in s.split(",") if p.strip()]
    return tuple(sorted({v for v in vals if v > 0}))


def _delta_block(feat, t, lag: int, max_gap_s: float):
    """feat[t] - feat[t-lag] per row; zero at segment starts and wherever the
    lag window spans a >max_gap_s timestamp break (recorder pause). Pure
    numpy -- testable without the game stack."""
    import numpy as np
    feat = np.asarray(feat, dtype=np.float32)
    t = np.asarray(t, dtype=np.float64)
    d = np.zeros_like(feat)
    idx = np.arange(lag, len(feat))
    ok = idx[(t[idx] - t[idx - lag]) <= max_gap_s]
    d[ok] = feat[ok] - feat[ok - lag]
    return d


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


# ----------------------------------------------------------------- encoder
def resolve_encoder(root) -> Path | None:
    """Encoder reference: the champion pointer's policy checkpoint, when it
    resolves to a file that exists. None -> cache carries no embeddings and
    encoder_hash stays null."""
    root = Path(root)
    ptr = root / "out" / "fc" / "bc" / "champion.json"
    if ptr.exists():
        try:
            p = json.loads(ptr.read_text(encoding="utf-8")).get("path")
            if p:
                q = Path(p)
                q = q if q.is_absolute() else root / q
                if q.exists():
                    return q
        except Exception:
            pass
    for cand in (root / "out" / "fc" / "bc" / "policy_s3.pt",
                 root / "out" / "fc" / "bc" / "policy.pt"):
        if cand.exists():
            return cand
    return None


def encoder_dim(_enc_path) -> int | None:
    """Backbone width for the schema. Constant by construction (ResNet-18 fc
    Identity = 512); the built npz's emb.shape[1] is the ground truth."""
    return EMB_DIM if _enc_path else None


class TorchScriptEncoder:
    """Frozen visual encoder: TorchScript checkpoint -> backbone embedding on
    the same stacked input the policy consumed (stack=3, RGB /255)."""

    def __init__(self, ckpt_path, device: str | None = None, batch: int = 64):
        import torch
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(ckpt_path), map_location=self.device)
        self.model.eval()
        self.batch = batch

    def embed_batch(self, imgs):           # imgs: list of (256,256,3) float32
        torch = self._torch
        import numpy as np
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad():
            f = self.model.backbone(x)
        return f.float().cpu().numpy()

    def embed_stacks(self, imgs):          # imgs: list of (256,256,9) float32
        return self.embed_batch(imgs)


# ------------------------------------------------------------------- labels
def _label_tokens(r: dict):
    """(buttons_token_list, lx, ly, lt, rt) from one label row -- the exact
    parse build_bc_dataset.load_session performs (buttons when no keys held;
    keys mapped through its KEY_TO_TOKEN/VK_TO_TOKEN tables otherwise)."""
    from agent import build_bc_dataset as bcd
    held = set(r.get("keys") or [])
    if "buttons" in r and not held:
        return (list(r.get("buttons") or []), float(r.get("lx") or 0.0),
                float(r.get("ly") or 0.0), float(r.get("lt") or 0.0),
                float(r.get("rt") or 0.0))
    if held:
        tokens, arrows = bcd._key_entries(held)
        lx, ly = bcd._axes_from_arrows(arrows)
        return (sorted(tokens), lx, ly, float(r.get("lt") or 0),
                float(r.get("rt") or 0))
    return ([], 0.0, 0.0, float(r.get("lt") or 0), float(r.get("rt") or 0))


def _buttons_vec(tokens, n_tokens: int):
    import numpy as np
    from nitrogen.shared import BUTTON_ACTION_TOKENS
    idx = {t: i for i, t in enumerate(BUTTON_ACTION_TOKENS)}
    b = np.zeros(n_tokens, dtype=np.float32)
    for tok in tokens:
        if tok in idx:
            b[idx[tok]] = 1.0
    return b


def _load_label_rows(d: Path):
    for name in ("dataset.jsonl", "episode.jsonl"):
        p = d / name
        if p.exists():
            rows = [json.loads(l) for l in
                    p.read_text(encoding="utf-8", errors="replace").splitlines()
                    if l.strip()]
            return name, rows, p
    return None, [], None


def _frame_path(d: Path, r: dict) -> Path | None:
    fn = r.get("file")
    if isinstance(fn, str):
        p = d / fn
        if p.exists():
            return p
        alt = d / "frames" / Path(fn).name
        if alt.exists():
            return alt
    i = r.get("i")
    if _num(i):
        p = d / "frames" / f"{int(i):06d}.jpg"
        if p.exists():
            return p
    return None


# -------------------------------------------------------------- extraction
def _radar_extract_fn(picker: str = "ballpicker"):
    """Default extractor: agent/radar.py on saved frames. `ballpicker` = the
    D-33 temporal picker for sequences (deterministic, pinned in the schema
    hash); `stateless` = legacy pick_ball exactly as play_bc_pad calls it."""
    from agent.radar import extract, BallPicker
    if picker == "stateless":
        return lambda img: extract(img)
    bp = BallPicker()
    return lambda img: extract(img, picker=bp)


def _default_frame_loader(path: Path):
    """(bgr_for_radar, rgb_float32_for_encoder) from a saved JPEG, or None."""
    import cv2
    import numpy as np
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return bgr, rgb


def build_session_cache(session_dir, out_path, *, label_source: str,
                        source_sha256: str | None, encoder_hash: str | None,
                        fsh: str, extract_fn=None, embedder=None,
                        frame_loader=None,
                        stack: int = STACK, max_frames: int | None = None,
                        now: str | None = None,
                        delta_lags: tuple = (),
                        delta_max_gap_s: float = DELTA_MAX_GAP_S) -> dict:
    """Extract + write one session's cache npz. Returns the metadata dict that
    was persisted under `_meta` (plus `status`/`out` for the caller).

    extract_fn(frame_bgr) -> radar.extract-style dict; embedder.embed_batch(
    list[(256,256,3*stack) float32]) -> (B, D) array; frame_loader(path) ->
    (bgr, rgb_float32). All injectable so the metadata/label/alignment layer
    is testable without cv2/torch.

    delta_lags (T-124): for each lag k, append emb_delta<k>/radar_delta<k>
    = feat[t]-feat[t-k] (zero at segment starts / >delta_max_gap_s breaks).
    Empty tuple -> no delta arrays, cache identical to the static schema.
    """
    import numpy as np

    session_dir = Path(session_dir)
    label_name, rows, label_path = _load_label_rows(session_dir)
    if source_sha256 is None and label_path is not None:
        source_sha256 = sha256_file(label_path)
    if not rows:
        return {"status": "skipped", "reason": "no label rows",
                    "session_id": session_dir.name}
    if max_frames:
        rows = rows[:max_frames]
    if extract_fn is None:
        extract_fn = _radar_extract_fn()
    if frame_loader is None:
        frame_loader = _default_frame_loader

    from collections import deque
    batch = max(1, getattr(embedder, "batch", 64))
    vecs, labels_b, labels_a, ts, is_, files = [], [], [], [], [], []
    prev_pick = {"ball": None, "marker": None}
    skipped = 0
    prev_t = None
    # Streaming embedding ring: stack windows for a batch of pending rows need
    # only the last batch+stack-1 images, so RGB floats are evicted as we go.
    ring: deque = deque(maxlen=batch + stack)
    pending: list[int] = []
    emb_chunks: dict[int, np.ndarray] = {}

    def _flush_embed():
        if embedder is None or not pending:
            return
        imgs = {p: im for p, im in ring}
        stacks = []
        for pos in pending:
            # train_bc.Session clamp: a window reaching before the session start
            # repeats the row's own frame (j = i), never a neighbour session's.
            win = [imgs.get(pos - off) if pos - off >= 0 else imgs[pos]
                   for off in range(stack - 1, -1, -1)]
            stacks.append(np.concatenate(win, axis=2))
        out = np.asarray(embedder.embed_batch(stacks))
        for j, pos in enumerate(pending):
            emb_chunks[pos] = out[j]
        pending.clear()

    for k, r in enumerate(rows):
        fp = _frame_path(session_dir, r)
        if fp is None:
            skipped += 1
            continue
        loaded = frame_loader(fp)
        if loaded is None:
            skipped += 1
            continue
        bgr, rgb = loaded
        res = extract_fn(bgr)
        t = float(r.get("t") or 0.0)
        dt = (t - prev_t) if prev_t is not None else None
        vecs.append(radar_state_to_vec(res, prev_pick, dt))
        prev_pick = _pick_state(res, prev_pick)
        prev_t = t
        toks, lx, ly, lt, rt = _label_tokens(r)
        labels_b.append(_buttons_vec(toks, 21))
        labels_a.append([lx, ly, lt, rt])
        ts.append(t)
        is_.append(int(r.get("i")) if _num(r.get("i")) else k)
        files.append(str(fp.relative_to(session_dir)))
        pos = len(vecs) - 1
        if embedder is not None:
            ring.append((pos, rgb))
            pending.append(pos)
            if len(pending) >= batch:
                _flush_embed()

    if not vecs:
        return {"status": "skipped", "reason": "no frames on disk",
                "session_id": session_dir.name}
    _flush_embed()

    radar_feat = np.asarray(vecs, dtype=np.float32)
    emb = None
    if embedder is not None and emb_chunks:
        emb = np.stack([emb_chunks[p] for p in sorted(emb_chunks)]) \
            .astype(np.float32)

    meta = {"schema_version": SCHEMA_VERSION, "kind": "feature_cache",
            "session_id": session_dir.name, "session_dir": str(session_dir),
            "created_at": now or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "created_by": "agent.feature_cache (T-109)",
            "label_source": label_source, "label_file": label_name,
            "feature_schema_hash": fsh,
            "encoder_hash": encoder_hash,
            "normalizer_version": NORMALIZER_VERSION,
            "source_sha256": source_sha256,
            "frames": int(radar_feat.shape[0]),
            "skipped_no_frame": skipped,
            "radar_features": RADAR_FEATURE_NAMES,
            "emb_dim": int(emb.shape[1]) if emb is not None else None,
            "stack": stack}
    t_arr = np.asarray(ts, dtype=np.float64)
    if delta_lags:
        meta["delta_lags"] = [int(k) for k in sorted(delta_lags)]
        meta["delta_max_gap_s"] = float(delta_max_gap_s)
    arrs = {"_meta": np.asarray(json.dumps(meta)),
            "radar_feat": radar_feat,
            "labels_buttons": np.stack(labels_b).astype(np.float32),
            "labels_axes": np.asarray(labels_a, dtype=np.float32),
            "t": t_arr,
            "i": np.asarray(is_, dtype=np.int64),
            "files": np.asarray(files)}
    if emb is not None:
        arrs["emb"] = emb.astype(np.float32)
    for k in sorted(delta_lags):
        if emb is not None:
            arrs[f"emb_delta{k}"] = _delta_block(emb, t_arr, k,
                                               delta_max_gap_s)
        arrs[f"radar_delta{k}"] = _delta_block(radar_feat, t_arr, k,
                                             delta_max_gap_s)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrs)
    meta["out"] = str(out_path)
    meta["status"] = "built"
    return meta


def cache_status(npz_path) -> dict | None:
    """The `_meta` record of an existing cache, or None."""
    p = Path(npz_path)
    if not p.exists():
        return None
    try:
        import numpy as np
        with np.load(p, allow_pickle=False) as z:
            if "_meta" not in z:
                return None
            return json.loads(str(z["_meta"]))
    except Exception:
        return None


def cache_valid(npz_path, *, session_id: str, fsh: str | None,
                encoder_hash: str | None, source_sha256: str | None) -> bool:
    """Reuse rule: every pinned hash must match -- encoder or preprocessing
    changes mint new hashes and the stale cache is rebuilt instead."""
    meta = cache_status(npz_path)
    if meta is None:
        return False
    return (meta.get("session_id") == session_id
            and meta.get("feature_schema_hash") == fsh
            and meta.get("encoder_hash") == encoder_hash
            and meta.get("source_sha256") == source_sha256
            and meta.get("normalizer_version") == NORMALIZER_VERSION)


def cache_out_path(session_dir, session_id: str, label_source: str,
                   out_dir=None) -> Path:
    """D-44 separation: bot caches never share a path with HUMAN caches."""
    session_dir = Path(session_dir)
    if out_dir is None:
        name = ("feature_cache.bot_observation.npz" if label_source == LABEL_BOT
                else "feature_cache.npz")
        return session_dir / name
    sub = "bot" if label_source == LABEL_BOT else "human"
    return Path(out_dir) / sub / f"{session_id}.npz"


def _latest_manifest(root) -> Path | None:
    mdir = Path(root) / "data" / "manifests"
    if not mdir.is_dir():
        return None
    found = sorted(mdir.glob(MANIFEST_GLOB))
    return found[-1] if found else None


def _sessions_from_manifest(manifest_path) -> list[dict]:
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    keep = set((m.get("split") or {}).get("train_sessions") or []) | \
        set((m.get("split") or {}).get("val_sessions") or [])
    return [s for s in m.get("sessions") or [] if s.get("id") in keep]


def _sessions_via_qa(root) -> list[dict]:
    """No manifest yet: run the same discovery+split path dataset_qa uses."""
    from agent import dataset_qa as dq
    rep = dq.audit(root, hash_frames=False)
    keep = set(rep["split"]["train_sessions"]) | set(rep["split"]["val_sessions"])
    out = []
    for s in rep["sessions"]:
        if s["id"] in keep:
            out.append({"id": s["id"], "dir": s["dir"],
                        "label_source": (rep["qa"].get(s["id"]) or {})
                        .get("label_source")})
    return out


def _make_embedder(encoder_arg: str | None, root, device=None, batch=64):
    """--encoder: 'none' | explicit .pt path | champion pointer resolution."""
    if encoder_arg in (None, "champion", "auto"):
        enc = resolve_encoder(root)
    elif encoder_arg.lower() in ("none", "null", "off"):
        return None, None
    else:
        enc = Path(encoder_arg)
        if not enc.is_absolute():
            enc = Path(root) / enc
        if not enc.exists():
            print(f"[encoder] missing {enc} -> embeddings skipped")
            return None, None
    if enc is None:
        return None, None
    return TorchScriptEncoder(enc, device=device, batch=batch), enc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m agent.feature_cache",
        description="Per-session radar/embedding feature cache "
                    "(read-only on sources; writes only its own .npz).")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--manifest", default=None,
                    help="train manifest (default: newest data/manifests/"
                         "train_manifest_*.json; absent -> dataset_qa split)")
    ap.add_argument("--sessions", nargs="*", default=None,
                    help="explicit session dirs (overrides manifest)")
    ap.add_argument("--bot-rounds", nargs="*", default=None,
                    help="bot_round dirs -> cached SEPARATELY as "
                         "label_source=bot_observation (never BC labels)")
    ap.add_argument("--out", default=None,
                    help="cache dir (default: feature_cache.npz next to each "
                         "session's own dir; bot caches get a distinct name "
                         "either way)")
    ap.add_argument("--encoder", default="auto",
                    help="'auto'/'champion' | 'none' | path to a .pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--stack", type=int, default=STACK)
    ap.add_argument("--picker", choices=["ballpicker", "stateless"],
                    default="ballpicker")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--delta-lags", default=None,
                    help="comma lags, e.g. '1,2,4,8' (T-124): append "
                         "emb_delta<k>/radar_delta<k> blocks; default off "
                         "leaves the cache byte-identical to static")
    ap.add_argument("--delta-max-gap-s", type=float, default=DELTA_MAX_GAP_S,
                    help="a delta never spans a timestamp break above this")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even when the cache is fresh")
    ap.add_argument("--label-source", default=None,
                    help="override label_source for --sessions dirs "
                         "(e.g. keyboard_mapped); default HUMAN")
    ap.add_argument("--json", dest="json_out", default=None)
    args = ap.parse_args(argv)

    root = Path(args.root)
    try:
        delta_lags = parse_delta_lags(args.delta_lags)
    except ValueError:
        print(f"[cache] bad --delta-lags {args.delta_lags!r}")
        return 2
    embedder, enc_path = _make_embedder(args.encoder, root,
                                        device=args.device, batch=args.batch)
    encoder_hash = sha256_file(enc_path) if enc_path else None
    fsh = feature_schema_hash(encoder_dim(enc_path), picker=args.picker,
                              delta_lags=delta_lags,
                              delta_max_gap_s=args.delta_max_gap_s)
    print(f"[cache] schema={fsh} encoder={enc_path} "
          f"(hash={encoder_hash}) normalizer={NORMALIZER_VERSION} "
          f"delta_lags={list(delta_lags) or 'off'}")

    targets: list[tuple[Path, str, str]] = []   # (dir, session_id, label_source)
    if args.sessions:
        for s in args.sessions:
            targets.append((Path(s), Path(s).name,
                            args.label_source or "HUMAN"))
    else:
        mp = Path(args.manifest) if args.manifest else _latest_manifest(root)
        if mp and mp.exists():
            for s in _sessions_from_manifest(mp):
                targets.append((Path(s["dir"]), s["id"],
                                s.get("label_source") or "HUMAN"))
            print(f"[cache] manifest {mp}: {len(targets)} train/val session(s)")
        else:
            for s in _sessions_via_qa(root):
                targets.append((Path(s["dir"]), s["id"],
                                s.get("label_source") or "HUMAN"))
            print(f"[cache] no manifest -> dataset_qa split: "
                  f"{len(targets)} train/val session(s)")
    for s in args.bot_rounds or []:
        targets.append((Path(s), Path(s).name, LABEL_BOT))

    if not targets:
        print("[cache] nothing to do")
        return 2

    results = []
    rc = 0
    for d, sid, src in targets:
        out_p = cache_out_path(d, sid, src, args.out)
        _ln, _rows, label_path = _load_label_rows(d)
        src_sha = sha256_file(label_path) if label_path else None
        if not args.force and cache_valid(
                out_p, session_id=sid, fsh=fsh,
                encoder_hash=encoder_hash, source_sha256=src_sha):
            meta = cache_status(out_p) or {}
            meta.update(status="reused", out=str(out_p))
            results.append(meta)
            print(f"[cache] {sid:<36s} REUSED {out_p}")
            continue
        stale = cache_status(out_p)
        extract_fn = _radar_extract_fn(args.picker)
        try:
            meta = build_session_cache(
                d, out_p, label_source=src, source_sha256=src_sha,
                encoder_hash=encoder_hash, fsh=fsh, extract_fn=extract_fn,
                embedder=embedder, stack=args.stack,
                max_frames=args.max_frames,
                delta_lags=delta_lags,
                delta_max_gap_s=args.delta_max_gap_s)
        except Exception as exc:
            results.append({"session_id": sid, "status": "error",
                            "reason": str(exc)})
            print(f"[cache] {sid:<36s} ERROR {exc}")
            rc = 1
            continue
        if stale and meta.get("status") == "built":
            meta["status"] = "rebuilt_stale"
        results.append(meta)
        print(f"[cache] {sid:<36s} {meta.get('status','?'):<13s} "
              f"frames={meta.get('frames')} emb={meta.get('emb_dim')} "
              f"-> {out_p}")

    summary = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "feature_schema_hash": fsh, "encoder_hash": encoder_hash,
               "normalizer_version": NORMALIZER_VERSION,
               "caches": results}
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        print(f"report: {p}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
