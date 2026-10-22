"""Join one recorded run into a frame-aligned 'rich' dataset for state-conditioned training.

Per episode frame the output row carries the applied action (buttons 21-vector + sticks +
triggers), the model's probability vector, the radar state (both teams' positions split by
colour + the ball candidate), and the HUD/gate facts logged by the runner. Offline-usable:
needs only a run directory, no live game.

    python -m agent.build_rich_dataset out/fc/ui_20261022_005857 --out out/fc/_rich.npz

Inputs (all optional except episode.jsonl):
  <run>/episode.jsonl   {i, t, buttons[], held[], lt, rt, lx, ly, gate, lat_ms}
  <run>/probs.jsonl     {i, t, lat_ms, p[21], lx_raw, ly_raw}
  <run>/radar.jsonl     {i, t, ok, n, blobs[{x,y,area,r,g,b}]}   (schema kept by radar.py v2)
  <run>/frames/*.jpg    256x256 JPEG per gated frame, name == i
  <run>/meta.json       runner config; episode_type decides src

Radar source (--radar-src):
  frames (default)  -- re-run agent/radar.py extract() over frames/%06d.jpg. The recorded
                       radar.jsonl was produced by the v1 extractor (median n=13 on this
                       run); v2 re-extraction reaches a higher dot count, so it is the better
                       default whenever frames/ exists.
  jsonl             -- replay the recorded radar.jsonl blobs instead (they keep full-res
                       colours; useful when frames/ is missing).
  In both cases the same radar.classify_blob_rgb / pick_ball code produces own/opp/ball.

Alignment is verified, not assumed: every episode i must appear at most once in each stream,
and the summary prints matched counts, gaps and the |t_radar - t_episode| distribution.

Absent sentinels (documented in meta_json inside the npz):
  n_dots = -1 when the frame has no radar row at all; own/opp rows are -1-padded to (11,2);
  ball = (-1,-1); probs = zeros + probs_present=False when probs.jsonl is absent.
  radar_degraded=True marks rows a policy should filter out (ok=False, or n_dots < 15 --
  far below the ~23 a healthy radar shows), not necessarily delete.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402
import radar as radar_mod  # noqa: E402

TOKENS = BUTTON_ACTION_TOKENS
N_ACT = len(TOKENS)          # 21
MAX_SIDE = 11                # a football side
DEGRADED_MIN_DOTS = 15       # below this a radar frame is far from the expected ~23
LT_I, RT_I = TOKENS.index("LEFT_TRIGGER"), TOKENS.index("RIGHT_TRIGGER")

SRC_CODES = {"human": 0, "nitrobot": 1, "unknown": -1}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _side_xy(blobs: list, cls: str) -> np.ndarray:
    """(11,2) fixed array of blob centroids for one team, -1 padded, deterministic order."""
    cands = sorted([b for b in blobs if radar_mod.classify_blob_rgb(b["r"], b["g"], b["b"]) == cls],
                   key=lambda b: (-b["area"], b["x"], b["y"]))[:MAX_SIDE]
    cands = sorted(cands, key=lambda b: (b["x"], b["y"]))
    out = np.full((MAX_SIDE, 2), -1.0, dtype=np.float32)
    for j, b in enumerate(cands):
        out[j] = (b["x"], b["y"])
    return out


def _ball_xy(blobs: list) -> np.ndarray:
    ball = radar_mod.pick_ball([dict(b, cls=radar_mod.classify_blob_rgb(b["r"], b["g"], b["b"]))
                                for b in blobs])
    return np.array([ball["x"], ball["y"]], dtype=np.float32) if ball else np.array([-1.0, -1.0])


def _extract_radar(frame_path: Path) -> dict:
    img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "n": 0, "blobs": [], "own": [], "opp": [], "ball": None}
    return radar_mod.extract(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _src_of(meta: dict, ep_type: str | None = None) -> str:
    et = (ep_type or meta.get("episode_type") or "").lower()
    if "bot" in et or "nitro" in et:
        return "nitrobot"
    if "human" in et:
        return "human"
    return "unknown"


def build(run_dir: Path, out_path: Path, radar_src: str = "auto") -> dict:
    ep = _load_jsonl(run_dir / "episode.jsonl")
    probs = _load_jsonl(run_dir / "probs.jsonl")
    radar_rows = _load_jsonl(run_dir / "radar.jsonl")
    meta = {}
    mp = run_dir / "meta.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not ep:
        raise SystemExit(f"[abort] {run_dir}/episode.jsonl is empty or missing")

    frames_dir = run_dir / "frames"
    have_frames = frames_dir.is_dir()
    if radar_src == "auto":
        radar_src = "frames" if have_frames else ("jsonl" if radar_rows else "none")
    print(f"[join] run={run_dir} radar_src={radar_src} frames={have_frames}")

    ep_i = [int(r["i"]) for r in ep]
    probs_i = {int(r["i"]): r for r in probs}
    radar_i = {int(r["i"]): r for r in radar_rows}
    dup_ep = len(ep_i) - len(set(ep_i))
    print(f"[align] episode rows={len(ep_i)} (dups={dup_ep})  probs rows={len(probs)} "
          f"radar rows={len(radar_rows)}")

    N = len(ep_i)
    t = np.zeros(N, np.float32)
    buttons = np.zeros((N, N_ACT), np.float32)
    lx = np.zeros(N, np.float32); ly = np.zeros(N, np.float32)
    lt = np.zeros(N, np.float32); rt = np.zeros(N, np.float32)
    gate = np.zeros(N, np.int8)
    lat_ms = np.zeros(N, np.float32)
    probs_out = np.zeros((N, N_ACT), np.float32)
    probs_present = np.zeros(N, bool)
    radar_ok = np.zeros(N, bool)
    n_dots = np.full(N, -1, np.int16)
    own = np.full((N, MAX_SIDE, 2), -1.0, np.float32)
    opp = np.full((N, MAX_SIDE, 2), -1.0, np.float32)
    ball = np.full((N, 2), -1.0, np.float32)
    radar_degraded = np.ones(N, bool)

    dt_matched = []
    missing_radar = 0
    n_seen = []
    t0 = time.time()
    for row, e in enumerate(ep):
        i = int(e["i"])
        t[row] = e.get("t", 0.0)
        for name in e.get("buttons") or []:
            if name in TOKENS:
                buttons[row, TOKENS.index(name)] = 1.0
        lt[row] = float(e.get("lt", 0)) / 255.0
        rt[row] = float(e.get("rt", 0)) / 255.0
        if lt[row] > 0:
            buttons[row, LT_I] = 1.0
        if rt[row] > 0:
            buttons[row, RT_I] = 1.0
        lx[row] = e.get("lx", 0.0); ly[row] = e.get("ly", 0.0)
        gate[row] = e.get("gate", 0)
        lat_ms[row] = e.get("lat_ms", 0.0)
        pr = probs_i.get(i)
        if pr is not None:
            p = pr.get("p")
            if isinstance(p, list) and len(p) == N_ACT:
                probs_out[row] = p
                probs_present[row] = True

        res = None
        if radar_src == "frames":
            f = frames_dir / f"{i:06d}.jpg"
            if f.exists():
                res = _extract_radar(f)
                if pr_radar := radar_i.get(i):
                    dt_matched.append(abs(float(pr_radar.get("t", 0)) - float(e.get("t", 0))))
            else:
                missing_radar += 1
        elif radar_src == "jsonl":
            rr = radar_i.get(i)
            if rr is not None:
                res = {"ok": rr.get("ok", False), "n": rr.get("n", 0),
                       "blobs": rr.get("blobs", []), "own": [], "opp": [], "ball": None}
                dt_matched.append(abs(float(rr.get("t", 0)) - float(e.get("t", 0))))
            else:
                missing_radar += 1
        # radar_src == "none" -> res stays None

        if res is not None:
            blobs = res.get("blobs", [])
            for b in blobs:
                b.setdefault("cls", radar_mod.classify_blob_rgb(b["r"], b["g"], b["b"]))
            n_dots[row] = res.get("n", len(blobs))
            radar_ok[row] = bool(res.get("ok"))
            own[row] = _side_xy(blobs, "own")
            opp[row] = _side_xy(blobs, "opp")
            ball[row] = _ball_xy(blobs)
            radar_degraded[row] = (not radar_ok[row]) or n_dots[row] < DEGRADED_MIN_DOTS
            n_seen.append(n_dots[row])
        # absent: n_dots=-1, arrays stay -1, degraded=True

    n_arr = np.array(n_seen) if n_seen else np.array([0])
    print(f"[align] matched episode<->radar i: {N - missing_radar}/{N} "
          f"({missing_radar} frames had no radar row)")
    if radar_rows and radar_src != "jsonl":
        extra = len(set(radar_i) - set(ep_i))
        print(f"[align] radar rows w/o episode frame: {extra} "
              f"(jsonl i {'contiguous' if sorted(radar_i) == list(range(1, len(radar_i)+1)) else 'has gaps'})")
    if dt_matched:
        d = np.array(dt_matched)
        print(f"[align] |t_radar - t_episode| matched rows: p50={np.percentile(d,50):.4f}s "
              f"p95={np.percentile(d,95):.4f}s max={d.max():.4f}s")
    gaps = np.diff(ep_i)
    print(f"[align] episode i gaps: {'contiguous' if (gaps == 1).all() else 'NON-UNIT steps present'} "
          f"(first={ep_i[0]} last={ep_i[-1]})")
    print(f"[radar] extracted rows: median n={np.median(n_arr):.0f} "
          f"p10={np.percentile(n_arr,10):.0f} p90={np.percentile(n_arr,90):.0f} "
          f"degraded={int(radar_degraded.sum())}/{N} ({100*radar_degraded.mean():.1f}%)")

    src = _src_of(meta)
    meta_json = {
        "run_dir": str(run_dir), "rows": int(N),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "radar_src": radar_src,
        "src": src, "src_code": SRC_CODES[src],
        "radar_calibration": {
            "work": [radar_mod.WORK_W, radar_mod.WORK_H],
            "dog": [radar_mod.DOG_K1, radar_mod.DOG_K2],
            "dog_thr": radar_mod.DOG_THR, "diff_lo": radar_mod.DIFF_LO,
            "area": [radar_mod.MIN_AREA, radar_mod.MAX_AREA],
            "aspect": radar_mod.MAX_ASPECT, "fill": radar_mod.MIN_FILL,
        },
        "degraded_rule": f"not radar_ok or n_dots < {DEGRADED_MIN_DOTS}",
        "sentinels": {"n_dots": -1, "own_opp": [-1.0, -1.0], "ball": [-1.0, -1.0],
                      "probs": "zeros + probs_present=False"},
        "tokens": TOKENS, "max_side": MAX_SIDE,
        "lt_rt_scale": "lt/rt stored 0..1 (raw logs are 0/255)",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        frame_index=np.array(ep_i, np.int32), t=t,
        buttons=buttons, lx=lx, ly=ly, lt=lt, rt=rt, gate=gate, lat_ms=lat_ms,
        probs=probs_out, probs_present=probs_present,
        src=np.full(N, SRC_CODES[src], np.int8),
        radar_ok=radar_ok, n_dots=n_dots, radar_degraded=radar_degraded,
        own=own, opp=opp, ball=ball,
        meta_json=np.array(json.dumps(meta_json)),
    )
    print(f"[done] {N} rows -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB, "
          f"{time.time()-t0:.0f}s)")
    return meta_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radar-src", choices=["auto", "frames", "jsonl", "none"], default="auto",
                    help="where the radar state comes from (default: frames when present, "
                         "else radar.jsonl)")
    args = ap.parse_args()
    build(args.run_dir, args.out, args.radar_src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
