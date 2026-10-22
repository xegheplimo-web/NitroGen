"""Turn NitroGen-dataset FIFA chunks (video frames + extracted gamepad actions) into a
record_pad-compatible session dir.

Why: the public nvidia/NitroGen HF dataset contains ~7,800 EA FC/FIFA chunks (~43 h) with
per-frame gamepad actions recovered from streamers' controller overlays — the closest labeled
domain to FC Online that exists. One shard (SHARD_0042) alone carries 356 chunks of
ea_sports_fc_24 from a single video.

Pipeline: metadata.json (game + YouTube url + frame range + overlay bbox) -> yt-dlp the video
-> seek each chunk's frame range -> mask the controller overlay -> 256x256 JPEG -> map their
17 buttons to our 21-token vector + left stick -> dataset.jsonl (same schema as record_pad).

The session is tagged episode_type="nitrogen_fifa": labels are synthetic (their extractor is
~96% button-accurate), so this is pretraining material — replay_buffer only accepts human_*
sessions and will never mix it into the human pool.

    # first extract metadata + parquets from a shard tarball:
    #   tar -xzf SHARD_0042.tar.gz --wildcards '*/metadata.json'
    #   tar -xzf SHARD_0042.tar.gz --wildcards 'SHARD_0042/EnRkkdXSlEM/*/actions_raw.parquet'
    python agent/fetch_nitrogen_fifa.py --video EnRkkdXSlEM --max-chunks 20 \
        --out out/fc/dataset/nitrogen_fc24_test
    python agent/build_bc_dataset.py out/fc/dataset/nitrogen_fc24_test --out out/fc/bc/ng_fc24.npz
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover
    pq = None

OUT = REPO / "out" / "fc"
VIDEOS = OUT / "nitrogen_ext" / "videos"

# NitroGen columns (lowercase) -> our token; dpad/thumb/menu buttons exist in their data but
# the FC runner never uses them, so they are dropped from the label vector on purpose.
KEEP = {"south": "SOUTH", "east": "EAST", "west": "WEST", "north": "NORTH",
        "left_shoulder": "LEFT_SHOULDER", "right_shoulder": "RIGHT_SHOULDER",
        "left_trigger": "LEFT_TRIGGER", "right_trigger": "RIGHT_TRIGGER"}


def find_chunks(meta_root: Path, video: str, game_prefix: str) -> list[dict]:
    rows = []
    for md in sorted(meta_root.glob(f"**/{video}/{video}_chunk_*/metadata.json")):
        try:
            m = json.loads(md.read_text(encoding="utf-8"))
        except Exception:
            continue
        pq_path = md.parent / "actions_raw.parquet"
        if not pq_path.exists():
            continue
        if game_prefix and not str(m.get("game", "")).startswith(game_prefix):
            continue
        rows.append({"meta": m, "meta_path": md, "pq": pq_path, "chunk": md.parent.name})
    return rows


def ensure_video(video_id: str, url: str, video_file: str | None) -> Path:
    if video_file:
        return Path(video_file)
    VIDEOS.mkdir(parents=True, exist_ok=True)
    for ext in ("mp4", "mkv", "webm"):
        p = VIDEOS / f"{video_id}.{ext}"
        if p.exists() and p.stat().st_size > 1e6:
            return p
    out_t = str(VIDEOS / f"{video_id}.%(ext)s")
    cmd = ["yt-dlp", "-f", "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/b[height<=720]",
           "--no-playlist", "-o", out_t, url]
    print(f"[dl] {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"[abort] yt-dlp failed ({r.returncode}) — video có thể đã bị xoá/region-lock")
    for ext in ("mp4", "mkv", "webm"):
        p = VIDEOS / f"{video_id}.{ext}"
        if p.exists():
            return p
    raise SystemExit("[abort] yt-dlp xong nhưng không thấy file")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="video_id (dir name under --meta-root)")
    ap.add_argument("--meta-root", default=str(OUT / "nitrogen_ext"))
    ap.add_argument("--game-prefix", default="ea_sports")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video-file", default=None, help="skip yt-dlp, use this file")
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = all found")
    ap.add_argument("--skip-chunks", type=int, default=0)
    ap.add_argument("--stride", type=int, default=5,
                    help="keep every Nth source frame (60fps -> ~12fps, matches live cadence)")
    ap.add_argument("--mask-overlay", dest="mask", action="store_true", default=True)
    ap.add_argument("--no-mask", dest="mask", action="store_false")
    args = ap.parse_args()
    if pq is None:
        print("[abort] cần pyarrow: uv pip install pyarrow --python .venv/Scripts/python.exe")
        return 2

    chunks = find_chunks(Path(args.meta_root), args.video, args.game_prefix)
    if not chunks:
        print(f"[abort] không thấy chunk nào cho {args.video} trong {args.meta_root}")
        return 2
    chunks = chunks[args.skip_chunks:][:args.max_chunks or None]
    meta0 = chunks[0]["meta"]
    vid = ensure_video(args.video, meta0["original_video"]["url"], args.video_file)
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        print(f"[abort] không mở được video {vid}")
        return 2
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 60.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[video] {vid.name} fps={fps_src:.2f} frames={n_src} h={vh} "
          f"chunks={len(chunks)} ({chunks[0]['chunk']}..{chunks[-1]['chunk']})", flush=True)

    out = Path(args.out) if args.out else OUT / "dataset" / f"nitrogen_{args.video}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    idx = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
    ds = (out / "dataset.jsonl").open("w", encoding="utf-8")

    src_h = meta0["original_video"]["resolution"][0]
    scale = vh / max(src_h, 1)
    frame_i = 0
    stats = {"chunks": 0, "frames": 0, "skipped_oob": 0}
    t0 = time.perf_counter()
    for ch in chunks:
        m = ch["meta"]
        ov = m["original_video"]
        # action rows are 60fps; the video is fps_src (often 30fps -> 2 rows per frame).
        # row k lines up with video frame start_frame + round(k * fps_src / 60).
        start = int(ov["start_frame"])
        table = pq.read_table(ch["pq"]).to_pydict()
        n_rows = len(next(iter(table.values())))
        row2vf = n_rows / max(int(ov.get("end_frame", 0)) - start + 1, 1)
        need = {}
        for k in range(0, n_rows, max(1, args.stride)):
            vf = start + int(round(k / row2vf))
            if vf not in need:
                need[vf] = k
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        pos = start
        last_vf = start + int(round((n_rows - 1) / row2vf))
        got = 0
        while got < len(need) and pos <= last_vf + 8:
            ok, bgr = cap.read()
            if not ok:
                break
            k = need.get(pos)
            if k is not None:
                if args.mask and m.get("bbox_controller_overlay"):
                    bx, by, bw, bh = [int(v * scale) for v in m["bbox_controller_overlay"]]
                    bgr[max(by, 0):by + bh, max(bx, 0):bx + bw] = 32
                small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
                frame_i += 1
                fname = f"frames/{frame_i:06d}.jpg"
                cv2.imwrite(str(out / fname), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                btns = [KEEP[c] for c in KEEP if c in table and table[c][k]]
                jl = table["j_left"][k] if table.get("j_left") else [0.0, 0.0]
                ds.write(json.dumps({
                    "i": frame_i, "t": round(k / 60.0, 3), "file": fname,
                    "buttons": btns, "lx": round(float(jl[0]), 4),
                    # NitroGen joystick space: (-1,-1) is top-left; ours (XInput) has up=+1 -> flip y
                    "ly": round(-float(jl[1]), 4),
                    "lt": 255 if table["left_trigger"][k] else 0,
                    "rt": 255 if table["right_trigger"][k] else 0,
                    "src_chunk": ch["chunk"], "src_frame": pos}) + "\n")
                got += 1
            pos += 1
        stats["chunks"] += 1
        if got < len(need):
            stats["skipped_oob"] += len(need) - got
        if stats["chunks"] % 10 == 0:
            print(f"[fetch] {stats['chunks']}/{len(chunks)} chunks, {frame_i} frames, "
                  f"{frame_i / max(time.perf_counter() - t0, 1):.0f} fr/s", flush=True)
    ds.close()
    cap.release()
    stats["frames"] = frame_i
    (out / "meta.json").write_text(json.dumps({
        "episode_type": "nitrogen_fifa",
        "source": "nvidia/NitroGen HF dataset (CC BY-NC) — synthetic overlay-extracted labels",
        "video_id": args.video, "video_file": str(vid),
        "game": meta0.get("game"), "chunks": [c["chunk"] for c in chunks],
        "stride": args.stride, "fps_src": fps_src, "stats": stats,
        "note": "NOT human labels — pretraining only, never in replay_buffer human pool",
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2), encoding="utf-8")
    print(f"[done] {out}  frames={frame_i} chunks={stats['chunks']} "
          f"oob={stats['skipped_oob']}  {time.perf_counter() - t0:.0f}s")
    print("Tiếp: python agent/build_bc_dataset.py", out, "--out out/fc/bc/<name>.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
