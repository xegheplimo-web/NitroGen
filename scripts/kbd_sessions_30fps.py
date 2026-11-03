"""Rebuild the keyboard sessions at 30 fps (T-128 step 1).

Why: at 10 fps a 100-300 ms button tap is a 1-2 frame spike, so event-level
recall is structurally poor (measured: SOUTH 0.37, LT 0.45, NORTH/RS/BACK 0).
The recorder already writes 30 fps frames + 30 fps labels; only the training
cache was downsampled to 10 fps. This script rebuilds frames30/ + a 30 fps
dataset.jsonl and the feature cache for every keyboard session.

Idempotent: skips a session whose frames30 count already matches the video's
30 fps label rows.

Usage: python scripts/kbd_sessions_30fps.py <session_dir> [<session_dir> ...]
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("E:/NitroGen-main")
PY = str(ROOT / ".venv/Scripts/python.exe")
FFMPEG = r"C:\Users\atton\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe"


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


for sdir in map(Path, sys.argv[1:]):
    sdir = sdir if sdir.is_absolute() else (ROOT / sdir)
    sid = sdir.name
    video = sdir / "video.mp4"
    lab30 = sdir / "dataset_30fps.jsonl"
    if not lab30.exists():
        print("SKIP %s: no dataset_30fps.jsonl" % sid)
        continue
    rows = [json.loads(l) for l in lab30.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_lab = len(rows)
    f30 = sdir / "frames30"
    existing = len(list(f30.glob("*.jpg"))) if f30.exists() else 0
    if existing < n_lab * 0.99:
        if f30.exists():
            shutil.rmtree(f30)
        f30.mkdir(parents=True)
        run([FFMPEG, "-y", "-v", "error", "-i", video,
             "-fps_mode", "passthrough", "-vf", "scale=256:256", "-q:v", "3",
             str(f30 / "f_%05d.jpg")])
    got = len(list(f30.glob("*.jpg")))
    print("%s: labels %d frames30 %d" % (sid, n_lab, got))
    n = min(n_lab, got)
    # rewrite dataset.jsonl to 30 fps rows pointing at frames30
    backup = sdir / "dataset_10fps.jsonl"
    if not backup.exists() and (sdir / "dataset.jsonl").exists():
        shutil.copy(sdir / "dataset.jsonl", backup)
    with open(sdir / "dataset.jsonl", "w", encoding="utf-8") as fh:
        for i in range(n):
            row = dict(rows[i])
            row["file"] = "frames30/f_%05d.jpg" % (i + 1)
            row["i"] = i
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    run([PY, "-m", "agent.feature_cache", "--sessions", str(sdir),
         "--label-source", "keyboard_mapped", "--force"], cwd=ROOT)
    src = sdir / "feature_cache.npz"
    dst = ROOT / "data/feature_cache/human" / ("%s_30fps.npz" % sid)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy(src, dst)
        print("cache ->", dst, flush=True)
print("DONE_30FPS")
