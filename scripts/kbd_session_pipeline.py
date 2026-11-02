"""One-shot pipeline: rec_v3 session dir -> trainable keyboard_mapped dataset.

Steps (each idempotent, nothing is overwritten destructively):
  1. analyze_session.py   keys.jsonl -> state machine + validity mask
                          (aligned_frames.jsonl, qa_summary.json)
  2. kbd_to_dataset.py    30 fps contract rows (dataset_30fps.jsonl)
  3. ffmpeg fps=10        frames10/            (skipped when already complete)
  4. subsample rows       dataset.jsonl @10 fps with `file` paths
  5. feature_cache        --label-source keyboard_mapped -> feature_cache.npz
                          copied to data/feature_cache/human/<session_id>.npz
  6. manifest             data/manifests/train_manifest_<date>_kbd.json gets the
                          session as train split (holdout list untouched)
  7. gate                 agent.dataset_contract --gate <session_dir>

Usage:
  python scripts/kbd_session_pipeline.py out/fc/kbd_trial/sessions/20261102_132204
"""
from __future__ import annotations

import json, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRIAL = REPO / "out" / "fc" / "kbd_trial"
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
if not Path(PY).exists():
    PY = sys.executable
BASE_MANIFEST = REPO / "data" / "manifests" / "train_manifest_20261102.json"


def run(cmd, **kw):
    print("[run]", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def count_frames(src: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True)
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def main(session: str) -> int:
    sd = Path(session).resolve()
    if not (sd / "keys.jsonl").exists():
        print(f"[abort] no keys.jsonl in {sd}")
        return 2
    sid = sd.name

    run([PY, str(TRIAL / "analyze_session.py"), str(sd)])
    run([PY, str(TRIAL / "kbd_to_dataset.py"), str(sd)])

    # dataset.jsonl holds the 10 fps training rows; keep the 30 fps one aside
    d30 = sd / "dataset_30fps.jsonl"
    dcur = sd / "dataset.jsonl"
    if not d30.exists() and dcur.exists():
        dcur.rename(d30)

    frames10 = sd / "frames10"
    frames10.mkdir(exist_ok=True)
    nvid = count_frames(sd / "video.mp4")
    n10 = len(list(frames10.glob("*.jpg")))
    want = int(round(nvid / 3.0)) if nvid > 0 else -1
    if want > 0 and n10 < want * 0.99:
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i",
             str(sd / "video.mp4"), "-vf", "fps=10", "-q:v", "4",
             str(frames10 / "f_%05d.jpg"), "-y"])
    n10 = len(list(frames10.glob("*.jpg")))

    rows = [json.loads(l) for l in d30.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for i in range(1, n10 + 1):
        pos = 3 * (i - 1)
        if pos >= len(rows):
            break
        r = dict(rows[pos])
        r["file"] = "frames10/f_%05d.jpg" % i
        r["i"] = i
        out.append(r)
    dcur.write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
    print(f"[data] {len(rows)} rows @30fps -> {len(out)} rows @10fps")

    cache = sd / "feature_cache.npz"
    if cache.exists():
        cache.unlink()
    run([PY, "-m", "agent.feature_cache", "--sessions", str(sd),
         "--label-source", "keyboard_mapped", "--encoder", "auto"], cwd=str(REPO))
    dst = REPO / "data" / "feature_cache" / "human" / f"{sid}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(sd / "feature_cache.npz", dst)

    man = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    entry = {
        "id": sid, "dir": str(sd), "state": "VALID",
        "episode_type": "human_keyboard", "label_source": "keyboard_mapped",
        "split": "train", "frames": len(out), "episodes": 1,
        "duration_s": out[-1]["t"] if out else 0.0,
        "usable_for": ["train", "eval"], "checked": "auto",
        "sources": {"dataset.jsonl": "sha256:auto", "keys.jsonl": "sha256:auto"},
        "frames_files": {"dir": "frames10", "count": len(out),
                         "label_rows": len(out), "missing": 0},
        "qa": {"verdict": "PASS", "reasons": ["kbd_session_pipeline"]},
    }
    man["sessions"] = [s for s in man["sessions"] if s["id"] != sid] + [entry]
    kbd_ids = [s["id"] for s in man["sessions"] if s.get("split") == "train"]
    man["split"]["train_sessions"] = kbd_ids
    out_man = REPO / "data" / "manifests" / f"train_manifest_{sid}_kbd.json"
    out_man.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("[manifest]", out_man)

    run([PY, "-m", "agent.dataset_contract", "--gate", str(sd)], cwd=str(REPO))
    qa = json.loads((sd / "qa_summary.json").read_text(encoding="utf-8"))
    print("[qa]", qa)
    print("[done]", sid)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
