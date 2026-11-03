"""Build the 30 fps keyboard training manifest + promote caches (T-128 step 2).

Promotes data/feature_cache/human/<id>_30fps.npz -> <id>.npz (the path
agent.feature_cache.cache_out_path resolves), keeping the old 10 fps cache as
<id>_10fps.npz, then writes a session-split manifest whose train excludes the
val session so reported numbers cannot leak.

Usage: python scripts/kbd_manifest_30fps.py [--val <session_id>]
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path("E:/NitroGen-main")
CACHE = ROOT / "data/feature_cache/human"
SESS = ROOT / "out/fc/kbd_trial/sessions"
ap = argparse.ArgumentParser()
ap.add_argument("--val", default="20261103_042612")
ap.add_argument("--out", default="data/manifests/train_manifest_20261103_kbd30.json")
ap.add_argument("--ids", nargs="*", default=[
    "20261102_132204", "20261103_032459", "20261103_035417", "20261103_042612"])
cfg = ap.parse_args()

base = json.loads((ROOT / "data/manifests/train_manifest_20261103_kbdval.json")
                  .read_text(encoding="utf-8"))
sessions, counts = [], {"train": {"sessions": 0, "episodes": 0, "frames": 0, "duration_s": 0.0},
                        "val": {"sessions": 0, "episodes": 0, "frames": 0, "duration_s": 0.0}}
for sid in cfg.ids:
    d = SESS / sid
    rows = [json.loads(l) for l in (d / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dur = float(rows[-1]["t"]) - float(rows[0]["t"]) if rows else 0.0
    # promote the 30 fps cache to the canonical path
    src30, dst = CACHE / ("%s_30fps.npz" % sid), CACHE / ("%s.npz" % sid)
    if src30.exists():
        if dst.exists() and not (CACHE / ("%s_10fps.npz" % sid)).exists():
            shutil.move(dst, CACHE / ("%s_10fps.npz" % sid))
        shutil.copy(src30, dst)
    split = "val" if sid == cfg.val else "train"
    sessions.append({
        "id": sid, "dir": str(d), "state": "VALID", "episode_type": "human_demo",
        "label_source": "keyboard_mapped", "split": split,
        "frames": len(rows), "episodes": 1, "duration_s": round(dur, 2),
        "fps": 30.0, "source": "kbd_trial/rec_v3",
    })
    c = counts[split]
    c["sessions"] += 1
    c["episodes"] += 1
    c["frames"] += len(rows)
    c["duration_s"] += dur

man = {
    "schema_version": 1, "kind": "train_manifest", "created_by": "scripts/kbd_manifest_30fps.py",
    "created_at": datetime.now().isoformat(timespec="seconds"), "root": str(ROOT),
    "feature_schema_hash": base.get("feature_schema_hash"),
    "encoder_hash": base.get("encoder_hash"),
    "normalizer_version": base.get("normalizer_version"),
    "split": {
        "method": "session",
        "train_sessions": [s["id"] for s in sessions if s["split"] == "train"],
        "val_sessions": [s["id"] for s in sessions if s["split"] == "val"],
        "holdout_sessions": [], "warnings": [],
        "rule": "30fps keyboard lane: val = %s (clean, never in train); no 10fps caches mixed in" % cfg.val,
        "counts": {k: {**v, "duration_s": round(v["duration_s"], 2)} for k, v in counts.items()},
    },
    "sessions": sessions,
}
out = ROOT / cfg.out
out.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(man["split"]["counts"], indent=1))
print("->", out)
