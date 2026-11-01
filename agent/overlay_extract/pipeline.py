#!/usr/bin/env python3
"""Controller-overlay evidence pipeline CLI (T-117). Run with --help; never trains a model.

Ported from the staged ``tools/pipeline.py`` with these adaptations:

* GIAI ĐOẠN 5 (Windows-11 lock fix): the upstream ``fcntl.flock`` advisory
  lock is replaced by ``PortableFileLock`` — ``msvcrt`` byte-range locking on
  Windows, ``fcntl`` on POSIX, lazy-imported so ``fcntl`` is never touched on
  Windows. Non-blocking acquire mirrors ``LOCK_EX | LOCK_NB``; an optional
  timeout polls until the deadline.
* ``probe()`` lives in ``storage.py`` and reads via PyAV — no ffprobe needed.
* ``discover``/``ingest`` are NOT ported: they require yt_dlp (absent from the
  repo venv) and YouTube sources are rights-restricted anyway
  (docs/DATA_SOURCE_LEDGER.md C.1). ``source_id`` is kept as the URL
  allowlist guard for when an authorized-ingestion card returns to it.
* ``export`` routes through ``export_adapter`` — our episode.jsonl contract
  with an explicit ``button_map`` (unmapped presses go to ``*_unmapped.jsonl``,
  never silently coerced) — not the upstream NVIDIA-NitroGen parquet target.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import av
import cv2
import numpy as np

try:
    from .core import AXES, BUTTONS, UNKNOWN, Extractor, OverlayDetector, config_digest, crop, digest, empty_sample, temporal_events, validate_profile
    from .storage import atomic_json, init_workspace, probe, read_jsonl, write_jsonl, write_parquet
    from .quality import diagnostics, evaluate, split_manifest, validate_segments
    from .export_adapter import align_gameplay, export_episode, load_button_map
except ImportError:  # run as a loose script: package dir on sys.path
    from core import AXES, BUTTONS, UNKNOWN, Extractor, OverlayDetector, config_digest, crop, digest, empty_sample, temporal_events, validate_profile  # type: ignore
    from storage import atomic_json, init_workspace, probe, read_jsonl, write_jsonl, write_parquet  # type: ignore
    from quality import diagnostics, evaluate, split_manifest, validate_segments  # type: ignore
    from export_adapter import align_gameplay, export_episode, load_button_map  # type: ignore

LOCK_POLL_S = 0.05


class PortableFileLock:
    """Advisory file lock portable across Windows and POSIX.

    Windows uses ``msvcrt.locking`` on a 1-byte range of the lock file
    (enforced between handles, including two handles in this process, so
    thread-level tests faithfully simulate a second process). POSIX uses
    ``fcntl.flock``. ``acquire()`` defaults to a single non-blocking attempt —
    the upstream ``LOCK_EX | LOCK_NB`` semantics; ``acquire(timeout=s)`` polls
    until the deadline. The fd stays open for the lock's lifetime; closing it
    always releases the lock even on a bad shutdown.
    """

    def __init__(self, path: str | Path, poll_interval: float = LOCK_POLL_S):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        self._locked = False
        self._poll = poll_interval

    def _try_once(self) -> bool:
        os.lseek(self._fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        else:
            import fcntl
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                return False

    def acquire(self, timeout: float | None = None) -> bool:
        """Single non-blocking attempt when timeout is None; else poll until deadline."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._try_once():
                self._locked = True
                return True
            if deadline is None or time.monotonic() >= deadline:
                return False
            time.sleep(self._poll)

    def release(self) -> None:
        if self._locked:
            os.lseek(self._fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            self._locked = False

    def close(self) -> None:
        try:
            self.release()
        finally:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "PortableFileLock":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError("Video ID may contain only letters, numbers, underscore and dash.")
    return value


def source_id(url: str) -> str:
    """Allowlist guard kept from upstream: HTTPS YouTube video URLs only.

    Dormant until an authorized-ingestion card re-enables download paths —
    no code here calls it, and YouTube sources stay rights-restricted.
    """
    p = urlparse(url)
    if p.scheme != "https" or p.hostname not in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        raise ValueError("Ingestion accepts HTTPS YouTube video URLs only; no arbitrary network destinations.")
    ident = p.path.strip("/").split("/")[0] if p.hostname == "youtu.be" else parse_qs(p.query).get("v", [None])[0]
    if not ident and p.path.startswith(("/live/", "/shorts/", "/embed/")):
        ident = p.path.split("/")[2]
    if not ident or not re.fullmatch(r"[\w-]{11}", ident):
        raise ValueError("Expected one concrete video, not a channel or playlist.")
    return ident


def frame_at(video: Path, seconds: float) -> tuple[np.ndarray, float]:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(max(0, int(seconds/float(stream.time_base))), stream=stream, backward=True)
        previous = None
        for frame in container.decode(stream):
            if frame.pts is None or not frame.time_base:
                continue
            timestamp = float(frame.pts*frame.time_base)
            if timestamp >= seconds:
                candidate = (frame.to_ndarray(format="bgr24"), timestamp*1000)
                return previous if previous and abs(previous[1]-seconds*1000) < abs(candidate[1]-seconds*1000) else candidate
            previous = (frame.to_ndarray(format="bgr24"), timestamp*1000)
        if previous:
            return previous
    raise ValueError("Could not decode a timestamped frame.")


def extract(video: Path, profile_path: Path, video_id: str, root: Path, *, rights_confirmed: bool = False, max_frames: int | None = None, save_frames: bool = True, on_progress=None) -> dict:
    video_id = safe_id(video_id)
    init_workspace(root)
    profile = json.loads(profile_path.read_text())
    if not rights_confirmed and not profile.get("synthetic_fixture"):
        raise ValueError("Extraction requires confirmation of rights to process this local video.")
    validate_profile(profile)
    metadata = probe(video)
    if not metadata["quality_minimum_met"] and not profile.get("synthetic_fixture"):
        raise ValueError("Source does not meet 720p / 30 FPS minimum. Do not count it in the main dataset.")
    video_hash, profile_hash = digest(video), config_digest(profile)
    metadata.update(source="local", source_url=video.resolve().as_uri())
    for candidate in (root / "video_metadata" / f"{video_id}.json", root / "video_metadata" / f"{video.stem}.json"):
        if candidate.is_file():
            provenance = json.loads(candidate.read_text())
            if provenance.get("content_hash") == video_hash:
                for key in ("source", "source_url", "title", "creator"):
                    if provenance.get(key): metadata[key] = provenance[key]
                break
    session_id = f"{video_hash[:12]}-{profile_hash[:12]}"
    raw_path = root / "controller_raw" / f"{video_id}.jsonl"
    checkpoint_path = root / "checkpoints" / f"{video_id}.json"
    report_path = root / "quality_reports" / f"{video_id}.json"
    frame_dir = root / "frames" / video_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    lock = PortableFileLock(root / "checkpoints" / f"{video_id}.lock")
    try:
        if not lock.acquire():
            raise ValueError("This video already has an active extraction process.")
        checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {}
        if checkpoint and (checkpoint.get("video_hash") != video_hash or checkpoint.get("profile_hash") != profile_hash):
            raise ValueError("Source/profile changed. Use a new video ID/output version; never mix labels across calibration versions.")
        if checkpoint.get("complete") and report_path.exists():
            return {**json.loads(report_path.read_text()), "resumed": True, "already_complete": True}
        if checkpoint and not raw_path.exists():
            raise ValueError("Checkpoint has no corresponding raw file. Restore committed artifacts before resuming.")
        if raw_path.exists() and not checkpoint:
            raise ValueError("Raw output exists without checkpoint. Refusing to overwrite untracked annotations.")
        extractor = Extractor(profile, profile_path.parent)
        previous = checkpoint.get("previous_state")
        index = int(checkpoint.get("last_frame_index", -1))
        start_pts = checkpoint.get("last_source_pts_ms")
        processed = 0
        stopped = False
        atomic_json(root / "video_metadata" / f"{video_id}.json", {**metadata, "video_id": video_id, "path": str(video.resolve()), "content_hash": video_hash, "profile_hash": profile_hash, "rights_confirmed": rights_confirmed, "synthetic_fixture": bool(profile.get("synthetic_fixture")), "status": "unverified"})
        with raw_path.open("r+b" if raw_path.exists() else "w+b") as output, av.open(str(video)) as container:
            offset = int(checkpoint.get("committed_bytes", 0))
            if output.seek(0, 2) < offset:
                raise ValueError("Raw file is shorter than its committed checkpoint.")
            output.truncate(offset)
            output.seek(offset)
            stream = container.streams.video[0]
            if start_pts is not None:
                container.seek(max(0, int(start_pts/1000/float(stream.time_base))), stream=stream, backward=True)
            def commit(complete=False):
                output.flush()
                os.fsync(output.fileno())
                atomic_json(checkpoint_path, {"video_hash": video_hash, "profile_hash": profile_hash, "last_frame_index": index,
                    "last_source_pts_ms": previous["source_timestamp_ms"] if previous else None,
                    "committed_bytes": output.tell(), "previous_state": previous, "complete": complete})
            for frame in container.decode(stream):
                if frame.pts is None or not frame.time_base:
                    commit()
                    raise ValueError("Frame has no PTS. Timing cannot be inferred from frame index.")
                pts = float(frame.pts*frame.time_base)*1000
                if start_pts is not None and pts <= start_pts + 1e-7:
                    continue
                if previous and pts <= previous["source_timestamp_ms"]:
                    commit()
                    raise ValueError("Non-increasing PTS encountered; source needs temporal review.")
                index += 1
                image = frame.to_ndarray(format="bgr24")
                relative_frame = None
                if save_frames:
                    image_path = frame_dir / f"{index:09d}_{round(pts*1000):012d}.jpg"
                    if not image_path.exists() and not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                        raise OSError(f"Could not write {image_path}")
                    relative_frame = str(image_path.relative_to(root))
                sample = empty_sample(video_id, session_id, pts, index, profile, relative_frame)
                sample["video_sha256"], sample["profile_sha256"] = video_hash, profile_hash
                extractor.read(image, sample)
                temporal_events(previous, sample)
                output.write((json.dumps(sample, ensure_ascii=False, allow_nan=False)+"\n").encode())
                previous = sample
                processed += 1
                if processed % 120 == 0:
                    commit()
                    if on_progress:
                        on_progress(min(99, pts/max(metadata["duration_seconds"]*1000, 1)*100), f"Decoded {index+1} source frames; checkpoint saved")
                if max_frames and processed >= max_frames:
                    stopped = True
                    break
            commit(complete=not stopped)
        report = diagnostics(raw_path)
        report.update(video_id=video_id, content_hash=video_hash, profile_hash=profile_hash, processing_completed=not stopped,
            metadata=metadata, raw_path=str(raw_path.resolve()), raw_sha256=digest(raw_path), resumed=bool(checkpoint), frames_this_run=processed)
        if not stopped:
            report["parquet_roundtrip"] = write_parquet(root / "controller_raw" / f"{video_id}.parquet", read_jsonl(raw_path))
        atomic_json(report_path, report)
        return report
    finally:
        lock.close()


def calibrate(video: Path, spec_path: Path, root: Path, name: str, seconds: float, reviewer: str) -> dict:
    init_workspace(root)
    name = safe_id(name)
    spec = json.loads(spec_path.read_text())
    image, pts = frame_at(video, seconds)
    region = crop(image, spec["roi"])
    if region is None:
        raise ValueError("Controller ROI is outside the real source frame.")
    anchor_roi = spec.get("anchor_roi")
    if not anchor_roi:
        raise ValueError("Provide an anchor_roi relative to the overlay, selecting a distinctive STATIC region.")
    anchor = crop(region, anchor_roi)
    if anchor is None or float(np.std(anchor)) < 3:
        raise ValueError("Anchor region is invalid or featureless.")
    anchor_path = root / "controller_profiles" / f"{name}-anchor.png"
    cv2.imwrite(str(anchor_path), anchor)
    evidence_path = root / "controller_profiles" / f"{name}-evidence.png"
    cv2.imwrite(str(evidence_path), image)
    spec.update(id=name, calibrated=True, anchor={"template_path": anchor_path.name, "offset": anchor_roi[:2], "min_score": .92, "scales": spec.get("scales", [1.0])},
        calibration_evidence={"reviewer": reviewer, "video_sha256": digest(video), "frame_sha256": digest(evidence_path), "timestamp_ms": pts, "frame_path": str(evidence_path.resolve())})
    validate_profile(spec)
    profile_path = root / "controller_profiles" / f"{name}.json"
    test = Extractor(spec, profile_path.parent).read(image, empty_sample(name, "calibration", pts, 0, spec, str(evidence_path)))
    if not test["validity_mask"]["overlay"]:
        raise ValueError("Calibration cannot re-find its own source anchor.")
    if any(test.get(a) is None for a in AXES):
        raise ValueError("Both analog markers and their amplitude evidence must be readable on this frame before promoting this profile.")
    atomic_json(profile_path, spec)
    return {"profile_path": str(profile_path.resolve()), "calibration_evidence": spec["calibration_evidence"], "quality_certified": False, "note": "Calibration is not an independent accuracy test; verify pressed/released states with a manual holdout."}


def annotate(video: Path, video_id: str, states_path: Path, root: Path, seconds: float, annotator: str) -> dict:
    init_workspace(root)
    video_id = safe_id(video_id)
    labels = json.loads(states_path.read_text())
    image, pts = frame_at(video, seconds)
    filename = root / "controller_labels" / f"{video_id}-{round(pts*1000)}.png"
    cv2.imwrite(str(filename), image)
    # Source index is supplied by the annotator/exporter, never derived as t*FPS.
    if not isinstance(labels.get("frame_index"), int) or labels["frame_index"] < 0:
        raise ValueError("Manual labels require the actual decoded source frame_index.")
    sample = empty_sample(video_id, "manual-reference", pts, labels["frame_index"], labels.get("profile", {}), str(filename.relative_to(root)))
    sample["label_source"] = "manual"
    for b in BUTTONS:
        v = labels.get("button_states", {}).get(b, UNKNOWN)
        if v not in ("PRESSED", "RELEASED", UNKNOWN):
            raise ValueError(f"Invalid state for {b}")
        sample["button_states"][b] = v
        sample["validity_mask"][b] = v != UNKNOWN
    for a in AXES:
        v = labels.get(a)
        if v is not None and (not math.isfinite(float(v)) or not -1 <= float(v) <= 1):
            raise ValueError("Manual axes must be in [-1,1] or null.")
        sample[a] = v
        sample["validity_mask"][a] = v is not None
    for side in ("left", "right"):
        value = labels.get(f"{side}_trigger")
        if value is not None and not 0 <= float(value) <= 1:
            raise ValueError("Manual triggers must be in [0,1] or null.")
        sample[f"{side}_trigger"] = value
        sample[f"{side}_trigger_mode"] = labels.get(f"{side}_trigger_mode", "unknown")
        sample["validity_mask"][f"{side}_trigger"] = value is not None
    sample["button_events"] = labels.get("button_events", [])
    sample["evidence"] = {"annotator": annotator, "video_sha256": digest(video), "frame_sha256": digest(filename), "timestamp_ms": pts}
    sample["confidence"] = float(labels.get("confidence", 1))
    path = root / "controller_labels" / f"{video_id}.jsonl"
    existing = list(read_jsonl(path)) if path.exists() else []
    if any(r["timestamp_ms"] == sample["timestamp_ms"] for r in existing):
        raise ValueError("A manual label already exists at this timestamp; review it rather than silently replacing it.")
    write_jsonl(path, sorted([*existing, sample], key=lambda r: r["timestamp_ms"]))
    return {"reference_path": str(path), "timestamp_ms": pts, "frame_path": str(filename), "label_source": "manual"}


def fingerprint(video: Path, interval_seconds=5.0) -> dict:
    hashes, next_at = [], 0.0
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            pts = float(frame.pts*frame.time_base)
            if pts < next_at:
                continue
            next_at = pts + interval_seconds
            image = frame.to_ndarray(format="gray")
            if np.std(image) < 15:
                continue
            tiny = cv2.resize(image, (32,32)).astype(np.float32)
            dct = cv2.dct(tiny)[:8,:8].flatten()
            threshold = float(np.median(dct[1:]))
            bits = dct > threshold
            bits[0] = False
            hashes.append({"timestamp_ms": pts*1000, "phash": f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"})
    return {"path": str(video), "content_hash": digest(video), "samples": hashes}


def deduplicate(files: list[Path]) -> dict:
    signatures = [fingerprint(p) for p in files]
    matches = []
    for i, a in enumerate(signatures):
        for b in signatures[i+1:]:
            if a["content_hash"] == b["content_hash"]:
                matches.append({"a": a["path"], "b": b["path"], "kind": "exact_duplicate", "review_required": False})
                continue
            longest = 0
            previous = [0]*(len(b["samples"])+1)
            for x in a["samples"]:
                current = [0]*(len(b["samples"])+1)
                for k, y in enumerate(b["samples"]):
                    if (int(x["phash"],16)^int(y["phash"],16)).bit_count() <= 5:
                        current[k+1] = previous[k]+1
                        longest = max(longest,current[k+1])
                previous = current
            if longest >= 4:
                matches.append({"a": a["path"], "b": b["path"], "kind": "possible_repost", "matching_sequence_samples": longest, "review_required": True})
    return {"signatures": signatures, "matches": matches, "policy": "Conservatively group possible reposts until human review. Visual hashing alone does not prove uniqueness."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe"); p.add_argument("--video", type=Path, required=True)
    p = sub.add_parser("extract"); p.add_argument("--video", type=Path, required=True); p.add_argument("--profile", type=Path, required=True); p.add_argument("--video-id", required=True); p.add_argument("--output", type=Path, default=Path("data")); p.add_argument("--rights-confirmed", action="store_true"); p.add_argument("--max-frames", type=int); p.add_argument("--no-frames", action="store_true")
    p = sub.add_parser("calibrate"); p.add_argument("--video", type=Path, required=True); p.add_argument("--spec", type=Path, required=True); p.add_argument("--name", required=True); p.add_argument("--at", type=float, required=True); p.add_argument("--reviewer", required=True); p.add_argument("--output", type=Path, default=Path("data"))
    p = sub.add_parser("annotate"); p.add_argument("--video", type=Path, required=True); p.add_argument("--video-id", required=True); p.add_argument("--states", type=Path, required=True); p.add_argument("--at", type=float, required=True); p.add_argument("--annotator", required=True); p.add_argument("--output", type=Path, default=Path("data"))
    p = sub.add_parser("detect"); p.add_argument("--video", type=Path, required=True); p.add_argument("--profiles", type=Path, required=True); p.add_argument("--at", type=float, default=0)
    p = sub.add_parser("evaluate"); p.add_argument("--predicted", type=Path, required=True); p.add_argument("--truth", type=Path, required=True); p.add_argument("--source-frame-ms", type=float, required=True); p.add_argument("--output", type=Path, required=True); p.add_argument("--synthetic-test-only", action="store_true")
    p = sub.add_parser("export"); p.add_argument("--input", type=Path, required=True); p.add_argument("--output", type=Path, required=True); p.add_argument("--hz", type=float, default=12); p.add_argument("--source-frame-ms", type=float, default=1000/30); p.add_argument("--button-map", type=Path, default=None)
    p = sub.add_parser("split"); p.add_argument("--manifest", type=Path, required=True); p.add_argument("--output", type=Path, required=True); p.add_argument("--seed", default="framelab-v1")
    p = sub.add_parser("dedupe"); p.add_argument("--videos", type=Path, nargs="+", required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("batch"); p.add_argument("--manifest", type=Path, required=True); p.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.command == "probe": result = probe(args.video)
    elif args.command == "extract": result = extract(args.video, args.profile, args.video_id, args.output, rights_confirmed=args.rights_confirmed, max_frames=args.max_frames, save_frames=not args.no_frames)
    elif args.command == "calibrate": result = calibrate(args.video, args.spec, args.output, args.name, args.at, args.reviewer)
    elif args.command == "annotate": result = annotate(args.video, args.video_id, args.states, args.output, args.at, args.annotator)
    elif args.command == "detect":
        frame, pts = frame_at(args.video, args.at)
        candidates = []
        for p in args.profiles.glob("*.json"):
            profile = json.loads(p.read_text())
            if not profile.get("calibrated"): continue
            box, score = OverlayDetector(profile, p.parent).locate(frame)
            if box: candidates.append({"layout": profile.get("layout"), "profile": str(p), "bbox": box, "score": score})
        result = {"timestamp_ms": pts, "matches": sorted(candidates, key=lambda v: -v["score"]), "status": "candidate_matches_require_review" if candidates else "UNKNOWN"}
    elif args.command == "evaluate":
        result = evaluate(args.predicted, args.truth, args.source_frame_ms, args.synthetic_test_only)
        atomic_json(args.output, result)
    elif args.command == "export":
        args.output.mkdir(parents=True, exist_ok=True)
        result = export_episode(align_gameplay(args.input, args.source_frame_ms), args.output,
                                button_map=load_button_map(args.button_map), hz=args.hz)
    elif args.command == "split":
        manifest = json.loads(args.manifest.read_text())
        result = split_manifest(manifest.get("sources", []), args.seed)
        result["skill_coverage"] = validate_segments(manifest.get("segments", []))
        atomic_json(args.output, result)
    elif args.command == "dedupe":
        result = deduplicate(args.videos); atomic_json(args.output, result)
    elif args.command == "batch":
        tasks = json.loads(args.manifest.read_text()).get("tasks", [])
        result = {"tasks": []}
        for task in tasks:
            for attempt in range(3):
                try:
                    value = extract(Path(task["video"]), Path(task["profile"]), task["video_id"], args.output, rights_confirmed=bool(task.get("rights_confirmed")))
                    result["tasks"].append({"video_id": task["video_id"], "attempts": attempt+1, "report": value})
                    break
                except Exception as exc:
                    if attempt == 2: result["tasks"].append({"video_id": task["video_id"], "error": str(exc), "attempts": 3})
                    else: time.sleep(2**attempt)
            atomic_json(args.output / "quality_reports" / "batch.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": str(exc), "verified_clean_hours": 0}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
