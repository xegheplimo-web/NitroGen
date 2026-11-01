"""Streaming JSONL/Parquet output, atomic checkpoints, PyAV stream metadata.

Adapted for T-117 from the staged ``tools/fcdata/storage.py``: ``probe()``
reads the container through PyAV directly instead of shelling out to ffprobe,
so the toolkit needs no ffmpeg/ffprobe binaries on PATH (Windows port).
The returned contract is unchanged.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Iterable, Iterator
import av
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .core import BUTTONS, AXES
except ImportError:  # run as a loose script: package dir on sys.path
    from core import BUTTONS, AXES  # type: ignore

DIRECTORIES = ("raw_videos", "video_metadata", "controller_profiles", "frames", "controller_raw", "controller_labels", "skill_segments", "dataset_train", "dataset_validation", "dataset_test", "quality_reports", "checkpoints")

def init_workspace(root: Path) -> None:
    for name in DIRECTORIES:
        (root / name).mkdir(parents=True, exist_ok=True)

def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}; resume extraction to truncate an uncommitted tail.") from exc

def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    count = 0
    with temp.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    return count

def probe(path: Path) -> dict:
    """Video stream metadata via PyAV (was an ffprobe subprocess upstream)."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        fps = float(rate) if rate else None
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        else:
            duration = (container.duration or 0) / 1_000_000
        codec = stream.codec_context.name or (stream.codec.name if stream.codec else None)
        return {"duration_seconds": duration, "width": stream.width, "height": stream.height,
                "fps": fps, "nominal_rate": str(stream.base_rate), "time_base": str(stream.time_base),
                "codec": codec, "quality_minimum_met": bool((stream.width or 0) >= 1280 and (stream.height or 0) >= 720 and fps and fps >= 30),
                "overlay_verified": False, "timing_method": "per-frame PTS, not index / FPS"}

BUTTON_STRUCT = pa.struct([(b, pa.string()) for b in BUTTONS])
VALIDITY_FIELDS = (*BUTTONS, *AXES, "left_trigger", "right_trigger", "overlay", "synchronization")
VALIDITY_STRUCT = pa.struct([(x, pa.bool_()) for x in VALIDITY_FIELDS])
EVENT = pa.struct([("button", pa.string()), ("type", pa.string()), ("timestamp_ms", pa.float64()), ("lower_bound_ms", pa.float64()), ("uncertainty_ms", pa.float64()), ("confidence", pa.float64()), ("group_id", pa.string())])
TRACE = pa.struct([("timestamp_ms", pa.float64()), ("frame_index", pa.int64()), ("button_states", BUTTON_STRUCT), *[(a, pa.float64()) for a in AXES], ("left_trigger", pa.float64()), ("right_trigger", pa.float64()), ("validity_mask", VALIDITY_STRUCT)])
SAMPLE_SCHEMA = pa.schema([
    ("video_id", pa.string()), ("session_id", pa.string()), ("timestamp_ms", pa.float64()),
    ("source_timestamp_ms", pa.float64()), ("frame_timestamp_ms", pa.float64()),
    ("frame_index", pa.int64()), ("observation_frame_index", pa.int64()), ("frame_path", pa.string()),
    ("controller_layout_id", pa.string()), ("button_states", BUTTON_STRUCT), ("button_events", pa.list_(EVENT)),
    ("motion_events", pa.list_(pa.struct([("stick", pa.string()), ("type", pa.string()), ("timestamp_ms", pa.float64()), ("delta", pa.float64())]))),
    *[(a, pa.float64()) for a in AXES],
    *[(f"{side}_stick_{f}", pa.float64()) for side in ("left", "right") for f in ("angle", "magnitude")],
    ("left_stick_neutral", pa.bool_()), ("right_stick_neutral", pa.bool_()),
    ("left_trigger", pa.float64()), ("right_trigger", pa.float64()),
    ("left_trigger_mode", pa.string()), ("right_trigger_mode", pa.string()),
    ("skill_tags", pa.list_(pa.string())), ("label_source", pa.string()), ("confidence", pa.float64()),
    ("field_confidence", pa.map_(pa.string(), pa.float64())), ("validity_mask", VALIDITY_STRUCT),
    ("mapping_version", pa.string()), ("video_sha256", pa.string()), ("profile_sha256", pa.string()),
    ("overlay_delay_ms", pa.float64()), ("overlay_bbox", pa.list_(pa.int64())),
    ("tracking_reason", pa.string()), ("action_trace", pa.list_(TRACE)),
    ("window_start_ms", pa.float64()), ("window_end_ms", pa.float64()),
])

def write_parquet(path: Path, rows: Iterable[dict], batch_size: int = 1024) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    count, batch = 0, []
    with pq.ParquetWriter(temp, SAMPLE_SCHEMA, compression="zstd") as writer:
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=SAMPLE_SCHEMA))
                count += len(batch)
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SAMPLE_SCHEMA))
            count += len(batch)
    metadata = pq.read_metadata(temp)
    if metadata.num_rows != count:
        raise ValueError("Parquet row-count verification failed.")
    os.replace(temp, path)
    # Read every row group back; check required typed columns, not only a file extension.
    file = pq.ParquetFile(path)
    read_count = 0
    for group in file.iter_batches(batch_size=batch_size):
        read_count += len(group)
        for row in group.to_pylist():
            if row["video_id"] is None or row["timestamp_ms"] is None:
                raise ValueError("Missing required source/timestamp after Parquet round-trip.")
    return {"rows_written": count, "rows_read_back": read_count, "roundtrip_passed": count == read_count}
