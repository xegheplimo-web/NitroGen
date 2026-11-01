"""GATE-B human-pilot capture harness (UNIFIED POLICY directive §4 P0 + §7).

Records Sếp's real FC Online session: physical XInput pad OR real keyboard
(record-only, never injected), 256x256 frames, video.mp4, radar.jsonl and the
dataset.jsonl label stream. It never runs a model, never presses pads, never
drives menus: this is the dedicated HUMAN capture lane GAP_MATRIX calls
"missing" (switch/interception/possession/passing/shooting demos), feeding the
`episode_type=human_pilot` / `label_source=HUMAN` contract.

Why a separate tool instead of record_pad.py: the directive demands a QA gate
BEFORE hours of capture ("Không thu hàng giờ khi pilot fail"). After a short
calibration window (--calibration-seconds, default 20) the harness scores the
label stream and aborts with exit 4 + pilot_qa.json when quality is already
broken:

    timestamp_skew_ms_p50/p95   |dt - 1000/fps| percentiles -- capture jitter
    drop_frame_rate             expected-vs-observed slot loss
    double_label_count          duplicate frame indices + sub-frame button bounce
    stuck_button_count          digital tokens held >= --qa-stuck-hold-s (3s)
    keyboard_vs_pad_mismatch    rows where the raw input word disagrees with
                                the emitted token list (wiring bug / worn pad)
    radar_coverage              share of frames with an ok radar row

Pass -> keep recording to --seconds; fail -> stop, write pilot_qa.json with the
fail reasons, exit 4. Everything a training/QA pass needs lands in meta.json
(session_id, argv, gate spec, context, gameplay_version verbatim).

Recorder primitives are IMPORTED, not re-implemented: input reads come from
agent/record_pad.py (read_pad/read_keyboard/parse_key_map/load_xinput/
pick_pad), capture from nitrogen/fc_env.py (DxgiCapture), occlusion guard from
agent/capture_guard.py, radar from agent/radar.py. Pure-stdlib top section (the
QA math + manifest builder) keeps the module importable/testable without the
game stack; the heavy imports happen inside main().

    python -m agent.pilot_recorder --out out/fc/dataset/pilot_attack_01 \\
        --seconds 600 --context attack --gameplay-version "FC Online 12th 30/03/2026"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import (record_pad...)

SCHEMA_VERSION = 1
EXIT_OK = 0
EXIT_ABORT = 2      # setup failed (window/pad/hook/game stack unavailable)
EXIT_QA_FAIL = 4    # calibration QA gate rejected the capture

# Tokens a human can hold. Triggers are analogue sprint/throttle -- a 3 s RT is
# normal play, so stuck detection only watches the six digital buttons.
DIGITAL_TOKENS = ("SOUTH", "EAST", "WEST", "NORTH",
                  "LEFT_SHOULDER", "RIGHT_SHOULDER")
EPISODE_TYPE = "human_pilot"
LABEL_SOURCE = "HUMAN"

# record_pad is the canonical owner of these maps; the constants below are the
# fallback copy for environments where record_pad's cv2 import is unavailable.
_BUTTON_MASK_TO_TOKEN_FALLBACK = {
    0x1000: "SOUTH", 0x2000: "EAST", 0x4000: "WEST", 0x8000: "NORTH",
    0x0100: "LEFT_SHOULDER", 0x0200: "RIGHT_SHOULDER"}
_TRIGGER_THRESHOLD_FALLBACK = 30

try:  # recorder primitives -- import, don't re-implement (directive spec)
    from record_pad import (BUTTON_MASK_TO_TOKEN, TRIGGER_THRESHOLD,  # noqa: E402
                            load_xinput, pick_pad, read_pad,
                            parse_key_map, read_keyboard)  # noqa: E402
except Exception:  # pragma: no cover - game stack absent in test envs
    BUTTON_MASK_TO_TOKEN = _BUTTON_MASK_TO_TOKEN_FALLBACK
    TRIGGER_THRESHOLD = _TRIGGER_THRESHOLD_FALLBACK
    load_xinput = pick_pad = read_pad = parse_key_map = read_keyboard = None

# Key names the record_fc era produced in dataset.jsonl "keys": the canonical
# FO4 scheme shared with episode_finalize.py (arrows = stick, WASD/QEZC =
# action buttons).
KEY_NAME_TO_TOKEN = {
    "KeyS": "SOUTH", "KeyD": "EAST", "KeyA": "WEST", "KeyW": "NORTH",
    "KeyQ": "LEFT_SHOULDER", "KeyZ": "RIGHT_SHOULDER",
    "KeyC": "LEFT_TRIGGER", "KeyE": "RIGHT_TRIGGER"}


@dataclass
class PilotQAConfig:
    """Calibration QA thresholds. Defaults are calibrated for a 20 s window at
    --fps 15 (300 frames): enough for jitter/drop/bounce/stuck signatures."""
    fps: float = 15.0
    min_rows: int = 8                     # below -> QA cannot judge -> FAIL
    max_skew_ms_p95: float = 30.0         # |dt - period| p95 budget
    max_drop_frame_rate: float = 0.05     # >5% slots lost -> FAIL
    max_double_label: int = 0             # dup frame index or sub-frame bounce
    max_stuck_button: int = 0             # digital token held >= stuck_hold_s
    max_mismatch: int = 0                 # input word vs token list disagrees
    min_radar_coverage: float = 0.5       # <50% frames w/ ok radar -> FAIL
    stuck_hold_s: float = 3.0
    double_min_gap_s: float | None = None # depress re-fire gap; default 2.5x period


# ---------------------------------------------------------------- QA helpers
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pct(vals: list[float], p: float):
    """Linear-interpolation percentile (same method as round_evaluator._pct)."""
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    k = (len(xs) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(xs[int(k)], 4)
    return round(xs[f] * (c - k) + xs[c] * (k - f), 4)


def _row_tokens(row: dict) -> list:
    """The emitted label list for a row (buttons only -- the recorded label)."""
    b = row.get("buttons")
    return [t for t in b if isinstance(t, str)] if isinstance(b, list) else []


def _depress_indices(rows: list[dict], token: str) -> list[int]:
    """Row indices where `token` transitions absent -> present."""
    out, prev = [], False
    for k, r in enumerate(rows):
        on = token in _row_tokens(r)
        if on and not prev:
            out.append(k)
        prev = on
    return out


def _hold_runs(rows: list[dict], token: str) -> list[list[int]]:
    """Consecutive row-index runs where `token` is held."""
    runs, cur = [], []
    for k, r in enumerate(rows):
        if token in _row_tokens(r):
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _expected_tokens(row: dict, source: str | None,
                     vk_map: dict[int, str] | None) -> list | None:
    """What the raw input state says the labels SHOULD be (mismatch oracle).

    pad:      "raw" XInput wButtons word -> tokens + lt/rt over threshold.
    keyboard: "keys" held VK codes -> mapped tokens + lt/rt.
    Returns None when the row carries no raw evidence to check against."""
    lt = row.get("lt") if _num(row.get("lt")) else 0
    rt = row.get("rt") if _num(row.get("rt")) else 0
    if source == "pad" or (source is None and _num(row.get("raw"))):
        raw = row.get("raw")
        if not _num(raw):
            return None
        exp = [tok for mask, tok in BUTTON_MASK_TO_TOKEN.items() if raw & mask]
        if lt > TRIGGER_THRESHOLD:
            exp.append("LEFT_TRIGGER")
        if rt > TRIGGER_THRESHOLD:
            exp.append("RIGHT_TRIGGER")
        return exp
    if source == "keyboard" and vk_map is not None and isinstance(row.get("keys"), list):
        exp = []
        for vk in row["keys"]:
            tok = vk_map.get(vk) if _num(vk) else KEY_NAME_TO_TOKEN.get(vk)
            if tok:
                exp.append(tok)
        if lt > TRIGGER_THRESHOLD:
            exp.append("LEFT_TRIGGER")
        if rt > TRIGGER_THRESHOLD:
            exp.append("RIGHT_TRIGGER")
        return sorted(set(exp))
    return None


def compute_pilot_qa(rows: list[dict], radar_rows: list[dict] | None = None,
                     cfg: PilotQAConfig | None = None,
                     source: str | None = None,
                     vk_map: dict[int, str] | None = None) -> dict:
    """Score a calibration window's label stream. Pure over row dicts.

    Returns the pilot_qa.json payload: verdict PASS|FAIL, per-metric values,
    the thresholds they were judged against, and human-readable fail reasons.
    """
    cfg = cfg or PilotQAConfig()
    period_ms = 1000.0 / max(cfg.fps, 0.01)
    gap_s = cfg.double_min_gap_s if cfg.double_min_gap_s is not None \
        else 2.5 * period_ms / 1000.0

    ts = [float(r["t"]) for r in rows if _num(r.get("t"))]
    dts_ms = [(b - a) * 1000.0 for a, b in zip(ts, ts[1:])]
    skews = [abs(dt - period_ms) for dt in dts_ms]
    skew_p50, skew_p95 = _pct(skews, 50), _pct(skews, 95)
    med_dt_ms = _pct(dts_ms, 50) or period_ms

    # dropped slots: a dt of N periods means N-1 frames never arrived
    lost = sum(max(0, int(round(dt / period_ms)) - 1) for dt in dts_ms)
    drop_rate = lost / (len(rows) + lost) if rows else 1.0

    # double labels: duplicate frame indices + a token released and re-depressed
    # inside ~2.5 frame periods (edge-to-edge < 2.5 samples means the release
    # lasted <=1.5 samples -- a bounce/double-fire, not a deliberate double-tap)
    idx = [int(r["i"]) for r in rows if _num(r.get("i"))]
    dup_i = len(idx) - len(set(idx))
    bounce = 0
    for tok in DIGITAL_TOKENS:
        edges = _depress_indices(rows, tok)
        for a, b in zip(edges, edges[1:]):
            if ts[b] - ts[a] < gap_s:
                bounce += 1
    double_label = dup_i + bounce

    # stuck buttons: any digital token held continuously >= stuck_hold_s
    stuck = []
    for tok in DIGITAL_TOKENS:
        for run in _hold_runs(rows, tok):
            held_s = ts[run[-1]] - ts[run[0]] + med_dt_ms / 1000.0
            if held_s >= cfg.stuck_hold_s:
                stuck.append({"token": tok, "held_s": round(held_s, 2),
                              "t0": round(ts[run[0]], 3)})

    # input-word vs emitted-token mismatch
    mism, mism_checked = 0, 0
    for r in rows:
        exp = _expected_tokens(r, source, vk_map)
        if exp is None:
            continue
        mism_checked += 1
        if sorted(exp) != sorted(_row_tokens(r)):
            mism += 1

    # radar coverage (i-matched, ok rows only)
    radar_by_i = {r.get("i"): r for r in (radar_rows or []) if _num(r.get("i"))}
    if radar_rows is None:
        cov = None
    elif not radar_by_i:
        cov = 0.0
    else:
        ok = sum(1 for r in rows
                 if _num(r.get("i")) and (radar_by_i.get(r["i"]) or {}).get("ok"))
        cov = ok / len(rows) if rows else 0.0

    metrics = {
        "frames": len(rows),
        "window_s": round(ts[-1] - ts[0], 2) if len(ts) > 1 else 0.0,
        "timestamp_skew_ms_p50": skew_p50,
        "timestamp_skew_ms_p95": skew_p95,
        "dt_median_ms": med_dt_ms,
        "drop_frame_rate": round(drop_rate, 4),
        "drop_slots_lost": lost,
        "double_label_count": double_label,
        "double_label_dupe_i": dup_i,
        "double_label_bounce": bounce,
        "stuck_button_count": len(stuck),
        "stuck_events": stuck[:10],
        "keyboard_vs_pad_mismatch": mism,
        "mismatch_rows_checked": mism_checked,
        "radar_coverage": (round(cov, 4) if cov is not None else None),
        "radar_rows": len(radar_rows or []),
    }
    thresholds = {"min_rows": cfg.min_rows,
                  "max_skew_ms_p95": cfg.max_skew_ms_p95,
                  "max_drop_frame_rate": cfg.max_drop_frame_rate,
                  "max_double_label": cfg.max_double_label,
                  "max_stuck_button": cfg.max_stuck_button,
                  "max_mismatch": cfg.max_mismatch,
                  "min_radar_coverage": cfg.min_radar_coverage,
                  "stuck_hold_s": cfg.stuck_hold_s,
                  "double_min_gap_s": round(gap_s, 4)}
    reasons = []
    if len(rows) < cfg.min_rows:
        reasons.append(f"insufficient_frames: {len(rows)} rows < {cfg.min_rows}")
    if skew_p95 is not None and skew_p95 > cfg.max_skew_ms_p95:
        reasons.append(f"timestamp_skew_ms_p95 {skew_p95} > {cfg.max_skew_ms_p95}")
    if drop_rate > cfg.max_drop_frame_rate:
        reasons.append(f"drop_frame_rate {round(drop_rate, 4)} > {cfg.max_drop_frame_rate}")
    if double_label > cfg.max_double_label:
        reasons.append(f"double_label_count {double_label} > {cfg.max_double_label} "
                       f"(dupe_i={dup_i} bounce={bounce})")
    if len(stuck) > cfg.max_stuck_button:
        reasons.append(f"stuck_button_count {len(stuck)} > {cfg.max_stuck_button} "
                       f"({[s['token'] for s in stuck]})")
    if mism > cfg.max_mismatch:
        reasons.append(f"keyboard_vs_pad_mismatch {mism} > {cfg.max_mismatch}")
    if cov is not None and cov < cfg.min_radar_coverage:
        reasons.append(f"radar_coverage {round(cov, 4)} < {cfg.min_radar_coverage}")

    return {"schema_version": SCHEMA_VERSION,
            "verdict": "FAIL" if reasons else "PASS",
            "reasons": reasons,
            "metrics": metrics, "thresholds": thresholds,
            "fps": cfg.fps}


def qa_exit_code(report: dict) -> int:
    return EXIT_QA_FAIL if report.get("verdict") == "FAIL" else EXIT_OK


def write_pilot_qa(path: Path, report: dict) -> Path:
    """tmp + replace so a reader never sees a torn QA verdict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def build_meta(*, out: Path, args, input_meta: dict, qa: dict, frames: int,
               idle: int, pitch: int, cap_invalid: int, dur_s: float,
               guard_meta: dict | None) -> dict:
    """Session manifest. `gameplay_version` is stored verbatim (free-text per
    the CLI contract -- never normalized, that's the point of the flag)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_type": EPISODE_TYPE,
        "label_source": LABEL_SOURCE,
        "rights_status": "own",               # ledger tier A: our own recordings
        "pilot": True,
        "context": args.context,
        "gameplay_version": args.gameplay_version,   # free text, as passed
        "input_source": args.input_source,
        "input_scheme": ("xinput_pad" if args.input_source == "pad"
                         else "keyboard_polling"),
        "controller_map_version": (input_meta.get("key_map")
                                   if args.input_source == "keyboard" else "xinput_default"),
        "session_id": Path(out).name,
        "source": "pilot_recorder",
        "seconds": round(dur_s, 1), "frames": frames,
        "fps_effective": round(frames / dur_s, 2) if dur_s else 0,
        "idle_frames": idle, "pitch_frames": pitch,
        "cap_invalid_frames": cap_invalid,
        "gate": {"green_frac_min": 0.45, "dark_max": 0.12, "white_max": 0.05},
        "qa_verdict": qa.get("verdict"),
        "qa_calibration_seconds": args.calibration_seconds,
        "qa_report": "pilot_qa.json",
        "capture_guard": guard_meta,
        "xinput_dll": input_meta.get("dll_name"),
        "pad_index": input_meta.get("index"),
        "key_map": input_meta.get("key_map"),
        "keyboard_frames_seen": input_meta.get("kb_frames", 0),
        "title": args.title, "fps_target": args.fps,
        "argv": args.argv_list,
        "started": args.started,
        "runner": "agent.pilot_recorder",
    }


# -------------------------------------------------------------------- capture
def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="GATE-B human-pilot capture: real input + frames + radar + "
                    "video, with a 20 s QA gate before the long haul.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--context", default="mixed",
                    choices=["attack", "defense", "mixed"])
    ap.add_argument("--gameplay-version", default=None,
                    help="free text, stored verbatim in meta.json "
                         "(e.g. 'FC Online gameplay 12th 30/03/2026')")
    ap.add_argument("--input-source", default="pad", choices=["pad", "keyboard"])
    ap.add_argument("--pad", type=int, default=None, help="XInput index 0-3")
    ap.add_argument("--key-map", default=None, metavar="K=TOKEN,...",
                    help="keyboard only: patch record_pad's default bindings")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--calibration-seconds", type=float, default=20.0)
    ap.add_argument("--qa-max-skew-p95-ms", type=float, default=30.0)
    ap.add_argument("--qa-max-drop-rate", type=float, default=0.05)
    ap.add_argument("--qa-max-double-label", type=int, default=0)
    ap.add_argument("--qa-max-stuck-button", type=int, default=0)
    ap.add_argument("--qa-stuck-hold-s", type=float, default=3.0)
    ap.add_argument("--qa-max-mismatch", type=int, default=0)
    ap.add_argument("--qa-min-radar", type=float, default=0.5)
    ap.add_argument("--no-capture-guard", dest="capture_guard",
                    action="store_false", default=True)
    ap.add_argument("--no-video", dest="video", action="store_false", default=True,
                    help="skip video.mp4 (frames/*.jpg remain the evidence)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    args.argv_list = list(argv) if argv is not None else sys.argv[1:]
    args.started = time.strftime("%Y-%m-%dT%H:%M:%S")

    # --- lazy game-stack imports: the module stays stdlib-importable for QA
    # --- tests; a missing stack aborts the real capture, not the unit tests.
    try:
        import ctypes
        import cv2
        import numpy as np
        from nitrogen.fc_env import (DxgiCapture, find_window,
                                     foreground_title)  # noqa: E402
        from capture_guard import CaptureGuard          # noqa: E402
        from radar import extract as radar_extract      # noqa: E402
    except Exception as exc:  # pragma: no cover - needs the game env
        print(f"[abort] game stack unavailable: {exc}", flush=True)
        return EXIT_ABORT

    if args.input_source == "pad" and (load_xinput is None or read_pad is None):
        print("[abort] record_pad pad primitives unavailable", flush=True)
        return EXIT_ABORT
    if args.input_source == "keyboard" and read_keyboard is None:
        print("[abort] record_pad keyboard primitives unavailable", flush=True)
        return EXIT_ABORT

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found", flush=True)
        return EXIT_ABORT

    input_meta: dict = {}
    user32 = vk_to_token = lib = index = dll_name = None
    if args.input_source == "keyboard":
        user32 = ctypes.WinDLL("user32")
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        key_map_meta, vk_to_token = parse_key_map(args.key_map)
        input_meta["key_map"] = key_map_meta
        print(f"[pilot] input=keyboard (record-only) key_map={key_map_meta}", flush=True)
    else:
        if args.key_map:
            print("[pilot] --key-map ignored for --input-source pad", flush=True)
        lib, dll_name = load_xinput()
        index = pick_pad(lib, args.pad)
        input_meta.update(dll_name=dll_name, index=index)
        print(f"[pilot] {dll_name} pad index={index}", flush=True)

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cap = DxgiCapture(hwnd)
    guard = CaptureGuard(hwnd) if args.capture_guard else None
    qcfg = PilotQAConfig(
        fps=args.fps, max_skew_ms_p95=args.qa_max_skew_p95_ms,
        max_drop_frame_rate=args.qa_max_drop_rate,
        max_double_label=args.qa_max_double_label,
        max_stuck_button=args.qa_max_stuck_button,
        max_mismatch=args.qa_max_mismatch,
        min_radar_coverage=args.qa_min_radar,
        stuck_hold_s=args.qa_stuck_hold_s)
    print(f"[pilot] out={out} fps={args.fps} seconds={args.seconds} "
          f"context={args.context} calib={args.calibration_seconds}s "
          f"gameplay_version={args.gameplay_version!r}", flush=True)

    ds = (out / "dataset.jsonl").open("w", encoding="utf-8")
    radar_fp = (out / "radar.jsonl").open("w", encoding="utf-8")
    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(out / "video.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, (256, 256))
    n = idle = pitch = cap_invalid = kb_frames = 0
    qa: dict | None = None
    cal_rows: list[dict] = []
    cal_radar: list[dict] = []
    t0 = time.perf_counter()
    stop_file = out / ".stop"
    if stop_file.exists():
        stop_file.unlink()
    try:
        while (time.perf_counter() - t0) < args.seconds:
            if stop_file.exists():
                print("[pilot] stop requested via .stop file", flush=True)
                break
            if args.title.lower() not in foreground_title().lower():
                time.sleep(0.05)
                continue
            frame = cap.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            if guard is not None:
                g_usable, _g = guard.poll()
                if not g_usable:
                    cap_invalid += 1
                    time.sleep(0.05)
                    continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            green_dom = float(small[:, :, 1].mean()
                              - (small[:, :, 0].mean() + small[:, :, 2].mean()) / 2)
            r = small[:, :, 2].astype(np.float32)
            g = small[:, :, 1].astype(np.float32)
            b = small[:, :, 0].astype(np.float32)
            green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            white = float((small.mean(axis=2) > 200).mean())
            on_pitch = green_frac >= 0.45 and dark <= 0.12 and white <= 0.05
            pitch += 1 if on_pitch else 0

            if args.input_source == "keyboard":
                kb = read_keyboard(user32, vk_to_token)
                if kb is None:
                    tokens, lx, ly, lt, rt, raw, keys = [], 0.0, 0.0, 0, 0, 0, []
                else:
                    tokens, lx, ly, lt, rt, raw, keys = kb
                if keys:
                    kb_frames += 1
            else:
                pad = read_pad(lib, index)
                if pad is None:
                    print("[pilot] controller disconnected", flush=True)
                    break
                tokens, lx, ly, lt, rt, raw = pad
                keys = None

            n += 1
            name = f"{n:06d}.jpg"
            bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / "frames" / name), bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            if writer is not None:
                writer.write(bgr)
            row = {"i": n, "t": round(time.perf_counter() - t0, 3),
                   "t_ns": time.perf_counter_ns(),
                   "file": f"frames/{name}", "buttons": tokens,
                   "lx": round(lx, 3), "ly": round(ly, 3), "lt": lt, "rt": rt,
                   "pitch": round(green_dom, 1),
                   "green_frac": round(green_frac, 4),
                   "dark": round(dark, 4), "white": round(white, 4),
                   "raw": raw,
                   "keys": ([] if keys is None else keys)}
            ds.write(json.dumps(row) + "\n")
            ds.flush()
            rr = radar_extract(frame)
            rrow = {"i": n, "t": row["t"], "ok": rr["ok"], "n": rr["n"],
                    "blobs": rr["blobs"]}
            radar_fp.write(json.dumps(rrow) + "\n")
            radar_fp.flush()
            if qa is None:                     # calibration window: buffer for QA
                cal_rows.append(row)
                cal_radar.append(rrow)
            if not tokens and lx == 0 and ly == 0:
                idle += 1

            if qa is None and row["t"] >= args.calibration_seconds:
                qa = compute_pilot_qa(cal_rows, cal_radar, qcfg,
                                      source=args.input_source,
                                      vk_map=vk_to_token)
                write_pilot_qa(out / "pilot_qa.json", qa)
                if qa["verdict"] == "FAIL":
                    print(f"[pilot] QA gate FAIL -> abort "
                          f"({'; '.join(qa['reasons'])})", flush=True)
                    break
                print(f"[pilot] QA gate PASS "
                      f"(skew_p95={qa['metrics']['timestamp_skew_ms_p95']}ms "
                      f"drop={qa['metrics']['drop_frame_rate']} "
                      f"radar={qa['metrics']['radar_coverage']})", flush=True)
            if n % 150 == 0:
                el = time.perf_counter() - t0
                print(f"[pilot] {n} frames  {n / el:.1f} fps  last={tokens}", flush=True)
            time.sleep(max(0.0, 1.0 / args.fps
                           - (time.perf_counter() - t0) % (1.0 / args.fps)))
    except KeyboardInterrupt:
        print("\n[pilot] interrupted", flush=True)
    finally:
        ds.close()
        radar_fp.close()
        if writer is not None:
            writer.release()
        cap.close()

    dur = time.perf_counter() - t0
    if qa is None:
        # window shorter than the calibration period -- judge what we have
        qa = compute_pilot_qa(cal_rows, cal_radar, qcfg,
                              source=args.input_source, vk_map=vk_to_token)
        write_pilot_qa(out / "pilot_qa.json", qa)
    input_meta["kb_frames"] = kb_frames
    meta = build_meta(out=out, args=args, input_meta=input_meta, qa=qa,
                      frames=n, idle=idle, pitch=pitch,
                      cap_invalid=cap_invalid, dur_s=dur,
                      guard_meta=(guard.meta() if guard is not None else None))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    code = qa_exit_code(qa)
    print(json.dumps({"verdict": qa["verdict"], "reasons": qa["reasons"],
                      "frames": n, "exit": code}, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
