"""Evaluate a bot run without touching the game: action-side metrics + optional HUD OCR.

Per the BC-v2 plan (agent/PLAN_FC_V2.md, M1) the acceptance oracle must read EVIDENCE, not the model's
own commands. This script produces:

1. Action timeline metrics from `episode.jsonl` (frames, effective fps, stick/button usage).
2. "Stuck" detection: consecutive frames with no stick input and no button press (>= --stuck-seconds)
   measured in ACTIVE time (inter-frame gaps > 3x median cadence = capture pauses, excluded), so
   occlusion pauses never inflate a streak into a false "stuck". A stuck streak is a hard fail item in
   the DONE criteria ("không đứng kẹt >10 s liên tục").
3. Command counts (rising edges per button) -- these are model OUTPUT counts, NOT verified match events.
   Verified events (passes/shots) require video evidence and are reported separately once the ball
   tracker lands; never label a command as a completed pass.

If `hud/` snapshots exist (recorded by play_bc_pad.py --hud-every), OCRs them (Windows OCR) and extracts
a clock/score timeline. Calibration report only: verify against a human-labelled sample before trusting.

    python agent/eval_run.py --dir out/fc/play15
    python agent/eval_run.py --dir out/fc/play15 --hud        # + OCR the hud/ snapshots
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

BUTTONS = ["EAST", "WEST", "NORTH", "SOUTH", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_TRIGGER", "RIGHT_TRIGGER"]


def load_actions(run: Path) -> list[dict]:
    rows = []
    with open(run / "episode.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def action_metrics(rows: list[dict], stuck_s: float) -> dict:
    n = len(rows)
    if n == 0:
        return {"frames": 0}
    t_end = rows[-1]["t"]
    fps = n / t_end if t_end > 0 else 0.0

    # Stuck/idle must be measured in ACTIVE time. Occlusion pauses (capture guard pauses the
    # bot) leave no frames between sparse frame timestamps but drag the run-level fps down
    # (run_20261101: fps 1.82 vs ~8 fps in active segments), which inflated a 45-frame idle
    # streak into a false "24.7 s stuck". Count an inter-frame gap toward idle only when the
    # cadence was normal (<= 3x median gap); gaps above that are capture pauses.
    dts = [b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if b["t"] > a["t"]]
    gap_cap = max(0.5, 3.0 * statistics.median(dts)) if dts else 0.5
    active_seconds = sum(d for d in dts if d <= gap_cap)

    btn = Counter()
    stick_on = 0
    idle_frames = 0
    idle_active = 0.0
    idle_max = 0.0
    idle_max_at = 0.0
    stuck: list[dict] = []
    streak_start_t = 0.0
    presses = Counter()
    prev_btn: set[str] = set()
    prev_t = None

    for r in rows:
        bs = set(r.get("buttons") or [])
        for b in bs:
            btn[b] += 1
        for b in bs - prev_btn:
            presses[b] += 1
        prev_btn = bs

        lx, ly = float(r.get("lx", 0)), float(r.get("ly", 0))
        moving = abs(lx) > 0.05 or abs(ly) > 0.05
        if moving:
            stick_on += 1

        dt = (r["t"] - prev_t) if prev_t is not None else 0.0
        prev_t = r["t"]
        if not moving and not bs:
            if idle_frames == 0:
                streak_start_t = r["t"]
            idle_frames += 1
            if dt <= gap_cap:
                idle_active += dt
            if idle_active > idle_max:
                idle_max = idle_active
                idle_max_at = streak_start_t
        else:
            if idle_active >= stuck_s:
                stuck.append({"start": round(streak_start_t, 1), "seconds": round(idle_active, 1), "frames": idle_frames})
            idle_frames = 0
            idle_active = 0.0
            streak_start_t = 0.0
    if idle_active >= stuck_s:
        stuck.append({"start": round(streak_start_t, 1), "seconds": round(idle_active, 1), "frames": idle_frames})

    # segment stats: fraction of frames with each "mode"
    return {
        "frames": n,
        "seconds": round(t_end, 1),
        "fps_effective": round(fps, 2),
        "active_seconds": round(active_seconds, 1),
        "stick_on_pct": round(100 * stick_on / n, 1),
        "mean_buttons_per_frame": round(sum(btn.values()) / n, 2),
        "buttons_pct": {b: round(100 * btn[b] / n, 1) for b in BUTTONS if btn[b]},
        "command_presses": dict(presses.most_common()),
        "idle_max_seconds": round(idle_max, 1),
        "idle_max_at": round(idle_max_at, 1),
        "stuck_events": stuck,
    }


CLOCK_RE = re.compile(r"\b(\d{1,3})[:'](\d{2})\b")
SCORE_RE = re.compile(r"\b(\d)\s*[-:]\s*(\d)\b")
# FC Online renders the scoreboard top-left; at 960px the score "0 - 0" OCRs as tokens like "00+" or "0-0".
SCORE_LOOSE_RE = re.compile(r"^[0-9OoIl]{2,3}[+.~-]?$")


def parse_score_band(lines: list[tuple[str, float, float]]) -> str | None:
    """Pick the topmost plausible score token (top-left band) -> 'a-b' or None."""
    best = None
    for text, y, x in sorted(lines, key=lambda t: t[1]):
        if y > 120:  # only the very top strip
            continue
        m = SCORE_RE.search(text)
        if m:
            return f"{m.group(1)}-{m.group(2)}"
        if best is None and SCORE_LOOSE_RE.match(text.strip()):
            digits = re.sub(r"\D", "", text)
            if len(digits) == 2:
                best = f"{digits[0]}-{digits[1]}"
    return best


async def ocr_lines(path: Path) -> list[tuple[str, float, float]]:
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage import FileAccessMode, StorageFile

    file = await StorageFile.get_file_from_path_async(str(path))
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = OcrEngine.try_create_from_language(Language("en-US")) or OcrEngine.try_create_from_user_profile_languages()
    result = await engine.recognize_async(bitmap)
    out = []
    for line in result.lines:
        words = [(w.text, w.bounding_rect) for w in line.words]
        y = sum(r.y for _, r in words) / max(len(words), 1)
        x = min(r.x for _, r in words)
        out.append((" ".join(t for t, _ in words), y, x))
    return out


def hud_timeline(run: Path) -> dict:
    import cv2

    hud = sorted((run / "hud").glob("*.jpg"))
    if not hud:
        return {"hud_frames": 0}
    samples = []
    for p in hud:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        top = img[: int(h * 0.22), :]  # HUD strip: scoreboard + clock
        top = cv2.resize(top, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        tmp = (run / "_hud_ocr.png").resolve()  # Windows OCR needs an absolute path
        cv2.imwrite(str(tmp), top)
        try:
            lines = asyncio.run(ocr_lines(tmp))
        except Exception as e:
            print(f"[hud] OCR failed on {p.name}: {type(e).__name__} {e}")
            lines = []
        text = " | ".join(t for t, _, _ in lines)
        clk = CLOCK_RE.search(text)

        # score: tight top-left band at 6x -- the 2x strip drops the tiny score digits
        band = img[: int(h * 0.07), : int(w * 0.20)]
        band = cv2.resize(band, None, fx=6.0, fy=6.0, interpolation=cv2.INTER_CUBIC)
        tmp2 = (run / "_hud_ocr_score.png").resolve()
        cv2.imwrite(str(tmp2), band)
        try:
            lines2 = asyncio.run(ocr_lines(tmp2))
        except Exception:
            lines2 = []
        sc = parse_score_band(lines2) or parse_score_band(lines)

        samples.append({
            "img": p.name,
            "clock": clk.group(0) if clk else None,
            "score": sc,
            "text": text[:200],
            "band": " | ".join(t for t, _, _ in lines2)[:80],
        })
    for tmp in (run / "_hud_ocr.png", run / "_hud_ocr_score.png"):
        if tmp.exists():
            tmp.unlink()
    clocks = [s["clock"] for s in samples if s["clock"]]
    scores = [s["score"] for s in samples if s["score"]]
    return {
        "hud_frames": len(samples),
        "clock_ok": len(clocks),
        "score_ok": len(scores),
        "score_last": scores[-1] if scores else None,
        "score_changes": len({s for i, s in enumerate(scores) if i == 0 or s != scores[i - 1]}),
        "samples_head": samples[:5],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="run directory (episode.jsonl[, summary.json, hud/])")
    ap.add_argument("--stuck-seconds", type=float, default=10.0)
    ap.add_argument("--hud", action="store_true", help="OCR hud/*.jpg snapshots if present")
    args = ap.parse_args()

    run = Path(args.dir)
    rows = load_actions(run)
    m = action_metrics(rows, args.stuck_seconds)

    summ = {}
    if (run / "summary.json").exists():
        summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        for k in ("pitch_pct", "fps"):
            if k in summ:
                m[f"summary_{k}"] = summ[k]

    print(f"== {run} ==")
    print(f"frames={m['frames']}  seconds={m['seconds']}  fps_eff={m['fps_effective']}")
    print(f"stick_on={m['stick_on_pct']}%  buttons/frame={m['mean_buttons_per_frame']}  pitch={m.get('summary_pitch_pct', '?')}%")
    print("buttons %:", m["buttons_pct"])
    print("command presses:", m["command_presses"])
    print(f"idle_max={m['idle_max_seconds']}s @t={m['idle_max_at']}s  stuck(>= {args.stuck_seconds}s): {m['stuck_events']}")

    out = {"actions": m}
    if args.hud:
        h = hud_timeline(run)
        out["hud"] = h
        print("hud:", {k: v for k, v in h.items() if k != "samples_head"})
        if h.get("samples_head"):
            for s in h["samples_head"]:
                print("  sample:", s["img"], "| clock:", s["clock"], "| score:", s["score"], "|", s["text"][:120])

    (run / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[eval] wrote {run / 'eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
