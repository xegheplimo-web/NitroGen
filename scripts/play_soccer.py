"""Drive Open Soccer (browser game on 127.0.0.1) with a NitroGen policy or a scripted baseline.

Examples
--------
Scripted baseline (proves capture -> input -> engine state, no model needed):
    python scripts/play_soccer.py --policy scripted --seconds 60

NitroGen zero-shot (needs scripts/serve.py running on :5555):
    python scripts/play_soccer.py --policy nitrogen --seconds 300

Safety: this runner only ever talks to a local page over CDP. It never opens a handle to,
injects into, or sends OS-level input to any other game process.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# The repo ships no nitrogen/__init__.py (namespace package); make the repo root importable no
# matter which interpreter/working dir launches this script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nitrogen.shared import BUTTON_ACTION_TOKENS, PATH_REPO  # noqa: E402
from nitrogen.soccer_env import (  # noqa: E402
    CDPPage,
    DxcamCapture,
    EpisodeLogger,
    KeyboardAdapter,
    ensure_match,
    find_window,
)

parser = argparse.ArgumentParser(description="Play Open Soccer with NitroGen / scripted policy")
parser.add_argument("--policy", choices=["nitrogen", "scripted"], default="scripted")
parser.add_argument("--url-substr", default="127.0.0.1:5180", help="URL fragment of the game tab")
parser.add_argument("--cdp", default="http://127.0.0.1:9222", help="Chrome DevTools endpoint")
parser.add_argument("--title", default="World Cup 2026", help="Window title fragment used for capture")
parser.add_argument("--port", type=int, default=5555, help="NitroGen model server port")
parser.add_argument("--fps", type=int, default=15, help="Control loop rate")
parser.add_argument("--source", choices=["cdp", "dxcam"], default="cdp",
                    help="Pixels from CDP screenshots (occlusion-proof) or desktop duplication")
parser.add_argument("--seconds", type=float, default=60.0, help="Episode length")
parser.add_argument("--out", default=None, help="Output dir (default: out/soccer/<stamp>)")
parser.add_argument("--dry-run", action="store_true", help="Predict only; do not send any input")
parser.add_argument("--no-autostart", action="store_true", help="Do not drive the menus into a match")
parser.add_argument("--reload", action="store_true", help="Reload the page first (fresh boot; use for repeat visits)")
parser.add_argument("--record", action="store_true", help="Write an mp4 of the captured frames")
args = parser.parse_args()

STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(args.out) if args.out else (PATH_REPO / "out" / "soccer" / STAMP)
OUT.mkdir(parents=True, exist_ok=True)

from nitrogen.actions import (  # noqa: E402  shared with the FC Online runner
    BUTTON_PRESS_THRES,
    actions_from_prediction,
    scripted_actions,
    zero_action,
)


def main() -> int:
    page = CDPPage(cdp_http=args.cdp, url_substr=args.url_substr)
    page.connect()
    page.bring_to_front()
    print(f"[cdp] attached to {page.target.get('url')}")

    if args.reload:
        page.call("Page.reload", ignoreCache=False)
        time.sleep(5.0)
        page.bring_to_front()
        print("[page] reloaded")

    if not args.no_autostart:
        st0 = ensure_match(page)
        print(f"[match] live: {st0.get('teams')} clock={st0.get('clock')} score={st0.get('score')}")

    win = None
    cap = None
    clip = None
    if args.source == "cdp":
        rect = page.canvas_rect()
        if rect:
            clip = {"x": rect["x"], "y": rect["y"], "width": rect["w"], "height": rect["h"]}
        print(f"[capture] in-page canvas -> 256x256 (canvas rect={rect}); CDP screenshot fallback available")
        grab = lambda: page.obs_256()  # noqa: E731
    else:
        win = find_window(args.title)
        print(f"[capture] window {win['title']!r} rect={win['rect']}")
        cap = DxcamCapture(win["rect"], fps=args.fps)
        grab = cap.grab

    adapter = KeyboardAdapter(page)
    log = EpisodeLogger(OUT / "episode.jsonl")

    policy = None
    downsample = 1
    if args.policy == "nitrogen":
        from nitrogen.inference_client import ModelClient

        policy = ModelClient(port=args.port)
        info = policy.info()
        policy.reset()
        downsample = info.get("action_downsample_ratio", 1)
        print(f"[policy] nitroGen ckpt={info.get('ckpt_path')} game={info.get('selected_game')} "
              f"ds={downsample} ctx={info.get('context_length')} cfg={info.get('cfg_scale')}")

    writer = None
    frame_times: list[float] = []
    predict_times: list[float] = []
    states: list[dict] = []
    actions_applied = 0
    chunk_size = 0
    t0 = time.time()
    step = 0
    try:
        while True:
            loop_start = time.perf_counter()
            elapsed = time.time() - t0
            if elapsed >= args.seconds:
                break

            frame = grab()
            frame_mean = float(frame.mean())
            # obs_256 (cdp) already decodes to BGR; dxcam delivers RGB.
            bgr = frame if args.source == "cdp" else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            p0 = time.perf_counter()
            if policy is None:
                acts = scripted_actions(elapsed)
            else:
                acts = actions_from_prediction(policy.predict(to_pil(frame)))
            p1 = time.perf_counter()
            predict_times.append(p1 - p0)

            n_actions = max(1, len(acts))
            chunk_size = n_actions
            budget = n_actions / max(args.fps, 1)
            if args.record:
                if writer is None:
                    h, w = bgr.shape[:2]
                    writer = cv2.VideoWriter(str(OUT / "episode.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                # A chunked policy yields one observation per chunk: repeat the frame once per
                # action so the recording plays back at real speed instead of collapsing to seconds.
                for _ in range(n_actions):
                    writer.write(bgr)
            if not args.dry_run:
                for act in acts:
                    adapter.apply(act)
                    actions_applied += 1
                    time.sleep(max(0.0, budget / n_actions - 0.002))
            else:
                adapter.desired_keys(acts[0])

            # Read the oracle on every control chunk: it costs ~0.3 ms and a dense series is what
            # makes pass/loss detection trustworthy (sparse sampling misses possession changes).
            st = page.state()
            if st is not None:
                states.append(st)
            log.log(t=round(elapsed, 3), step=step, keys=sorted(adapter._held), state=st,
                    predict_ms=round((p1 - p0) * 1000, 1), frame_mean=round(frame_mean, 2),
                    frame_shape=list(frame.shape))

            step += 1
            frame_times.append(time.perf_counter() - loop_start)
            sleep_left = budget - (time.perf_counter() - loop_start)
            if sleep_left > 0:
                time.sleep(sleep_left)
    finally:
        adapter.release_all()
        if cap is not None:
            cap.close()
        log.close()
        if writer is not None:
            writer.release()

    summary = {
        "policy": args.policy,
        "seconds": round(time.time() - t0, 2),
        "steps": step,
        "dry_run": args.dry_run,
        "loop_hz": round(len(frame_times) / max(sum(frame_times), 1e-6), 2),
        "obs_hz": round(step / max(time.time() - t0, 1e-6), 2),
        "actions_applied": actions_applied,
        "action_hz": round(actions_applied / max(time.time() - t0, 1e-6), 2),
        "chunk_size": chunk_size,
        "target_fps": args.fps,
        "predict_ms": {
            "p50": round(float(np.percentile(predict_times, 50)) * 1000, 1) if predict_times else None,
            "p95": round(float(np.percentile(predict_times, 95)) * 1000, 1) if predict_times else None,
        },
        "states_captured": len(states),
        "first_state": states[0] if states else None,
        "last_state": states[-1] if states else None,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[out] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())