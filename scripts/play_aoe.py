"""Run a NitroGen policy on Age of Empires 1 (Empiresx.exe).

``scripts/play.py`` drives a *virtual Xbox gamepad*; AoE1 has no controller
support, so this runner uses :class:`nitrogen.aoe_env.AoEEnv` (mouse + keyboard
injection) instead.  The policy itself is unchanged.

Differences from ``play.py``:
* only a prefix of each predicted action chunk is executed before the next
  observation (receding horizon) -- the model predicts 16 actions aimed at a
  ~60 Hz gamepad stream, an RTS runs at 5-15 Hz;
* input is only sent while the AoE window is foreground (keys/mouse sent into
  another app are silently swallowed by the game);
* every step is also written as a JPEG, so the evidence survives a hard kill
  (``cv2.VideoWriter``/PyAV only finalise the mp4 on clean close).

Example
-------
    python scripts/play_aoe.py --port 5555 --fps 8 --exec 3 --duration 90
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from nitrogen.aoe_env import AoEEnv
from nitrogen.actions import zero_action
from nitrogen.fc_env import foreground_title
from nitrogen.inference_client import ModelClient
from nitrogen.inference_viz import VideoRecorder, create_viz
from nitrogen.shared import BUTTON_ACTION_TOKENS, PATH_REPO

parser = argparse.ArgumentParser(description="NitroGen x Age of Empires")
parser.add_argument("--title", default="Age of Empires", help="window title substring")
parser.add_argument("--exe", default="Empiresx.exe")
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--fps", type=float, default=8.0, help="env steps per second")
parser.add_argument("--exec", type=int, default=3, help="actions executed per model call")
parser.add_argument("--duration", type=float, default=90.0, help="seconds (0 = unlimited)")
parser.add_argument("--mouse-mode", default="absolute", choices=["absolute", "velocity"])
parser.add_argument("--allow-menu", action="store_true")
parser.add_argument("--capture", default="auto", choices=["auto", "dxcam", "pil"])
parser.add_argument("--save-frames", action="store_true", default=True)
parser.add_argument("--out", default=None)
args = parser.parse_args()

BUTTON_PRESS_THRES = 0.5


def decode_actions(pred: dict, allow_menu: bool) -> list[dict]:
    """Model output -> AoE action dicts.

    ``nitrogen.actions.actions_from_prediction`` is shared with the pad runners,
    but its zero-action template omits the four RIGHT_* tokens that
    BUTTON_ACTION_TOKENS carries (RIGHT_BOTTOM/LEFT/RIGHT/UP), which would raise
    KeyError; those tokens have no AoE meaning, so they are skipped here.
    """
    j_left, j_right, buttons = pred["j_left"], pred["j_right"], pred["buttons"]
    j_left = np.atleast_2d(np.asarray(j_left))
    j_right = np.atleast_2d(np.asarray(j_right))
    buttons = np.atleast_2d(np.asarray(buttons))
    assert len(buttons) == len(j_left) == len(j_right), "mismatched action lengths"

    out = []
    for i in range(len(buttons)):
        act = zero_action()
        act["AXIS_LEFTX"] = np.array([int(j_left[i][0] * 32767)], dtype=np.long)
        act["AXIS_LEFTY"] = np.array([int(j_left[i][1] * 32767)], dtype=np.long)
        act["AXIS_RIGHTX"] = np.array([int(j_right[i][0] * 32767)], dtype=np.long)
        act["AXIS_RIGHTY"] = np.array([int(j_right[i][1] * 32767)], dtype=np.long)
        for name, value in zip(BUTTON_ACTION_TOKENS, buttons[i]):
            if name not in act:
                continue
            if "TRIGGER" in name:
                act[name] = np.array([value * 255], dtype=np.long)
            else:
                act[name] = 1 if value > BUTTON_PRESS_THRES else 0
        if not allow_menu:
            act["START"] = 0
            act["BACK"] = 0
            act["GUIDE"] = 0
        out.append(act)
    return out


def to_model_input(obs: np.ndarray) -> np.ndarray:
    if obs.shape[0] == 256 and obs.shape[1] == 256:
        return obs
    return cv2.resize(obs, (256, 256), interpolation=cv2.INTER_AREA)


policy = ModelClient(port=args.port)
policy.reset()
info = policy.info()
ckpt_name = Path(info["ckpt_path"]).stem
print(f"[play] checkpoint={ckpt_name} info={info}")

out_dir = Path(args.out) if args.out else (PATH_REPO / "out_aoe" / ckpt_name)
out_dir.mkdir(parents=True, exist_ok=True)
frames_dir = out_dir / "frames"
frames_dir.mkdir(exist_ok=True)
run_id = time.strftime("%Y%m%d_%H%M%S")
vid_debug = out_dir / f"{run_id}_DEBUG.mp4"
vid_clean = out_dir / f"{run_id}_CLEAN.mp4"
log_path = out_dir / f"{run_id}_ACTIONS.jsonl"
print(f"[play] output dir: {out_dir}")

env = AoEEnv(
    title_substr=args.title,
    exe=args.exe,
    fps=args.fps,
    mouse_mode=args.mouse_mode,
    allow_menu=args.allow_menu,
    capture=args.capture,
)
env.focus()
obs = to_model_input(env.render())

step_count = 0
deadline = None if args.duration <= 0 else time.time() + args.duration
t_start = time.time()
calls = 0
last_focus_attempt = 0.0
try:
    with VideoRecorder(str(vid_debug), fps=max(4, int(args.fps)), crf=32, preset="medium") as dbg, \
         VideoRecorder(str(vid_clean), fps=max(4, int(args.fps)), crf=28, preset="medium") as clean:
        while True:
            if deadline is not None and time.time() > deadline:
                print("[play] duration reached")
                break

            if not env.is_foreground():
                # The game ignores input while unfocused; sending keys would hit
                # whatever app is in front instead.  Try to reclaim the foreground
                # (at most every 2 s so an actively-used machine is not yanked
                # around), otherwise wait.
                env.stats["unfocused"] += 1
                now = time.time()
                if now - last_focus_attempt > 2.0:
                    last_focus_attempt = now
                    env.focus()
                    if env.stats["unfocused"] % 20 == 1:
                        print(f"[play] unfocused ({foreground_title()!r}); refocusing the game")
                time.sleep(0.5)
                continue

            t0 = time.perf_counter()
            pred = policy.predict(obs)
            infer_s = time.perf_counter() - t0
            actions = decode_actions(pred, args.allow_menu)
            calls += 1

            for i, action in enumerate(actions[: args.exec]):
                obs, _, _, _, step_info = env.step(action)
                obs256 = to_model_input(obs)
                frame = np.array(obs)

                viz = create_viz(
                    cv2.resize(frame, (1280, int(1280 * frame.shape[0] / frame.shape[1]))),
                    i,
                    np.atleast_2d(pred["j_left"]),
                    np.atleast_2d(pred["j_right"]),
                    np.atleast_2d(pred["buttons"]),
                    token_set=BUTTON_ACTION_TOKENS,
                )
                dbg.add_frame(viz)
                clean.add_frame(frame)
                if args.save_frames:
                    cv2.imwrite(str(frames_dir / f"{step_count:06d}_{i}.jpg"),
                                cv2.cvtColor(obs256, cv2.COLOR_RGB2BGR))

                record = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in action.items()}
                record.update(step=step_count, substep=i, infer_s=round(infer_s, 3), **step_info)
                with open(log_path, "a", newline="\n") as fh:
                    json.dump(record, fh)
                    fh.write("\n")

            step_count += 1
            if step_count % 5 == 0:
                held = [k for k, v in actions[0].items() if isinstance(v, int) and v]
                print(f"[play] step={step_count} t={time.time() - t_start:5.1f}s infer={infer_s:.3f}s "
                      f"cursor={step_info['cursor']} held={held} stats={env.stats}")
finally:
    env.close()

elapsed = time.time() - t_start
print(f"[play] done: {step_count} obs steps, {calls} model calls in {elapsed:.1f}s "
      f"({calls / max(elapsed, 1e-9):.2f} calls/s, {step_count / max(elapsed, 1e-9):.2f} steps/s)")
print(f"[play] input stats: {env.stats}")
print(f"[play] video: {vid_clean}")
print(f"[play] log:   {log_path}")
