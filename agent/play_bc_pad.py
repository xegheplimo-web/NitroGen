"""Play the behaviour-cloned policy on FC Online through a virtual Xbox 360 pad (ViGEmBus).

Why a pad and not keys: FC Online (XIGNCODE3) ignores synthetic keyboard input entirely -- SendInput,
keybd_event and PostMessage all measured at the idle noise floor and Escape never opened the pause menu.
A ViGEmBus pad is a kernel-level HID device, the game accepts it (START toggled the pause menu on demand),
so the policy drives the pad instead.

Never presses START/BACK/GUIDE/thumb clicks: a stray START would open the pause menu mid-match. Only the
eight gameplay buttons the recorder could produce plus the left stick are used -- plus, in the non-pitch
branch, the PhaseSkipper's verified B presses to advance waiting screens (entrance/halftime/replays).

Logging (schema v2, everything a later training/debug pass needs):
  <record>/meta.json      config + policy sha256 + gate spec + argv
  <record>/episode.jsonl  per frame: index i, t, buttons pressed, lt/rt, lx/ly, gate, latency
  <record>/probs.jsonl    per frame: all 21 sigmoid probs + raw (pre-deadzone) stick values
  <record>/frames/NNNNNN.jpg  the exact 256x256 the model saw (i matches the file number)
  <record>/hud/*.jpg      full-res HUD snapshots every --hud-every seconds (OCR clock/score)
  <record>/phases/*.jpg + phase_log.jsonl  what the phase skipper did and why (never training labels)
  <record>/video.mp4      convenience replay (JPEGs are the crash-safe evidence)

    python agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt --seconds 90 --record out/fc/pad_run1
    python agent/play_bc_pad.py --policy out/fc/bc/policy_s3.pt --seconds 20 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import vgamepad as vg

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS  # noqa: E402
from agent.stage_timings import StageTimer  # noqa: E402

try:  # keep the runner usable even if the phase helper cannot be imported
    from phase_skip import PhaseSkipper  # noqa: E402
except Exception:  # pragma: no cover
    PhaseSkipper = None

try:  # realtime occlusion guard: another window covering the game = contaminated capture (D-23)
    from capture_guard import CaptureGuard  # noqa: E402
except Exception:  # pragma: no cover
    CaptureGuard = None

try:  # radar minimap -> low-dim blob state for logging/aux supervision (research_upgrade §3)
    from radar import extract as radar_extract, BallPicker, crop_radar
except Exception:  # pragma: no cover
    radar_extract = BallPicker = None

try:  # rule layer: LB player-switch when the radar marker sits far from the ball (job kb5)
    from defense_controller import DefenseConfig, DefenseController
except Exception:  # pragma: no cover
    DefenseConfig = DefenseController = None

try:  # T-122: set-piece FSM + the per-tick arbiter between setpiece/defense/BC
    from setpiece_controller import SetPieceController
    from rule_overlay import OverlayConfig, RuleOverlay, resolve_overlay_mode
except Exception:  # pragma: no cover
    SetPieceController = OverlayConfig = RuleOverlay = resolve_overlay_mode = None

try:  # T-125: radar-driven lstick lane — movement steers, BC keeps buttons
    from movement_controller import MovementConfig, MovementController
except Exception:  # pragma: no cover
    MovementConfig = MovementController = None

try:  # functional core: probs + radar + clock -> pad command (FC-P0; pure, no I/O)
    from play_core import CoreConfig, PlayCore
except Exception:  # pragma: no cover
    CoreConfig = PlayCore = None

from blind_gate import blind_tick

try:  # T-130: windowed GRU-BC policy — the sequence-based button source (--policy-kind)
    from gru_live import GruLivePolicy, load_gru_meta, resolve_policy_kind
except Exception:  # pragma: no cover - module mode (`-m agent.play_bc_pad`)
    try:
        from agent.gru_live import GruLivePolicy, load_gru_meta, resolve_policy_kind
    except Exception:
        GruLivePolicy = load_gru_meta = resolve_policy_kind = None

try:  # T-128: validated per-button threshold file (--button-thresholds)
    from button_thresholds import ThresholdError, load as load_bt_file
except Exception:  # pragma: no cover - module mode (`-m agent.play_bc_pad`)
    try:
        from agent.button_thresholds import ThresholdError, load as load_bt_file
    except Exception:
        ThresholdError = load_bt_file = None

# Only these tokens are allowed to reach the pad: a stray START would open the pause menu mid-match.
TOKEN_TO_BUTTON = {
    "SOUTH": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
    "EAST": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
    "WEST": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
    "NORTH": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
    "LEFT_SHOULDER": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
    "RIGHT_SHOULDER": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
}
ACTIVE_IDS = [(i, BUTTON_ACTION_TOKENS[i]) for i in range(len(BUTTON_ACTION_TOKENS))
              if BUTTON_ACTION_TOKENS[i] in TOKEN_TO_BUTTON
              or BUTTON_ACTION_TOKENS[i] in ("LEFT_TRIGGER", "RIGHT_TRIGGER")]
LT_ID = BUTTON_ACTION_TOKENS.index("LEFT_TRIGGER")
RT_ID = BUTTON_ACTION_TOKENS.index("RIGHT_TRIGGER")


def _sig_to_interrupt(signum, frame):
    """A stop request should still reach the finally block: play16 was killed hard and its mp4 lost the
    moov atom. SIGINT already maps to KeyboardInterrupt; this covers the signals the OS does deliver."""
    raise KeyboardInterrupt


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _parse_button_gap(spec: str) -> dict:
    """'SOUTH=1.0,EAST=0.4' -> {'SOUTH': 1.0, 'EAST': 0.4}; '' -> {}.

    Fails closed: an unknown token or a non-positive/non-numeric value aborts
    instead of silently disabling the cooldown the caller asked for.
    """
    out: dict[str, float] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, val = part.partition("=")
        name = name.strip().upper()
        if not sep or not name:
            raise SystemExit(f"--button-gap: expected TOKEN=SECONDS, got {part!r}")
        try:
            gap = float(val)
        except ValueError:
            raise SystemExit(f"--button-gap: {name} gap is not a number: {val!r}")
        if gap < 0:
            raise SystemExit(f"--button-gap: {name} gap must be >= 0, got {gap}")
        if name not in BUTTON_ACTION_TOKENS:
            raise SystemExit(
                f"--button-gap: {name} is not a pad action token "
                f"(e.g. SOUTH, EAST, LEFT_TRIGGER)")
        out[name] = gap
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="out/fc/bc/policy_s3.pt")
    ap.add_argument("--policy-kind", dest="policy_kind", default="auto",
                    choices=["auto", "perframe", "gru"],
                    help="T-130: which policy drives the buttons — perframe = the "
                         "3-frame-stack jit head (policy_s3-style, the old path); gru = "
                         "the windowed sequence policy (agent/gru_live.py). auto: a "
                         "policy path that is a GRU export or carries a .state.pt "
                         "sibling / gru_bc meta selects gru; otherwise perframe")
    ap.add_argument("--gru-window", dest="gru_window", type=int, default=32,
                    help="T-130: GRU temporal window — MUST equal the checkpoint's "
                         "training window (its meta window is authoritative; a "
                         "mismatch aborts before the pad). Logged at startup")
    ap.add_argument("--encoder", default="auto",
                    help="T-130: frozen backbone for the GRU emb block — 'auto' "
                         "resolves the champion pointer (the feature_cache "
                         "convention); a .pt path pins an encoder explicitly. "
                         "Per-frame policies carry their own backbone and ignore this")
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--stack", type=int, default=3)
    ap.add_argument("--stick-threshold", type=float, default=0.25)
    ap.add_argument("--button-threshold", type=float, default=0.5)
    ap.add_argument("--thresholds", default=None,
                    help="explicit per-action thresholds json from calibrate_thresholds.py; "
                         "without it the plain --button-threshold (0.5) is used for every action")
    ap.add_argument("--button-thresholds", default=None,
                    help="T-128 per-button threshold file (schema_version 1 json from "
                         "scripts/calibrate_buttons.py): {thresholds: {TOKEN: cut}, default}. "
                         "Validated fail-closed — unknown token / malformed file aborts the "
                         "run, never a warning. Without it the --button-threshold (0.5) "
                         "default is byte-identical to before")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--allow-unfocused", action="store_true")
    ap.add_argument("--blind-gate", type=float, default=1.0,
                    help="T-141b: freeze the pad (no buttons/triggers/neutral "
                         "stick) while the radar marker has been missing for "
                         "this long; 0 disables. 0 also disables the gate "
                         "entirely")
    ap.add_argument("--capture", choices=("dxgi", "wgc"), default="dxgi",
                    help="wgc = Windows.Graphics.Capture of the game WINDOW: keeps "
                         "working while the window is covered (DXGI only sees the "
                         "monitor). Needs windows-capture.")
    ap.add_argument("--allow-non-pitch", action="store_true",
                    help="keep sending input even when the frame does not look like the pitch")
    ap.add_argument("--hud-every", type=float, default=0.0,
                    help="save a downscaled full-res HUD snapshot every N seconds into <record>/hud/ "
                         "(for scoreboard/clock OCR by eval_run.py); 0 = off")
    ap.add_argument("--log-probs", dest="log_probs", action="store_true", default=True,
                    help="write per-frame model probabilities to <record>/probs.jsonl (default on)")
    ap.add_argument("--no-probs", dest="log_probs", action="store_false",
                    help="skip the per-frame probability stream")
    ap.add_argument("--phase-skip", dest="phase_skip", action="store_true", default=True,
                    help="auto-advance verified waiting screens (entrance/halftime/replay) with B; "
                         "every decision is logged to <record>/phases/ (default on)")
    ap.add_argument("--no-phase-skip", dest="phase_skip", action="store_false",
                    help="never touch waiting screens — pure policy output only")
    ap.add_argument("--save-frames", dest="save_frames", action="store_true", default=True,
                    help="write per-frame JPEGs to <record>/frames (crash-safe evidence; default on)")
    ap.add_argument("--no-frames", dest="save_frames", action="store_false",
                    help="skip the JPEG stream (mp4 only)")
    ap.add_argument("--episode-type", default="bot_eval",
                    choices=["bot_eval", "human_demo", "human_correction"],
                    help="provenance for the continuous-learning loop; bot actions are never labels")
    ap.add_argument("--no-capture-guard", dest="capture_guard", action="store_false", default=True,
                    help="disable the realtime occlusion guard (frames from a covered game would leak in)")
    ap.add_argument("--stick-ema", type=float, default=0.4,
                    help="EMA smoothing on the predicted stick, 0 = off (raw model output). Per-frame "
                         "outputs jitter direction; a short EMA is the cheap version of the sticky/"
                         "committed actions GRF and ACT rely on (0.4 @12fps ~ 130 ms lag)")
    ap.add_argument("--radar-dump", type=int, default=0, metavar="N",
                    help="save the NATIVE-resolution radar crop every N frames to "
                         "<record>/radar_crops/ (detector work; 0 = off)")
    ap.add_argument("--sprint-assist", action="store_true",
                    help="hold RT while chasing an off-ball (T-134; the BC policy "
                         "never presses sprint)")
    ap.add_argument("--attack-assist", action="store_true",
                    help="fire the shot button ourselves when the controlled man has "
                         "the ball in the attacking half (T-133; rate-limited)")
    ap.add_argument("--shot-dist", type=float, default=0.10,
                    help="--attack-assist: marker->ball distance that counts as having the ball")
    ap.add_argument("--shot-gap", type=float, default=1.5,
                    help="--attack-assist: seconds between assisted shots")
    ap.add_argument("--button-gap", default="",
                    help="per-button press cooldown, e.g. SOUTH=1.0,EAST=0.4 "
                         "(seconds between rising edges; default: none)")
    ap.add_argument("--btn-min-hold", type=int, default=2,
                    help="keep a fired button/trigger on for at least N policy frames (0 = off). "
                         "Independent per-frame BCE cannot express 'hold A for ~150 ms'")
    ap.add_argument("--radar-log", dest="radar_log", action="store_true", default=False,
                    help="extract minimap blobs into <record>/radar.jsonl each gated frame "
                         "(agent/radar.py; feeds a future aux head or rule layer)")
    ap.add_argument("--defense-controller", dest="defense_controller", action="store_true",
                    default=False,
                    help="rule overlay (agent/defense_controller.py): tap LEFT_SHOULDER to "
                         "switch player when the radar marker is far from the ball, plus an "
                         "anti-stuck escape after --dc-stuck-silent seconds without input. "
                         "Now routed through the T-122 arbiter: equivalent to "
                         "--rule-overlay active with defense only. OFF by default")
    ap.add_argument("--rule-overlay", dest="rule_overlay", default="off",
                    choices=["off", "shadow", "active"],
                    help="T-122 arbiter (agent/rule_overlay.py): SetPiece FSM > "
                         "DefenseController > BC, exactly one command source per "
                         "gated tick. shadow computes + logs decisions to "
                         "radar.jsonl but drives the pad exactly like BC; active "
                         "lets the overlay actuate. OFF by default")
    ap.add_argument("--movement", dest="movement", default="off",
                    choices=["off", "shadow", "active"],
                    help="T-125 radar-driven lstick (agent/movement_controller.py): "
                         "the movement lane owns lstick while BC keeps buttons "
                         "(arbiter priority setpiece > defense > movement > bc; "
                         "on idle the BC stick is used verbatim). shadow computes "
                         "+ logs each tick's decision into radar.jsonl and "
                         "actuates BC exactly as today; active lets it drive "
                         "lstick. OFF by default")
    ap.add_argument("--dc-dist-switch", type=float, default=None,
                    help="DefenseConfig.dist_switch (default = DefenseConfig default)")
    ap.add_argument("--dc-cooldown", type=float, default=None,
                    help="DefenseConfig.cooldown_s (default = DefenseConfig default)")
    ap.add_argument("--dc-stuck-silent", type=float, default=None,
                    help="DefenseConfig.stuck_silent_s (default = DefenseConfig default)")
    ap.add_argument("--dc-stuck-dist", type=float, default=None,
                    help="DefenseConfig.stuck_dist (default = DefenseConfig default)")
    ap.add_argument("--dc-max-per-min", type=int, default=None,
                    help="DefenseConfig.max_switch_per_min (default = DefenseConfig default)")
    ap.add_argument("--stage-timing", action="store_true", help="per-stage ms -> <record>/stage_timings.jsonl")
    args = ap.parse_args()

    # T-128: --button-thresholds loads + validates before anything can touch the
    # pad — a malformed file or unknown token aborts, never warn-and-continue.
    bt_spec = None
    if args.button_thresholds:
        if load_bt_file is None:
            print("[abort] agent/button_thresholds.py failed to import")
            return 2
        try:
            bt_spec = load_bt_file(args.button_thresholds)
        except ThresholdError as exc:
            print(f"[abort] --button-thresholds: {exc}")
            return 2
        print(f"[pad] button-thresholds {args.button_thresholds}: "
              f"{bt_spec.thresholds} default={bt_spec.default} "
              f"source={bt_spec.source or 'n/a'}", flush=True)

    # T-131: validate the cooldown spec on the config-check path too, so a typo
    # cannot hide behind --seconds 0 and only explode mid-match.
    try:
        _parse_button_gap(args.button_gap)
    except SystemExit as exc:
        print(f"[abort] {exc}")
        return 2

    # T-130: --policy-kind resolution + the GRU window check happen before
    # anything can touch a window or pad — a GRU --seconds 0 run is a config
    # check: resolve, validate, log, exit 0.
    if resolve_policy_kind is None:
        if (args.policy_kind == "gru"
                or str(args.policy).endswith(".state.pt")):
            print("[abort] agent/gru_live.py failed to import "
                  "(needed for a GRU policy)")
            return 2
        policy_kind = "perframe"
    else:
        try:
            policy_kind = resolve_policy_kind(args.policy, args.policy_kind)
        except ValueError as exc:
            print(f"[abort] {exc}")
            return 2
    if policy_kind == "gru":
        if GruLivePolicy is None or load_gru_meta is None:
            print("[abort] agent/gru_live.py failed to import "
                  "(needed for --policy-kind gru)")
            return 2
        if not Path(args.policy).exists():
            print(f"[abort] --policy {args.policy} not found")
            return 2
        gru_meta = load_gru_meta(args.policy) or {}
        trained_w = gru_meta.get("window")
        if trained_w is not None and int(trained_w) != int(args.gru_window):
            print(f"[abort] --gru-window {args.gru_window} != the checkpoint's "
                  f"training window {trained_w} ({args.policy}) — the sequence "
                  f"source must replay the span it was trained on")
            return 2
        print(f"[pad] policy-kind=gru window={args.gru_window} "
              f"encoder={args.encoder}", flush=True)
    elif args.policy_kind != "auto":
        print("[pad] policy-kind=perframe", flush=True)

    if args.seconds <= 0 and (args.button_thresholds or policy_kind == "gru"
                            or args.policy_kind != "auto"):
        # Config-check run: every load above already proved out; stop before the
        # window/model/pad so a headless box can verify the wiring. A plain
        # --seconds 0 on the default per-frame path keeps the old live path
        # untouched (window lookup -> abort when the game is not running).
        print("[pad] --seconds 0: config OK, exiting before window/model/pad",
              flush=True)
        return 0

    # T-122: resolved early — radar.jsonl must open for overlay decisions even
    # without --radar-log. (mode, setpiece_enabled); --defense-controller alone
    # maps to ("active", False) per the compat contract.
    omode, o_setpiece = (resolve_overlay_mode(args.rule_overlay, args.defense_controller)
                         if resolve_overlay_mode is not None else ("off", False))
    # T-125: movement lane resolves the same way; on its own it still builds the
    # arbiter (movement-only), so radar.jsonl opens for its decisions too.
    mmode = args.movement
    if mmode != "off" and (MovementController is None or radar_extract is None):
        print("[pad] --movement unavailable (import failed) -> off", flush=True)
        mmode = "off"

    for _sig in ("SIGTERM", "SIGBREAK"):  # Windows: SIGTERM is rarely delivered, SIGBREAK is catchable
        try:
            signal.signal(getattr(signal, _sig), _sig_to_interrupt)
        except (AttributeError, ValueError, OSError):
            pass

    hwnd = find_window(args.title)
    if not hwnd:
        print(f"[abort] window {args.title!r} not found")
        return 2

    if PlayCore is None:
        print("[abort] agent/play_core.py failed to import (needed for the decision path)")
        return 2

    policy_sha = _sha256(Path(args.policy))
    model = None
    gru_pol = None
    # T-135: one temporal ball track shared by the overlay/movement/defense radar.
    # Defined for BOTH policy kinds -- the per-frame path needs it too.
    rr_picker = BallPicker() if BallPicker is not None else None
    gru_picker = None
    if policy_kind == "gru":
        # T-130 sequence source: a windowed GRU over emb+radar feature rows.
        # The picker must be the cache builder's shared BallPicker (D-33) —
        # stateless pick_ball would feed out-of-distribution radar rows.
        if radar_extract is None or BallPicker is None:
            print("[abort] agent/radar.py unavailable (extract/BallPicker) — "
                  "a GRU policy cannot build feature rows")
            return 2
        gru_pol = GruLivePolicy(args.policy, encoder=args.encoder,
                                window=args.gru_window)
        # Resolve + jit-load the frozen backbone at startup: a bad --encoder
        # aborts here, not on the first gated tick mid-match — and its load
        # cost stays out of the first tick's latency budget.
        try:
            gru_pol._embedder()
        except (RuntimeError, ValueError) as exc:
            print(f"[abort] gru encoder: {exc}")
            return 2
        gru_picker = BallPicker()
        print(f"[pad] gru-live encoder={gru_pol.encoder_path} "
              f"input_dim={gru_pol.row_dim} layout={gru_pol.layout!r}",
              flush=True)
    else:
        model = torch.jit.load(args.policy, map_location="cpu").eval()

    # Per-action cut points: a single 0.5 sigmoid cut predicts rare buttons badly, but live A/B (D-019)
    # showed calibrated cuts are not better either (rate-match -> 0.19 buttons/frame, F1 -> 1.71 vs the
    # human 0.53). Keep 0.5 as the default; alternate cuts load only when --thresholds or
    # --button-thresholds is passed.
    thresh = {name: args.button_threshold for _i, name in ACTIVE_IDS}
    thresh["LEFT_TRIGGER"] = thresh["RIGHT_TRIGGER"] = args.button_threshold
    thr_source = "default-0.5"
    if bt_spec is not None:
        # T-128 file wins over --button-threshold for every ACTIVE token:
        # its own cut when listed, else the file's `default` (already
        # validated inside (0, 1) by load()).
        for _i, name in ACTIVE_IDS:
            thresh[name] = bt_spec.thresholds.get(name, bt_spec.default)
        thr_source = f"button-thresholds:{Path(args.button_thresholds).name}"
    if args.thresholds:
        thr_path = Path(args.thresholds)
        if thr_path.exists():
            try:
                data = json.loads(thr_path.read_text(encoding="utf-8"))
                applied = {}
                for name, row in (data.get("thresholds") or {}).items():
                    if name in thresh and isinstance(row, dict) and "threshold" in row:
                        thresh[name] = float(row["threshold"])
                        applied[name] = thresh[name]
                thr_source = thr_path.name
                print(f"[pad] thresholds {thr_path.name}: {applied}", flush=True)
            except Exception as exc:
                print(f"[pad] bỏ qua thresholds lỗi ({exc})", flush=True)
        else:
            print(f"[pad] cảnh báo: --thresholds {thr_path} không tồn tại — dùng mặc định 0.5", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model is not None:
        model = model.to(device)

    pad = vg.VX360Gamepad()
    pad.reset()
    print(f"[pad] policy={args.policy} sha={policy_sha} device={device} dry_run={args.dry_run} "
          f"buttons={[n for _, n in ACTIVE_IDS]}")

    wgc = None
    if args.capture == "wgc":
        # Window capture: the frame is the whole window (chrome included) at
        # physical resolution; crop to the client area so every radar fraction
        # keeps its meaning, and skip the occlusion guard (nothing is occluded).
        from window_geom import set_dpi_aware, crop_client
        from wgc_capture import WgcCapture
        set_dpi_aware()
        wgc = WgcCapture(hwnd, fps=max(15, int(args.fps * 2))).start()
        cap = None
        guard = None
        print("[pad] capture=wgc (window, cropped to client area)", flush=True)
    else:
        cap = DxgiCapture(hwnd)
        guard = CaptureGuard(hwnd) if (CaptureGuard is not None and args.capture_guard) else None
    print(f"[pad] capture_guard={'ON' if guard is not None else 'off'}", flush=True)
    # T-141b blind gate state
    last_marker_t: float | None = None
    blind = False
    blind_frames = 0
    hist: deque = deque(maxlen=max(1, args.stack))
    out = Path(args.record) if args.record else None
    st = StageTimer(enabled=args.stage_timing, out=out)
    writer = None
    frames_dir = None
    log = None
    probs_fp = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        log = (out / "episode.jsonl").open("w", encoding="utf-8")
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (256, 256))
        if args.hud_every > 0:
            (out / "hud").mkdir(exist_ok=True)
        if args.save_frames:
            frames_dir = out / "frames"
            frames_dir.mkdir(exist_ok=True)
        if args.log_probs:
            probs_fp = (out / "probs.jsonl").open("w", encoding="utf-8")
    radar_fp = None
    if out and (args.radar_log or omode != "off" or mmode != "off") \
            and radar_extract is not None:
        radar_fp = (out / "radar.jsonl").open("w", encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({
            "schema_version": 2,
            "episode_type": args.episode_type,
            "policy": args.policy,
            "policy_sha256": policy_sha,
            "fps_target": args.fps,
            "seconds": args.seconds,
            "stack": args.stack,
            "hud_every": args.hud_every,
            "log_probs": bool(args.log_probs),
            "phase_skip": bool(args.phase_skip),
            "device": device,
            "pad": "ViGEmBus VX360Gamepad",
            "thresholds": thresh,
            "thresholds_source": thr_source,
            "button_thresholds": ({"path": args.button_thresholds,
                                  "default": bt_spec.default,
                                  "source": bt_spec.source,
                                  "thresholds": bt_spec.thresholds}
                                 if bt_spec is not None else None),
            "stick_threshold": args.stick_threshold,
            "stick_ema": args.stick_ema,
            "btn_min_hold": args.btn_min_hold,
            "radar_log": bool(radar_fp),
            "rule_overlay": omode,
            "movement": mmode,
            "gate": {"green_frac_min": 0.45, "dark_max": 0.12, "white_max": 0.05},
            "argv": sys.argv[1:],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runner": "play_bc_pad.py",
            "capture_guard_enabled": guard is not None,
            # T-130: GRU-only keys — absent on the per-frame path keeps
            # meta.json byte-identical to pre-T-130 records.
            **({"policy_kind": "gru",
                "gru_window": args.gru_window,
                "gru_encoder": args.encoder}
               if policy_kind == "gru" else {}),
        }, indent=2), encoding="utf-8")

    skipper = None
    if args.phase_skip and PhaseSkipper is not None and not args.dry_run:
        skipper = PhaseSkipper(log_dir=(out / "phases") if out else None)

    # Rule-overlay arbiter (T-122): SetPiece FSM > DefenseController > BC — exactly
    # one command source actuates per gated tick. --defense-controller alone maps to
    # active mode with the defense controller only (omode/o_setpiece resolved above).
    # The press history lives inside the core; the PlayCore(dc=...) merge path stays
    # for golden_replay of pre-T-122 records — the shell no longer uses it.
    dc_fp = None
    overlay = None
    if omode != "off" or mmode != "off":
        if (RuleOverlay is None or radar_extract is None
                or (omode != "off" and DefenseController is None)
                or (mmode != "off" and MovementController is None)):
            print("[pad] --rule-overlay/--defense-controller/--movement "
                  "unavailable (import failed) -> off", flush=True)
            omode = mmode = "off"
        else:
            dctrl = oset = mv = None
            if omode != "off":
                dcfg = DefenseConfig()
                for _f, _a in (("dist_switch", "dc_dist_switch"), ("cooldown_s", "dc_cooldown"),
                               ("stuck_silent_s", "dc_stuck_silent"), ("stuck_dist", "dc_stuck_dist"),
                               ("max_switch_per_min", "dc_max_per_min")):
                    _v = getattr(args, _a)
                    if _v is not None:
                        setattr(dcfg, _f, _v)
                dctrl = DefenseController(dcfg)
                oset = (SetPieceController()
                        if o_setpiece and SetPieceController is not None else None)
            if mmode != "off":
                # T-141c: commit the attack direction only after sustained
                # agreement (24 votes); committing on the first frame let a
                # cutscene's fake keeper pin 240 s toward the wrong goal.
                mv = MovementController(MovementConfig(attack_commit_ticks=24))
            # movement-only runs arbitrate with no button controllers; cfg.mode
            # then just labels the rows (no overlay-owned ticks can fire).
            overlay = RuleOverlay(defense=dctrl, setpiece=oset, movement=mv,
                                  cfg=OverlayConfig(
                                      mode=(omode if omode != "off" else mmode),
                                      movement_mode=mmode))
            if out and args.defense_controller:
                # compat: dc_log.jsonl keeps the decide() schema, fed from the
                # defense decision embedded in each arbitration row.
                dc_fp = (out / "dc_log.jsonl").open("w", encoding="utf-8")
            print(f"[pad] rule-overlay {omode} defense={'ON' if dctrl else 'off'} "
                  f"setpiece={'ON' if oset else 'off'} movement={mmode} "
                  f"age<={overlay.cfg.radar_max_age_ms:.0f}ms "
                  f"cap={overlay.cfg.max_actions}/{overlay.cfg.action_window_s}s "
                  f"lb_gap={overlay.cfg.lb_min_gap_s}s", flush=True)
            if out is None:
                print("[pad] note: no --record dir — overlay decisions are "
                      "computed but not persisted", flush=True)

    # Functional core (FC-P0): the whole probs+radar+clock -> pad-command decision.
    # Pure — no I/O — so agent/golden_replay.py can replay recorded runs through
    # the identical code path offline. This shell keeps capture/model/pad/files.
    core = PlayCore(CoreConfig(
        thresh=thresh,
        button_threshold=(bt_spec.default if bt_spec is not None
                          else args.button_threshold),
        stick_threshold=args.stick_threshold, stick_ema=args.stick_ema,
        btn_min_hold=args.btn_min_hold,
        press_gap=_parse_button_gap(args.button_gap),
        attack_assist=args.attack_assist, sprint_assist=args.sprint_assist,
        shot_dist=args.shot_dist,
        shot_gap_s=args.shot_gap), overlay=overlay,
        button_source=gru_pol)   # None on perframe — pause drops the GRU window too

    t0 = time.perf_counter()
    paused_fg = False
    frames = 0
    hud_idx = 0
    hud_next = 0.0
    lat: list[float] = []
    stats = {"buttons": 0, "stick_on": 0, "pitch": 0, "skipped": 0, "cap_invalid": 0,
             "held": 0, "overlay_applied": 0, "overlay_suppressed": 0}
    # Smoothing/commitment state (stick EMA + per-button hold) lives inside the
    # core and is reset via core.reset() whenever input pauses.
    stop_file = (out / ".stop") if out else None
    if stop_file is not None and stop_file.exists():  # stale request left over from a reused record dir
        stop_file.unlink()
    try:
        while (time.perf_counter() - t0) < args.seconds:
            st.begin()
            if stop_file is not None and stop_file.exists():
                # Graceful stop: lets the summary/mp4 close properly (a hard kill loses both).
                print("[pad] stop requested via .stop file", flush=True)
                break
            if not args.allow_unfocused and args.title.lower() not in foreground_title().lower():
                if not paused_fg:
                    print("[pad] unfocused -> input paused (bring the game window to the front)", flush=True)
                    paused_fg = True
                core.reset()
                pad.reset()
                if not args.dry_run:
                    pad.update()
                time.sleep(0.05)
                continue
            if paused_fg:
                print("[pad] focused -> resuming", flush=True)
                paused_fg = False
            if wgc is not None:
                raw = wgc.grab()
                frame = None if raw is None else crop_client(raw, hwnd)
            else:
                frame = cap.grab()
            st.tick("capture")
            if frame is None:
                time.sleep(0.01)
                continue
            if guard is not None:
                # A foreign window above the game contaminates the composited capture: send nothing and
                # record nothing until >= recover_frames clean frames came back (never act on junk).
                g_usable, _g_info = guard.poll()
                if not g_usable:
                    stats["cap_invalid"] += 1
                    core.reset()
                    pad.reset()
                    if not args.dry_run:
                        pad.update()
                    time.sleep(0.05)
                    continue
            small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            # Menus are dark/white; the pitch is green-dominant. Recording what the model actually sees
            # stops a run from "scoring" while the game sits in a menu.
            # Gate v3 (calibrated on ~3.1k real gameplay frames + every archived menu/cutscene frame):
            # v2 still let green-tinted screens through -- measured on a real session, a 19-frame burst of
            # stick input plus a stray A-press leaked into the post-match UI. The pitch must look like the
            # pitch: large green share, no bright panels, not dark. Gameplay kept 98.2%, known leaks 0/7.
            gd = float(small[:, :, 1].mean() - (small[:, :, 0].mean() + small[:, :, 2].mean()) / 2)
            r, g, b = small[:, :, 2].astype(np.float32), small[:, :, 1].astype(np.float32), small[:, :, 0].astype(np.float32)
            green_frac = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
            dark = float((small.mean(axis=2) < 40).mean())
            white = float((small.mean(axis=2) > 200).mean())
            on_pitch = green_frac >= 0.45 and dark <= 0.12 and white <= 0.05
            stats["pitch"] += 1 if on_pitch else 0
            if skipper is not None and on_pitch:
                skipper.on_pitch()  # press-once mode: pitch back = next waiting screen may be pressed
                # Goal/offside replays + entrance screens sit on green backgrounds and pass the gate,
                # so run the verified prompt check here too (quiet = no log spam). OCR ~0.1-0.2s/2.5s.
                skipper.maybe_advance(frame, pad, quiet=True)
            st.tick("preprocess")
            if not on_pitch and not args.allow_non_pitch:
                stats["skipped"] += 1
                core.reset()
                pad.reset()
                if gru_pol is not None and gru_picker is not None:
                    gru_picker.reset()   # T-135: a pause invalidates ball history
                if "rr_picker" in locals() and rr_picker is not None:
                    rr_picker.reset()
                if not args.dry_run:
                    pad.update()
                if skipper is not None:
                    skipper.maybe_advance(frame, pad)
                time.sleep(0.05)
                continue
            if gru_pol is not None:
                # T-130 sequence source: frame_pol is the 256x256 BGR-order
                # image the recorder would JPEG — the cache builder fed
                # radar.extract() the same byte order via cv2.imread, so the
                # live feature row reproduces the training convention (its own
                # shared BallPicker, independent of the overlay's full-res rr).
                frame_pol = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
                t1 = time.perf_counter()
                res_pol = radar_extract(frame_pol, picker=gru_picker)
                now_dc = time.perf_counter() - t0
                probs, ax = gru_pol.step(frame_pol, res_pol, now_dc)
                lat.append((time.perf_counter() - t1) * 1000)
            else:
                hist.append(small.astype(np.float32) / 255.0)
                window = list(hist)
                while len(window) < args.stack:
                    window.insert(0, window[0])
                x = torch.from_numpy(np.concatenate(window, axis=2)).permute(2, 0, 1).unsqueeze(0).to(device)
                t1 = time.perf_counter()
                with torch.no_grad():
                    logits, axes = model(x)
                lat.append((time.perf_counter() - t1) * 1000)
                probs = torch.sigmoid(logits)[0].float().cpu().numpy()
                ax = axes[0].float().cpu().numpy()
            st.tick("inference")

            lx_raw, ly_raw = float(ax[0]), float(ax[1])
            # Radar extract runs here (not further down) when a rule layer needs it;
            # the radar.jsonl writer below reuses rr so the crop is only processed once.
            rr = None
            rr_age = None
            if radar_extract is not None and (radar_fp is not None or overlay is not None):
                _rr_t = time.perf_counter()
                # T-135: the overlay/movement/defense radar MUST use the temporal
                # BallPicker too. Calling extract() without a picker falls back to
                # stateless pick_ball, which locked onto a static pitch mark at
                # (0.16, 0.54) in 53% of a real round (out/fc/live_20261103_gru2) —
                # movement then steered to that phantom spot all match long.
                rr = radar_extract(frame, picker=rr_picker)
                if args.radar_dump and frames % args.radar_dump == 0:
                    # T-137: keep native-res crops so the ball detector can be tuned
                    # offline. The 256x256 video is too small to design anything on.
                    _cd = out / "radar_crops"
                    _cd.mkdir(parents=True, exist_ok=True)
                    try:
                        cv2.imwrite(str(_cd / f"{frames:05d}.png"), crop_radar(frame))
                    except Exception as exc:      # never let a debug dump kill the run
                        print(f"[pad] radar-dump failed: {exc}", flush=True)
                rr_age = (time.perf_counter() - _rr_t) * 1000.0
            st.tick("radar")
            # Functional core: thresholds -> min-hold -> stick EMA/deadzone -> rule overlay.
            # Same decision the old inline block made; pure so golden_replay can drive it.
            now_dc = time.perf_counter() - t0
            cmd = core.step(probs, lx_raw, ly_raw, now_dc, radar_state=rr,
                            radar_age_ms=rr_age)
            pressed, held = cmd.buttons, cmd.held
            lt, rt, lx, ly = cmd.lt, cmd.rt, cmd.lx, cmd.ly
            if dc_fp is not None:
                _d = cmd.dc if cmd.dc is not None else (cmd.overlay or {}).get("defense")
                if _d is not None:
                    dc_fp.write(json.dumps({"i": frames + 1, "t": round(now_dc, 3), **_d}) + "\n")
                    dc_fp.flush()
            if cmd.overlay is not None:
                stats["overlay_applied"] += 1 if cmd.overlay["applied"] else 0
                stats["overlay_suppressed"] += 1 if cmd.overlay["suppressed"] else 0

            # T-141b: marker tracking -> blind suppression
            if rr is not None and args.blind_gate > 0:
                marker_seen = any(b.get("cls") == "marker"
                                  for b in rr.get("blobs") or [])
                blind, last_marker_t = blind_tick(marker_seen, last_marker_t,
                                                  time.perf_counter(),
                                                  args.blind_gate)
                if blind:
                    pressed, held, lt, rt = [], [], 0, 0
                    lx = ly = 0.0
                    blind_frames += 1
            if not args.dry_run:
                pad.reset()
                for name in pressed:
                    pad.press_button(button=TOKEN_TO_BUTTON[name])
                pad.left_trigger(value=lt)
                pad.right_trigger(value=rt)
                pad.left_joystick_float(x_value_float=lx, y_value_float=ly)
                pad.update()
            st.tick("pad")

            stats["buttons"] += len(pressed) + (1 if lt else 0) + (1 if rt else 0)
            stats["stick_on"] += 1 if (lx or ly) else 0
            stats["held"] += len(held)
            frames += 1
            if radar_fp is not None and args.radar_log:
                radar_fp.write(json.dumps({"i": frames, "t": round(time.perf_counter() - t0, 3),
                                           "ok": rr["ok"], "n": rr["n"], "blobs": rr["blobs"]}) + "\n")
                radar_fp.flush()
            if radar_fp is not None and cmd.overlay is not None:
                # T-122: one arbitration row per gated tick, same i/t as the blob
                # row above so the two join 1:1 in radar.jsonl.
                radar_fp.write(json.dumps({"i": frames, "t": round(time.perf_counter() - t0, 3),
                                           **cmd.overlay}) + "\n")
                radar_fp.flush()
            _mv = (cmd.overlay or {}).get("movement")
            if radar_fp is not None and _mv is not None:
                # T-125: one movement row per gated tick (spec shape
                # t_ms/src/reason/lstick; "action" keeps ab_rule_overlay.py's
                # analyzer working — it reads r["action"] on every src row;
                # applied marks whether the decision reached the pad — always
                # False in shadow mode).
                radar_fp.write(json.dumps({
                    "i": frames, "t": round(time.perf_counter() - t0, 3),
                    "type": "movement", "t_ms": cmd.overlay["t_ms"],
                    "src": "overlay:movement", "action": _mv["mode"],
                    "reason": _mv["reason"], "mode": _mv["mode"],
                    # T-140: log the geometry the rule saw. Without it a review
                    # cannot tell "no ball" from "ball detected, wrong place".
                    "ball": _mv.get("ball"), "marker": _mv.get("marker"),
                    "target": _mv.get("target"), "dist": _mv.get("dist"),
                    "attack_dir": _mv.get("attack_dir"),
                    "lstick": list(_mv["lstick"]),
                    "applied": bool(cmd.overlay.get("lstick_applied"))}) + "\n")
                radar_fp.flush()
            if out and args.hud_every > 0 and time.perf_counter() - t0 >= hud_next:
                h, w = frame.shape[:2]
                hud_img = cv2.resize(frame, (960, int(h * 960.0 / w)), interpolation=cv2.INTER_AREA) if w > 960 else frame
                cv2.imwrite(str(out / "hud" / f"hud_{hud_idx:04d}.jpg"),
                            cv2.cvtColor(hud_img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                hud_idx += 1
                hud_next += args.hud_every
            bgr_small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
            if writer is not None:
                writer.write(bgr_small)
            if frames_dir is not None:
                # Per-frame JPEG: an mp4 killed mid-write loses its moov atom and the whole session's
                # visual evidence with it (play16/17/18). JPEGs survive, so every match stays usable.
                cv2.imwrite(str(frames_dir / f"{frames:06d}.jpg"), bgr_small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if log is not None:
                # i == the frames/NNNNNN.jpg number, so image <-> action <-> prob rows line up 1:1.
                log.write(json.dumps({"i": frames, "t": round(time.perf_counter() - t0, 3),
                                      "buttons": pressed, "held": held, "lt": lt, "rt": rt,
                                      "lx": round(lx, 3), "ly": round(ly, 3),
                                      "gate": 1 if on_pitch else 0,
                                      "lat_ms": round(lat[-1], 2)}) + "\n")
                log.flush()
            if probs_fp is not None:
                # Full 21-sigmoid vector + raw sticks: lets a later pass re-threshold, calibrate and find
                # near-miss actions without re-running the match.
                probs_fp.write(json.dumps({"i": frames, "t": round(time.perf_counter() - t0, 3),
                                           "lat_ms": round(lat[-1], 2),
                                           "p": [round(float(v), 4) for v in probs],
                                           "lx_raw": round(lx_raw, 3), "ly_raw": round(ly_raw, 3)}) + "\n")
                probs_fp.flush()
            st.tick("log")
            if frames % 60 == 0:
                print(f"[pad] {frames} frames  {frames / (time.perf_counter() - t0):.1f} fps  {pressed} "
                      f"lx={lx:+.2f} ly={ly:+.2f} rt={rt}", flush=True)
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0) % (1.0 / args.fps)))
    except KeyboardInterrupt:
        print("\n[pad] interrupted")
    finally:
        pad.reset()
        if not args.dry_run:
            pad.update()
        cap.close()
        if writer is not None:
            writer.release()
        if log is not None:
            log.close()
        if probs_fp is not None:
            probs_fp.close()
        if radar_fp is not None:
            radar_fp.close()
        if dc_fp is not None:
            dc_fp.close()

    dur = time.perf_counter() - t0
    summary = {"schema_version": 2,
               "seconds": round(dur, 1), "frames": frames, "fps": round(frames / dur, 2) if dur else 0,
               "pitch_pct": round(100 * stats["pitch"] / max(stats["pitch"] + stats["skipped"], 1), 1),
               "stick_on_pct": round(100 * stats["stick_on"] / max(frames, 1), 1),
               "mean_buttons_per_frame": round(stats["buttons"] / max(frames, 1), 2),
               "min_hold_kept_presses": stats["held"],
               "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
               "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
               "dry_run": args.dry_run, "policy": args.policy,
               "rule_overlay": omode, "movement": mmode,
               "overlay_applied_ticks": stats["overlay_applied"],
               "overlay_suppressed_ticks": stats["overlay_suppressed"],
               "policy_sha256": policy_sha, "thresholds_source": thr_source,
               "button_thresholds": ({"path": args.button_thresholds,
                                      "default": bt_spec.default,
                                      "source": bt_spec.source,
                                      "thresholds": bt_spec.thresholds}
                                     if bt_spec is not None else None),
               "phase_skips": (skipper.presses if skipper else 0),
               "cap_invalid_frames": stats["cap_invalid"],
               "capture_guard": (guard.meta() if guard is not None else None),
               # T-130: see meta.json — GRU-only keys, absent on perframe
               **({"policy_kind": "gru", "gru_window": args.gru_window}
                  if policy_kind == "gru" else {})}
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
