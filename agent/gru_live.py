"""Live driver for the windowed GRU-BC policy (T-130).

The offline champion `gru_kbd30_s42` (val button acc 0.9824) takes a SEQUENCE
of feature rows (1, T, F) — nothing in agent/play_*.py could feed it on the
pad until now. This module is the live half of the T-109 feature-cache
contract plus the T-110 windowed forward:

  * feature row = emb + radar, exactly the cache layout
    (`train_gru.feature_matrix(cache, "emb+radar")` -> 538 dims):
    - emb (512): the frozen TorchScript backbone on the same stacked input
      the cache built — squash-256x256 RGB /255, `stack` frames fed as
      3*stack channels, positions before the session start repeating the
      row's OWN frame (the train_bc.Session j=i clamp that
      feature_cache.build_session_cache mirrors — note play_bc_pad's
      per-frame `hist` warmup pads with the oldest frame instead, a
      pre-existing quirk the GRU path deliberately does NOT copy);
    - radar (26): `feature_cache.radar_state_to_vec(res, prev_pick, dt)`
      where `res` is a radar.extract()-style dict, `dt` the seconds since
      the previous PROCESSED tick and `prev_pick` the ball/marker track —
      both stateful and carried across ticks exactly like the cache
      builder carries them (never reset inside a session);
  * window = the last `window` feature rows; ticks before it fills repeat
    row 0 (the warmup rule — a window never reaches a neighbour row);
  * the scripted GRU is self-normalizing (feat_mean/feat_std buffers live
    inside the checkpoint — compare_bench.predict_gru feeds it raw rows).

step(frame_bgr, radar_res, t) -> (probs[21], axes[2]): deterministic —
same (frame, res, t) sequence in, same outputs out; the only state is the
visible history above. `step_row(row)` is the same forward with the row
construction already done — the parity harness and tests drive it
directly, so the windowed-forward contract is checkable without a game.

Checkpoint discovery: a GRU export is a scripted file whose siblings are
`<out>.json` (kind "gru_bc") and `<out>.state.pt` (resumable train state);
`.state.pt` itself rebuilds via train_gru.build_model + that same meta.
`resolve_policy_kind` implements --policy-kind auto.

Module top stays light (stdlib + numpy; torch/cv2 import lazily) so the
module imports cheaply inside play_bc_pad and in tests.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

from agent import feature_cache as fc  # noqa: E402

EMB_DIM = fc.EMB_DIM            # 512 — ResNet-18 backbone (policy_s3)
RADAR_DIM = fc.RADAR_DIM        # 26  — radar_state_to_vec width
STACK = fc.STACK                # 3   — frame-stack convention
N_BUTTONS = 21                  # BUTTON_ACTION_TOKENS width
N_AXES = 2                      # tanh stick head (lx, ly)
STATE_SUFFIX = ".state.pt"      # train_gru resumable-state naming


# ------------------------------------------------------------ policy kind
def _meta_candidates(policy_path) -> list[Path]:
    """Sibling meta .json candidates for a GRU export path. train_gru writes
    <out>.json where <out> may carry .pt / .ts.pt / no suffix at all."""
    p = Path(policy_path)
    name = p.name
    cands = []
    if name.endswith(STATE_SUFFIX):
        cands.append(p.with_name(name[:-len(STATE_SUFFIX)] + ".json"))
    cands.append(Path(str(p) + ".json"))
    cands.append(p.with_suffix(".json"))
    base = name.split(".")[0]
    if base:
        cands.append(p.with_name(base + ".json"))
    out, seen = [], set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def load_gru_meta(policy_path) -> dict | None:
    """First readable sibling meta dict, or None."""
    for c in _meta_candidates(policy_path):
        try:
            if c.exists():
                m = json.loads(c.read_text(encoding="utf-8"))
                if isinstance(m, dict):
                    return m
        except Exception:
            continue
    return None


def is_gru_policy(policy_path) -> bool:
    """Does --policy point at a GRU export? Signals, strongest first:
    the path IS a .state.pt, a .state.pt sibling exists, a sibling meta
    declares kind gru_bc (or carries the GRU-only window/input_dim pair),
    or the name itself says gru. Anything else is the per-frame head."""
    p = Path(policy_path)
    if p.name.endswith(STATE_SUFFIX):
        return True
    if Path(str(p) + STATE_SUFFIX).exists():
        return True
    meta = load_gru_meta(p)
    if meta and (meta.get("kind") == "gru_bc"
                 or ("window" in meta and "input_dim" in meta)):
        return True
    return "gru" in p.name.lower()


def resolve_policy_kind(policy_path, want: str = "auto") -> str:
    """--policy-kind resolution: explicit kinds pass through; auto selects
    gru for a GRU export else perframe. Anything else fails closed."""
    if want in ("perframe", "gru"):
        return want
    if want != "auto":
        raise ValueError(f"--policy-kind must be auto|perframe|gru, got {want!r}")
    return "gru" if is_gru_policy(policy_path) else "perframe"


# ------------------------------------------------------------- the policy
class GruLivePolicy:
    """Windowed GRU-BC policy for live pad play.

    Holds the scripted GRU (or a .state.pt rebuild), the frozen backbone
    encoder, the radar/pick/dt state and a ring buffer of the last
    `window` feature rows. Pure w.r.t. inputs — all state is the visible
    tick history, no clocks/rng/globals.

    policy_path: scripted GRU export or a .state.pt train state (rebuilt
        through train_gru.build_model + the sibling meta .json).
    encoder:     backbone for the emb block — a .pt path or "auto"
        (feature_cache champion-pointer resolution). Only needed when the
        checkpoint's layout carries emb; resolved lazily on first use.
    window:      temporal window — MUST equal the checkpoint's training
        window (meta["window"] is authoritative when present).
    device:      torch device for GRU + encoder (default auto).
    model/embedder/layout: injection seams for tests and replays.
    """

    def __init__(self, policy_path=None, *, encoder=None, window: int = 32,
                 stack: int | None = None, device: str | None = None,
                 model=None, embedder=None, layout: str | None = None):
        self._torch = None
        self.window = max(1, int(window))
        self.stack = max(1, int(stack or STACK))
        self._device = device
        if model is None and policy_path is None:
            raise ValueError("GruLivePolicy needs a policy path or a model")
        self.model = model if model is not None else self._load_policy(
            policy_path, self.device)
        self.policy_path = str(policy_path) if policy_path else None
        self.layout = self._resolve_layout(policy_path, layout)
        row_w = self.row_dim
        m_dim = self._model_dim()
        if m_dim is not None and m_dim != row_w:
            raise ValueError(
                f"checkpoint input_dim {m_dim} != live row width {row_w} "
                f"(layout {self.layout!r}) — a +delta checkpoint needs the "
                f"T-124 delta blocks, which live play does not build")
        self._encoder_arg = encoder
        self._enc = embedder
        self.encoder_path = None
        self._frames: deque = deque(maxlen=self.stack)   # rgb float frames
        self._rows: deque = deque(maxlen=self.window)    # feature rows
        self._prev_pick = {"ball": None, "marker": None}
        self._prev_t: float | None = None

    # ------------------------------------------------------- construction
    @property
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = ("cuda" if self.torch.cuda.is_available()
                            else "cpu")
        return self._device

    @property
    def row_dim(self) -> int:
        return ((EMB_DIM if "emb" in self.layout else 0)
                + (RADAR_DIM if "radar" in self.layout else 0))

    def _model_dim(self) -> int | None:
        """Checkpoint input_dim when the model exposes feat_mean."""
        fm = getattr(self.model, "feat_mean", None)
        try:
            return int(fm.numel()) if fm is not None else None
        except Exception:
            return None

    def _resolve_layout(self, policy_path, layout: str | None) -> str:
        """Feature layout this checkpoint consumes. Priority: the explicit
        argument > sibling meta feature_layout > input_dim inference
        (538 emb+radar / 512 emb / 26 radar). +delta aborts — live play
        builds only the static row."""
        if layout:
            want = layout
        else:
            meta = load_gru_meta(policy_path) if policy_path else None
            want = (meta or {}).get("feature_layout")
        if not want:
            dim = self._model_dim()
            want = {EMB_DIM + RADAR_DIM: "emb+radar",
                    EMB_DIM: "emb",
                    RADAR_DIM: "radar"}.get(dim)
            if not want:
                raise ValueError(
                    f"cannot determine feature layout for {policy_path!r} "
                    f"(input_dim={dim}) — pass layout= explicitly")
        if want.endswith("+delta"):
            raise ValueError(
                f"layout {want!r} needs T-124 delta blocks — the live driver "
                f"builds the static emb+radar row only")
        if want not in ("emb+radar", "emb", "radar"):
            raise ValueError(f"unknown feature layout {want!r}")
        return want

    def _load_policy(self, policy_path, device):
        """Scripted export via torch.jit.load; .state.pt via rebuild."""
        torch = self.torch
        p = Path(policy_path)
        if p.name.endswith(STATE_SUFFIX):
            meta = load_gru_meta(p)
            if meta is None:
                raise ValueError(f"{p}: .state.pt needs its sibling meta .json")
            from agent import train_gru as tg
            st = torch.load(str(p), map_location="cpu", weights_only=False)
            stick = meta.get("stick") or {}
            model = tg.build_model(
                int(meta["input_dim"]), hidden=int(meta.get("hidden", 128)),
                layers=int(meta.get("layers", 2)), n_buttons=N_BUTTONS,
                static_dim=stick.get("static_dim"),
                stick_sel=(tuple(stick["sel"]) if stick.get("sel") else None))
            model.load_state_dict(st["model"])
            model.eval()
        else:
            model = torch.jit.load(str(p), map_location="cpu").eval()
        return model.to(self.device)

    def _embedder(self):
        """The frozen backbone, resolved on first emb tick (lazy so row
        replays and radar-only layouts never pay the jit load)."""
        if self._enc is None:
            arg = self._encoder_arg if self._encoder_arg not in (None,) \
                else "auto"
            emb, enc_path = fc._make_embedder(arg, REPO, device=self.device)
            if emb is None:
                raise RuntimeError(
                    f"layout {self.layout!r} needs an encoder but none "
                    f"resolved (arg={arg!r}) — pass --encoder <policy>.pt")
            self._enc, self.encoder_path = emb, enc_path
        return self._enc

    # ------------------------------------------------------------ runtime
    def reset(self) -> None:
        """Drop the feature window — a live pause (unfocused / occluded /
        off-pitch) starts a new temporal segment: training windows never
        cross segment breaks, so the post-pause tick must not read
        pre-pause rows. dt/prev_pick and the emb frame stack persist —
        the same convention as the live loop, whose `hist` deque also
        survives a pause."""
        self._rows.clear()

    @staticmethod
    def _rgb_float(frame_bgr) -> np.ndarray:
        """BGR frame -> (256,256,3) float32 RGB /255 — the exact array
        feature_cache._default_frame_loader feeds the stack."""
        import cv2
        arr = np.asarray(frame_bgr)
        if arr.shape[:2] != (256, 256):
            arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
        return arr[..., ::-1].astype(np.float32) / 255.0

    def _feature_row(self, frame_bgr, radar_res, t) -> np.ndarray:
        """One tick's inputs -> the cache-layout feature row."""
        parts = []
        if "emb" in self.layout:
            self._frames.append(self._rgb_float(frame_bgr))
            win = list(self._frames)
            while len(win) < self.stack:
                # train_bc.Session j=i clamp: a window reaching before the
                # session start repeats THIS row's frame, never a neighbour's
                win.insert(0, win[-1])
            stacked = np.concatenate(win, axis=2)
            emb = np.asarray(self._embedder().embed_batch([stacked]))[0]
            parts.append(np.asarray(emb, np.float32).ravel())
        if "radar" in self.layout:
            t = float(t)
            dt = (t - self._prev_t) if self._prev_t is not None else None
            parts.append(np.asarray(
                fc.radar_state_to_vec(radar_res, self._prev_pick, dt),
                np.float32))
            self._prev_pick = fc._pick_state(radar_res, self._prev_pick)
            self._prev_t = t
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def step_row(self, row) -> tuple[np.ndarray, np.ndarray]:
        """Feature row -> this tick's (probs (21,), axes (2,)).

        Appends the row, builds the clamped window (row 0 repeated until
        the buffer fills) and returns the LAST step's outputs — the same
        quantities compare_bench.predict_gru reports per row.
        """
        row = np.asarray(row, np.float32).ravel()
        self._rows.append(row)
        win = list(self._rows)
        if len(win) < self.window:
            win = [win[0]] * (self.window - len(win)) + win
        torch = self.torch
        x = torch.from_numpy(np.stack(win)[None]).to(self.device)
        with torch.no_grad():
            logits, ax = self.model(x)
            probs = torch.sigmoid(logits)[0, -1].float().cpu().numpy()
            axes = ax[0, -1].float().cpu().numpy()
        return probs, axes

    def step(self, frame_bgr, radar_res, t) -> tuple[np.ndarray, np.ndarray]:
        """One gated tick -> (probs (21,), axes (2,)).

        frame_bgr: the same BGR-order 256x256 the recorder writes
        (converted to RGB /255 for the encoder). radar_res: a
        radar.extract()-style dict computed by the caller — feed it the
        SAME BGR-order image and one shared BallPicker across ticks, the
        cache builder's convention. t: this tick's timestamp in seconds;
        dt is measured against the previous processed tick.
        """
        return self.step_row(self._feature_row(frame_bgr, radar_res, t))
