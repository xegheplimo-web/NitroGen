"""Read the FC Online radar/minimap into a low-dimensional state (research item #3).

The HUD carries a 2-D pitch map at bottom-centre: one dot per visible player plus the ball.
`acdemeg/FifaBot` showed a full radar->rules->keys bot works on FIFA 19, so this crop is the
cheapest structured state the project can get -- vision-only, no memory reading, usable both as
an auxiliary training signal (the radar survives inside every recorded 256x256 frame) and as
input to a future rule layer (near the opponent box -> shoot; stuck -> recover).

Coordinates are fractional so the same box works on the full-res DXGI frame and on the saved
256x256 JPEGs. Blob positions are normalised inside the box: x=0 left goal, x=1 right goal,
y=0 own half top edge, y=1 bottom edge -- i.e. pitch coordinates directly.

Detection (v2, calibrated 2026-10-22 on real frames, see --sweep):
  the crop is normalised to a fixed WORK_W x WORK_H (200x109) work image -- INTER_AREA down or
  INTER_CUBIC up -- so every capture resolution sees dots at the same ~6-10px scale. A dot is
  then a small *local* contrast bump, not just an off-background pixel: the mask keeps pixels
  where BOTH a DoG band-pass (k1 x k2 on gray, |response| > DOG_THR=10) and a modest
  background-difference floor (>DIFF_LO=15) hold, with a 2px border cleared (the radar panel
  edge produces edge responses). Shape filters keep compact blobs: 3<=area<=160,
  aspect<=2.2, fill>=0.30.

  Why not plain bg-diff like v1: at thr=45 it found 14/23 dots (dots merge into the pitch-line
  network and get filtered); the DoG response isolates small bumps regardless of the lines.

  Measured (real commands, real frames):
    out/fc/_preflight_now.png (2721x2041, native DXGI)      -> 23 blobs
    out/fc/ui_20261022_005857/hud/*.jpg (960px live frames) -> median 23 blobs
    out/fc/ui_20261022_005857/frames/*.jpg (256x256, 4981f) -> median 29, n==0 on 301 (6.0%)
    (the zeros are kickoff/celebration shots where the radar is genuinely not rendered;
    verified visually). Live loop cost ~2.4 ms/frame at native res (30-frame average).

  Resolution dependence: the constants above are calibrated for the native DXGI capture
  (~2721x2041) and still work on 256x256, but JPEG+downscale washes dot colour hard: a
  red core that reads r-excess ~45-140 at native res reads only ~-3..+15 at 256px, so
  the own/opp boundary there is warm-vs-green dark cores rather than red-vs-rest (see
  classify_blob_rgb). Positions are unaffected. Older runs' radar.jsonl blobs keep their
  full-res whole-component colours.

  Team split is deterministic (colour rules on the source-sampled blob core, see
  classify_blob_rgb): 'own' = white-ring/black dots (+ the blue selected-player marker),
  'opp' = red dots, 'marker' = the yellow '+' cursor, 'other' = anything else (mostly line
  fragments / grass texture). Convention note: own = the non-red side; if the bot ever plays
  the red side, flip it at the consumer level.

    python agent/radar.py out/fc/ui_xxx/frames/005338.jpg --debug out/fc/radar_debug.jpg
    python agent/radar.py --sweep out/fc/_preflight_now.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Measured on a 960x719 HUD snapshot (fcduyai vs AI, 2026-10-21): radar spans x~390-578, y~580-678
# with a few % of margin added. FO4 keeps the radar anchored bottom-centre at any resolution.
RADAR_BOX = (0.395, 0.795, 0.615, 0.955)  # x0, y0, x1, y1 as frame fractions

# --- detection constants (calibrated on the frames listed in the docstring) ---
WORK_W, WORK_H = 200, 109   # every crop is rescaled here so dot scale is resolution-free
DOG_K1, DOG_K2 = 5, 11      # DoG band-pass kernel sizes (dot ~6-10px at work res)
DOG_THR = 10                # |DoG| response floor for a pixel to be "dot-like"
DIFF_LO = 15                # max-channel |px - bg| floor; kills pure grass texture
BORDER_PX = 2               # ignore the outer 2px of the work image (panel edge responses)
MIN_AREA, MAX_AREA = 3, 160 # a dot is ~5-30px at work res; >160 is a merged line cluster
MAX_ASPECT = 2.2            # dots are roundish; lines are elongated
MIN_FILL = 0.30             # area / (w*h) -- dots fill their box, sparse line bits do not
MASK_FRAC_MAX = 0.20        # >20% of the crop lit = banner/menu, not a radar
BIGGEST_FRAC_MAX = 0.12     # one component covering >12% = a banner, not dots
N_MAX = 45                  # a real radar shows ~23; far more = scene noise, flag ok=False


def crop_radar(frame_rgb: np.ndarray, box: tuple = RADAR_BOX) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    x0, y0, x1, y1 = box
    return frame_rgb[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def classify_blob_rgb(r: float, g: float, b: float) -> str:
    """Deterministic colour split of one radar dot into own/opp/marker/other.

    Operates on the blob's rgb as stored in radar.jsonl / returned by extract(). extract()
    stores the blob's core colour sampled in source space over the component's cover rect:
    the mean of its yellow pixels when any are present (the '+' cursor), else the
    warmest-quartile mean when it is clearly red, else the brightest-quartile mean for
    light-cored dots, else the darkest-quartile mean for dark-cored dots. Older
    radar.jsonl rows carry whole-component means, which classify the same way except the
    '+' marker and the weakest red dots.

    Re-measured clusters (this sampling, 2026-10-22): native preflight reds store
    r-excess ~45-140 (e.g. (165,17,28)), the marker stores ~(229-242,168-178,0), white
    ring dots store bright means with min-channel ~150-230. On 256x256 JPEG frames the
    maroon red core is crushed to warm-neutral dark: truth-labelled against full-res
    radar.jsonl positions, real red cores read darkest-quartile r-excess -3..+15 while
    own-team black cores stay green-tinted (<=-5). Only ~40% of true 256px red dots
    carry a usable warm signal and ~20% of dark fragments land warm-neutral by JPEG
    noise, so at that resolution 'opp' means "dark core that is not green" -- partial
    recall, deterministic, and the best the surviving chroma supports.
    """
    r, g, b = float(r), float(g), float(b)
    mx, mn = max(r, g, b), min(r, g, b)
    # yellow '+' cursor: strong r&g (r >= g on the sampled mean), almost no b, and BRIGHT.
    if min(r, g) - b >= 35 and min(r, g) >= 120 and r >= g:
        return "marker"
    # red dots: rex ~45-140 native, -3..+15 for surviving cores at 256px. Two bounds:
    # rex >= 18 is unambiguous red at any brightness; rex >= -4 on a NON-BRIGHT core is
    # the measured midpoint between red cores (-3..15) and own black cores (<=-5) at
    # 256px. The mx<150 rider keeps neutral-bright cores (white dots wash to rex -4..-7)
    # on the own side.
    if r - max(g, b) >= 18 or (r - max(g, b) >= -4 and mx < 150):
        return "opp"
    if b - max(r, g) >= 18:
        return "own"             # blue selected-player marker counts as own side
    if mn >= 95:
        return "own"             # white dots: bright low-sat core (~150-230 native,
                                 # washing to ~95-130 at 256px)
    if mx < 95 and g - max(r, b) <= 15:
        return "own"             # black centres/ring fragments: dark but neutral, not green
    return "other"               # greenish mid-tone = grass/line fragment, not a dot


# --- ball-pick constants (D-31: static pitch-mark artifact fix, 2026-11-01) ---
# The bug, confirmed on two independent datasets: grey pitch-mark dots (penalty
# spots, box corners, centre-mark) satisfy the old "smallest bright 'own' blob"
# rule and win because they measure SMALLER than the real ball (T1-r2: area 5-7
# rgb ~143,160,130 picked in 50% of trials; s3dc1: (0.085,0.6651) x1067,
# (0.1806,0.5424) x823, (0.4742,0.107) x388 -- 15% of frames in static stretches).
BALL_MIN_AREA = 8        # size floor: pitch marks read area 5-7, the ball is player-ish
BALL_TINY_RGB = 175      # ...but a *saturated-white* speck below the floor still counts:
                         # the ball dot washes to area ~5 on 256px frames (rgb ~250);
                         # grass marks are grey-green and never reach 175.
BALL_MIN_RGB = 95        # base brightness floor (the legacy 'bright own' rule)
BALL_BRIGHT_RGB = 165    # bright tier: ball is saturated white (~200-250 even washed);
                         # pitch marks top out ~160 (p90 ~155 on s3dc1).
BALL_POS_EPS = 0.005     # ~1px at the 200px work res -- 'same spot' incl. sub-pixel jitter
BALL_STATIC_FRAMES = 3   # position frozen >=N consecutive processed frames -> not the ball
BALL_FIXTURE_HITS = 4    # position in the dot set >=N of last window -> pitch fixture
BALL_FIXTURE_WIN = 90    # window in processed frames (~7.5 s at 12 fps)
BALL_FIXTURE_CELL = 0.01 # position quantization for fixture counting (~2px)
BALL_JUMP_MAX = 0.35     # ball does not teleport mid-play (goal kick/cut -> free pick)
BALL_FORGET_S = 2.0      # tracking memory in seconds (frame fallback: ~2s at 12 fps)


def _ball_candidates(blobs: list) -> list:
    """Pool of ball-candidate blobs for one frame (per-frame rules only).

    Same band as the legacy pick_ball -- 'own' cls, >=4 own blobs and >=1
    player-sized blob for a sane median, area <= 0.7*median(big) -- plus the
    size floor: area >= BALL_MIN_AREA unless the blob is saturated white
    (min(rgb) >= BALL_TINY_RGB, the ball dot when it washes small). The band's
    lower edge dropped 6->MIN_AREA so the saturated-tiny exception can see the
    ball at all; grey sub-8 blobs stay excluded by the compound rule.
    """
    light = [bl for bl in blobs if bl.get("cls") == "own"]
    big = [bl["area"] for bl in light if bl["area"] >= BALL_MIN_AREA]
    if len(light) < 4 or not big:
        return []
    med = float(np.median(big))
    return [bl for bl in light
            if MIN_AREA <= bl["area"] <= 0.7 * med
            and min(bl["r"], bl["g"], bl["b"]) >= BALL_MIN_RGB
            and (bl["area"] >= BALL_MIN_AREA
                 or min(bl["r"], bl["g"], bl["b"]) >= BALL_TINY_RGB)]


def _ball_choose(cands: list) -> dict | None:
    """Static preference inside the pool: bright tier first (the ball is whiter
    than grass marks), then the legacy smallest-(area, x, y) key."""
    bright = [bl for bl in cands if min(bl["r"], bl["g"], bl["b"]) >= BALL_BRIGHT_RGB]
    # T-136: bright is a REQUIREMENT, not a preference. Live evidence
    # (out/fc/live_20261103_gru2, 941 frames): the old `bright or cands` fallback
    # locked onto a dull area-5 blob (rgb 163,174,155) at a fixed (0.16,0.54) in
    # 53% of frames -- a static pitch mark -- and movement steered there all match.
    # No bright candidate now means "no ball", which the overlay treats as idle.
    return min(bright, key=lambda bl: (bl["area"], bl["x"], bl["y"])) if bright else None


def pick_ball(blobs: list) -> dict | None:
    """Ball candidate = smallest *bright* 'own'-coloured blob inside the player-size band.

    On the radar the ball is drawn ~half a player dot across and bright white. Border
    fragments dominate the tiny-blob pool and goalies come out small too, so this is a
    heuristic -- deterministic, but treat the result as 'ball candidate' and prefer reading
    positions out of own/opp directly. Needs >=4 light blobs for a sane median.

    Stateless per-frame pick. D-31 hardening: size floor area>=8 (grey pitch
    marks read 5-7) with a saturated-white exception for the washed ball, and a
    bright tier (min-rgb>=165) preferred over grey candidates. Static pitch
    marks that share the ball's size/brightness need frame history -- use
    BallPicker for sequences (it rejects positions frozen >=3 frames and
    re-occurring fixture cells).
    """
    return _ball_choose(_ball_candidates(blobs))


class BallPicker:
    """Temporal ball picker: pick_ball + history-based pitch-mark rejection.

    Pitch marks are fixed grass features: their radar dots sit bit-identical
    (modulo ~1px jitter) for seconds to minutes, while the ball keeps moving or
    changes owner. Feed consecutive frames' blob lists; a candidate is rejected
    when its position
      * stayed within BALL_POS_EPS in ALL of the last BALL_STATIC_FRAMES-1
        processed frames (>=3 consecutive sightings incl. current), or
      * appeared >=BALL_FIXTURE_HITS times inside the last BALL_FIXTURE_WIN
        processed frames (flickering marks that drop out and return).
    Rejection is by position, so a stationary *ball* is dropped too during
    dead-ball freezes -- accepted trade-off: 'no pick' beats 'wrong ball'.

    Among survivors, pick prefers the blob nearest the previous pick when the
    track is fresh (<=BALL_FORGET_S, or ~2s of frames when t is not given) and
    within BALL_JUMP_MAX; otherwise the static _ball_choose preference applies.

    pick_ball() stays stateless for backward compatibility -- BallPicker is the
    fixed version for sequences (radar.jsonl replays, live record loops).
    """

    def __init__(self, static_frames: int = BALL_STATIC_FRAMES,
                 pos_eps: float = BALL_POS_EPS,
                 fixture_hits: int = BALL_FIXTURE_HITS,
                 fixture_win: int = BALL_FIXTURE_WIN,
                 fixture_cell: float = BALL_FIXTURE_CELL,
                 jump_max: float = BALL_JUMP_MAX,
                 forget_s: float = BALL_FORGET_S):
        self.static_frames = static_frames
        self.pos_eps = pos_eps
        self.fixture_hits = fixture_hits
        self.fixture_win = fixture_win
        self.fixture_cell = fixture_cell
        self.jump_max = jump_max
        self.forget_s = forget_s
        self.forget_frames = max(2, int(round(forget_s * 12)))  # ~12 fps feed
        self.reset()

    def reset(self) -> None:
        self._hist = deque(maxlen=max(0, self.static_frames - 1))  # recent frames' (x,y)
        self._obs = deque()            # (frame_idx, cell) observations for fixtures
        self._counts = Counter()
        self._fi = 0                   # processed-frame counter (window bookkeeping)
        self._prev = None              # (x, y) of last pick
        self._prev_t = None
        self._prev_fi = None

    def _cell(self, x: float, y: float) -> tuple:
        c = self.fixture_cell
        return (round(x / c), round(y / c))

    def _is_static(self, x: float, y: float) -> bool:
        """Position within pos_eps occupied in ALL recent frames + current."""
        run = 1
        for hset in self._hist:        # appendleft -> most recent first
            if any(abs(hx - x) <= self.pos_eps and abs(hy - y) <= self.pos_eps
                   for hx, hy in hset):
                run += 1
            else:
                break
        return run >= self.static_frames

    def _is_fixture(self, x: float, y: float) -> bool:
        """Position (cell +-eps neighbourhood) seen >=fixture_hits in window."""
        cl = self._cell(x, y)
        near = sum(self._counts.get((cl[0] + dx, cl[1] + dy), 0)
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        return near >= self.fixture_hits

    @staticmethod
    def _fixture_members(blobs: list) -> list:
        """Dots counted toward fixture stats: own-cls area>=4 bright-ish.

        Relaxed vs the candidate band on purpose: marks flicker below the band
        (area drops to 4-6) and would escape cumulative counting. Own-cls only
        keeps standing opponents from polluting cells the ball may visit.
        """
        return [b for b in blobs if b.get("cls") == "own" and b["area"] >= 4
                and min(b["r"], b["g"], b["b"]) >= BALL_MIN_RGB]

    def _prev_fresh(self, t: float | None) -> bool:
        if self._prev is None:
            return False
        if t is not None:
            return (t - self._prev_t) <= self.forget_s
        return (self._fi - self._prev_fi) <= self.forget_frames

    def pick(self, blobs: list, t: float | None = None) -> dict | None:
        """Next ball candidate given this frame's blobs (+ optional time s)."""
        self._fi += 1
        while self._obs and self._obs[0][0] < self._fi - self.fixture_win:
            _f, cl = self._obs.popleft()
            self._counts[cl] -= 1
            if self._counts[cl] <= 0:
                del self._counts[cl]
        kept = [bl for bl in _ball_candidates(blobs)
                if not self._is_static(bl["x"], bl["y"])
                and not self._is_fixture(bl["x"], bl["y"])]
        pick = None
        if kept:
            if self._prev_fresh(t):
                px, py = self._prev
                near = [bl for bl in kept
                        if math.hypot(bl["x"] - px, bl["y"] - py) <= self.jump_max]
                if near:
                    pick = min(near,
                               key=lambda bl: math.hypot(bl["x"] - px, bl["y"] - py))
            if pick is None:
                pick = _ball_choose(kept)
        # register history AFTER scoring: counts only cover previous frames
        self._hist.appendleft([(b["x"], b["y"]) for b in blobs])
        for b in self._fixture_members(blobs):
            cl = self._cell(b["x"], b["y"])
            self._obs.append((self._fi, cl))
            self._counts[cl] += 1
        if pick is not None:
            self._prev = (pick["x"], pick["y"])
            self._prev_t = t
            self._prev_fi = self._fi
        return pick


def _work_view(crop: np.ndarray) -> np.ndarray:
    """Normalise the radar crop to WORK_W x WORK_H so all constants are resolution-free."""
    interp = cv2.INTER_AREA if crop.shape[1] > WORK_W else cv2.INTER_CUBIC
    return cv2.resize(crop, (WORK_W, WORK_H), interpolation=interp)


def extract(frame_rgb: np.ndarray, box: tuple = RADAR_BOX,
            picker: "BallPicker | None" = None) -> dict:
    """Segment coloured dots on the radar.

    Returns {"ok": bool, "n": int, "blobs": [{"x","y","area","r","g","b","cls"} ...],
             "own": [blob...], "opp": [blob...], "ball": blob|None, "box": [px ...]}.
    `ok=False` means the radar area did not look like a radar (menu/cutscene/kickoff cam) --
    caller should treat the state as absent rather than as an empty pitch.
    `picker` (optional): a shared BallPicker for the "ball" field -- gives the
    temporal pitch-mark rejection to live extract loops; omit for the stateless
    pick_ball (legacy behaviour).
    """
    empty = {"ok": False, "n": 0, "blobs": [], "own": [], "opp": [], "ball": None}
    crop = crop_radar(frame_rgb, box)
    if crop.size == 0:
        return {**empty, "box": []}
    work = _work_view(crop)
    h, w = work.shape[:2]
    sh, sw = crop.shape[:2]
    bg = np.median(work.reshape(-1, 3), axis=0)
    # The radar bg is a dark green patch; menus/cutscenes occupying the same screen area have
    # navy/black/neutral backgrounds whose content diffs into fake "player" blobs.
    bg_ok = (bg[1] - max(bg[0], bg[2])) > 8 and bg.max() < 150
    if not bg_ok:
        return {**empty, "box": list(box)}

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    near = cv2.GaussianBlur(gray, (DOG_K1, DOG_K1), 0).astype(np.int16)
    far = cv2.GaussianBlur(gray, (DOG_K2, DOG_K2), 0).astype(np.int16)
    dog = near - far
    resp = np.maximum(dog, -dog)                          # both dark and bright bumps
    diff = np.abs(work.astype(np.int16) - bg).max(axis=2)  # distance from the green bg
    mask = ((resp > DOG_THR) & (diff > DIFF_LO)).astype(np.uint8) * 255
    mask[:BORDER_PX, :] = 0
    mask[-BORDER_PX:, :] = 0
    mask[:, :BORDER_PX] = 0
    mask[:, -BORDER_PX:] = 0

    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # A real radar lights dots + thin lines only (~5-10% of pixels); a translucent scoreboard
    # or replay banner diffs/responds as one huge region -- that is not a radar.
    mask_frac = float(mask.mean()) / 255.0
    biggest = max((int(stats[k, cv2.CC_STAT_AREA]) for k in range(1, n)), default=0)
    if mask_frac > MASK_FRAC_MAX or biggest > BIGGEST_FRAC_MAX * h * w:
        return {**empty, "box": list(box)}

    sx, sy = sw / w, sh / h
    blobs = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < MIN_AREA or area > MAX_AREA:
            continue
        if bw / max(bh, 1) > MAX_ASPECT or bh / max(bw, 1) > MAX_ASPECT:
            continue
        if area / float(bw * bh) < MIN_FILL:
            continue
        ys, xs = np.where(lab == k)
        if len(xs) == 0:
            continue
        # Core colour, sampled in SOURCE space over the component's continuous cover
        # (the axis-aligned rect covered by its work-space pixels). Two sampling bugs
        # made the team split dead: (a) the centroid lands on the black ring drawn
        # around every radar dot, so a red opponent sampled black and classified
        # 'own'; (b) on 256px frames the ~3.6x work->source upscale makes a per-pixel
        # nearest map miss the coloured core by 1-2px, so the cover rect is used
        # rather than remapped component pixels.
        x0 = max(0, int(xs.min() * sx))
        x1 = min(sw, int(np.ceil((xs.max() + 1) * sx)))
        y0 = max(0, int(ys.min() * sy))
        y1 = min(sh, int(np.ceil((ys.max() + 1) * sy)))
        px = crop[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        kk = max(1, len(px) // 4)
        bri = px.max(axis=1)
        rg = px[:, 0] - px[:, 1]
        mn_ = px[:, :2].min(axis=1)
        warm = px[np.argsort(rg)[-kk:]].mean(axis=0)     # reddest quartile
        bright = px[np.argsort(bri)[-kk:]].mean(axis=0)  # lightest quartile
        dark = px[np.argsort(bri)[:kk]].mean(axis=0)     # darkest quartile
        ymask = (mn_ >= 110) & (mn_ - px[:, 2] >= 35)
        # Which mean is the dot's core colour: '+' cursor pixels first, then a
        # clearly red core (warm rex >= 25 only fires at native res, where red
        # cores read rex ~45-140), then a bright core (white/blue dots), else the
        # dark core -- at 256px the own/opp split lives there as warm-vs-green
        # dark means (measured -3..+15 red vs <=-5 own; see classify_blob_rgb).
        if ymask.any():
            core = px[ymask].mean(axis=0)
        elif warm[0] - max(warm[1], warm[2]) >= 25:
            core = warm
        elif bright.max() >= 150:
            core = bright
        else:
            core = dark
        r, g, b = int(core[0]), int(core[1]), int(core[2])
        cls = classify_blob_rgb(r, g, b)
        blobs.append({"x": round(float(cent[k][0]) / w, 4), "y": round(float(cent[k][1]) / h, 4),
                      "area": area, "r": r, "g": g, "b": b, "cls": cls})

    # Team lists are capped at a football side and ordered deterministically: rank by area
    # (biggest = most dot-like) then position, emit in scan order for a stable layout.
    def _side(name: str) -> list:
        cands = sorted([bl for bl in blobs if bl["cls"] == name],
                       key=lambda bl: (-bl["area"], bl["x"], bl["y"]))[:11]
        return sorted(cands, key=lambda bl: (bl["x"], bl["y"]))

    ball = picker.pick(blobs) if picker is not None else pick_ball(blobs)
    ok = 0 < len(blobs) <= N_MAX
    return {"ok": ok, "n": len(blobs), "blobs": blobs,
            "own": _side("own"), "opp": _side("opp"), "ball": ball, "box": list(box)}


def annotate(frame_rgb: np.ndarray, res: dict, box: tuple = RADAR_BOX) -> np.ndarray:
    """Draw the radar box + detected blobs onto a copy of the frame (debug aid)."""
    img = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
    cv2.rectangle(img, p0, p1, (0, 255, 255), 1)
    bw, bh = p1[0] - p0[0], p1[1] - p0[1]
    colour = {"own": (255, 255, 255), "opp": (0, 0, 255), "marker": (0, 255, 255),
              "other": (255, 0, 255)}
    for blob in res.get("blobs", []):
        cx = p0[0] + int(blob["x"] * bw)
        cy = p0[1] + int(blob["y"] * bh)
        cv2.circle(img, (cx, cy), 3, colour.get(blob.get("cls"), (200, 200, 200)), -1)
    ball = res.get("ball")
    if ball:
        cv2.circle(img, (p0[0] + int(ball["x"] * bw), p0[1] + int(ball["y"] * bh)),
                   5, (255, 255, 0), 1)
    return img


def _accept(mask: np.ndarray) -> tuple[int, int]:
    """(components, accepted dots) of a binary mask under the production shape filters."""
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = dots = 0
    h, w = mask.shape[:2]
    for k in range(1, n):
        a = int(stats[k, cv2.CC_STAT_AREA])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        if a < MIN_AREA or a > MAX_AREA:
            continue
        comps += 1
        if bw / max(bh, 1) > MAX_ASPECT or bh / max(bw, 1) > MAX_ASPECT:
            continue
        if a / float(bw * bh) < MIN_FILL:
            continue
        dots += 1
    return comps, dots


def sweep(frame_rgb: np.ndarray, box: tuple = RADAR_BOX) -> None:
    """Print the calibration table for one frame: classic bg-diff sweep + production result."""
    crop = crop_radar(frame_rgb, box)
    work = _work_view(crop)
    h, w = work.shape[:2]
    bg = np.median(work.reshape(-1, 3), axis=0)
    print(f"crop {crop.shape[1]}x{crop.shape[0]} -> work {w}x{h}  "
          f"bg median rgb=({bg[0]:.0f} {bg[1]:.0f} {bg[2]:.0f})")
    print("\nclassic bg-diff sweep  (mask = max|px - bg| > thr; dots = shape-filtered)")
    print(f"{'thr':>4} {'components':>10} {'accepted dots':>13}")
    diff = np.abs(work.astype(np.int16) - bg).max(axis=2)
    for thr in range(20, 91, 5):
        mask = (diff > thr).astype(np.uint8) * 255
        comps, dots = _accept(mask)
        print(f"{thr:>4} {comps:>10} {dots:>13}")
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    near = cv2.GaussianBlur(gray, (DOG_K1, DOG_K1), 0).astype(np.int16)
    far = cv2.GaussianBlur(gray, (DOG_K2, DOG_K2), 0).astype(np.int16)
    dog = near - far
    resp = np.maximum(dog, -dog)
    print("\nproduction DoG+diff sweep  (mask = |DoG(5,11)| > resp_thr AND diff > 15, 2px border)")
    print(f"{'resp_thr':>8} {'components':>10} {'accepted dots':>13}")
    for thr in (5, 7, 9, 10, 11, 13, 15, 20, 25):
        mask = ((resp > thr) & (diff > DIFF_LO)).astype(np.uint8) * 255
        mask[:BORDER_PX, :] = 0
        mask[-BORDER_PX:, :] = 0
        mask[:, :BORDER_PX] = 0
        mask[:, -BORDER_PX:] = 0
        comps, dots = _accept(mask)
        mark = "  <== DOG_THR" if thr == DOG_THR else ""
        print(f"{thr:>8} {comps:>10} {dots:>13}{mark}")
    res = extract(frame_rgb, box)
    own, opp = len(res["own"]), len(res["opp"])
    n_cls = {}
    for bl in res["blobs"]:
        n_cls[bl["cls"]] = n_cls.get(bl["cls"], 0) + 1
    print(f"\nextract() -> ok={res['ok']} n={res['n']} classes={n_cls} "
          f"own={own} opp={opp} ball={res['ball']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame", help="a saved frame (any resolution, RGB jpg/png)")
    ap.add_argument("--sweep", "-s", action="store_true",
                    help="print the threshold calibration tables for this frame")
    ap.add_argument("--debug", default=None, help="write an annotated copy of the frame here")
    ap.add_argument("--box", default=None, help="override x0,y0,x1,y1 fractions")
    args = ap.parse_args()

    box = RADAR_BOX
    if args.box:
        box = tuple(float(v) for v in args.box.split(","))
        if len(box) != 4:
            print("[abort] --box cần 4 số x0,y0,x1,y1")
            return 2
    img = cv2.imread(args.frame, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[abort] không đọc được {args.frame}")
        return 2
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if args.sweep:
        sweep(rgb, box)
        return 0
    res = extract(rgb, box)
    print(json.dumps(res, ensure_ascii=False))
    if args.debug:
        cv2.imwrite(args.debug, annotate(rgb, res, box))
        print(f"[debug] {args.debug}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
