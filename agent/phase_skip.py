"""Auto-advance FC Online 'waiting' screens so a session never stalls: entrance walkouts / load screens,
half-time substitution break, goal replays, post screens. The bot presses the continue key ONLY when OCR
of the full-res frame matches an explicit advance prompt, and it logs every decision with a thumbnail so
the prompt->key map can be refined from real evidence instead of guesses.

Rules (learned from D-014/D-016 safety work):
- Never blind-press: a press requires a matched prompt in the OCR text of the CURRENT frame.
- Only one key: B ("back/continue" across the FIFA-family UI). START is never pressed: it opens the pause
  menu mid-match. Skip key = the PASS button (keyboard "S" per Sep 18/10: "cac tinh huong bo qua ... la an
  nut S tren ban phim"); on the virtual pad that is the gamepad A button ("A" in menu_driver). B (back) did NOT skip; kept as PHASE_KEY env override.
- Matching is token-based with 1-edit tolerance: Windows OCR regularly corrupts Vietnamese diacritics
  (measured: "Gọi cầu thủ" -> "Goi cau thå"), so exact phrases alone are too brittle.
- Rate-limited: OCR at most every OCR_EVERY seconds, presses at most one per COOLDOWN, hard cap per run.
- Press-once mode: after a press the skipper LOCKS -- no further press until the frame stream returns to
  the pitch (caller calls on_pitch()) OR a materially different waiting screen is confirmed (2 consecutive
  OCR ticks, similarity < PHASE_NEW_SIM=0.55). Presses require WAIT_CONFIRMED (same prompt on 2 consecutive
  ticks). A locked screen that never changes after PHASE_STALL_S=30 s gets a "stuck" log - NO auto re-press.
  Motivated by a live session that pressed B 3x in 7 s on one replay->card screen cluster.
- Caller guarantees the frame is (a) not pitch-like and (b) the game window is foreground.
- Output: <record>/phases/phase_*.jpg + phase_log.jsonl (one row per OCR decision). Nothing here ever
  enters the training labels: it is separate from episode.jsonl on purpose.
"""

from __future__ import annotations

import asyncio
import json
import difflib
import os
import re
import time
import unicodedata
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO / "out" / "fc"


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = "".join(c if c.isalnum() or c == " " else " " for c in t)
    return " ".join(t.split())


def _tok_eq(a: str, b: str) -> bool:
    """Token equality with a single-edit tolerance (OCR noise).

    Length >= 2 is deliberate: measured on a real post-match screen, Windows OCR read "Bỏ qua"
    as "bd qua" -- a 1-substitution error on a 2-character word. Single-token prompt groups are
    all >= 4 characters; short tokens only appear inside multi-token groups, which keeps the
    looser tolerance safe against false positives.
    """
    if a == b:
        return True
    if len(a) < 2 or len(b) < 2 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(c1 != c2 for c1, c2 in zip(a, b)) <= 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    if len(s) < 4:
        return False  # insertion/deletion noise is trusted only on longer words: "tuc" must NOT match "truc" (truc tiep = live broadcast)
    i = j = diff = 0
    while i < len(s) and j < len(t):
        if s[i] == t[j]:
            i += 1
            j += 1
            continue
        diff += 1
        if diff > 1:
            return False
        j += 1
    return True


# Each prompt is a tuple of tokens that must appear as an ORDERED ADJACENT phrase in the frame
# text (fuzzy per token) or as one fused blob -- P0b: scattered token positions are OCR noise
# (measured: 'an nut' satisfied by 'al'+'sut' metres apart on live HUD, 'bo qua' by 'ko'+'quy').
# Single-token groups keep the token-set match. Kept deliberately specific to avoid false presses.
ADVANCE_PROMPTS = (
    ("tiep", "tuc"),          # Tiếp tục
    ("continue",),
    ("bo", "qua"),            # Bỏ qua
    ("skip",),
    ("het", "hiep"),          # Hết hiệp 1 (halftime stats title; P0b: covers n=81-style screens)
    ("hiep", "2"),            # Hiệp 1/Hiệp 2 banners: numeral required so "truc tiep" cannot match
    ("hiep", "1"),
    ("thay", "nguoi"),        # Thay người
    ("goi", "cau"),           # Gọi cầu thủ (sub screen)
    ("doi", "hinh"),          # Đội hình
    ("xem", "lai"),           # Xem lại (replay)
    ("replay",),
    ("nhan", "nut"),          # "Nhấn nút để tiếp tục"
    ("bat", "dau"),           # Bắt đầu
    ("xac", "nhan"),          # Xác nhận (lineup/pause confirm boards; esc keeps it off other menus)
)
# P0b removals (measured 100% mis-press over 3 audited runs, 0 legit presses):
# - ("half",): the token only ever appears as the stadium-jumbotron/scoreboard column header
#   "HOME VISITOR HALF" on LIVE frames (8/8 hits mis). Real halftime screens say "Hết hiệp".
# - ("an", "nut"): only ever matched scattered noise ('al'+'sut'); "Nhấn nút" covers the real UI.

# Windows OCR often renders "Bỏ qua" as ONE fused blob: measured live 18/10 on the lineup board:
# "Böqu@t" -> "boqut", "bo quaf" -> "boquaf", "bo qu@" -> "boqu". Token matching alone misses these,
# so also scan the space-stripped text for fused forms. Benign + press-once + 2-tick confirmed.
FUSED_PROMPTS = (
    ("boqu", "bo qua"),
    ("tieptuc", "tiep tuc"),
    ("batdau", "bat dau"),
    ("nhannut", "nhan nut"),
    ("hethip", "het hiep"),   # "Hết hiệp" OCR-split as "het hi p 1" (measured n=81 halftime stats)
    ("hethiop", "het hiep"),  # "het hiop" fused variant (measured run_20261021 halftime stats)
)

# ---------------------------------------------------------------- context guards (P0b, D-026 audit)
# Replay/skip overlays legitimately sit ON live frames (green-bg "Bỏ qua" on a goal replay), so they
# stay pressable everywhere. Every other prompt is a waiting-room prompt that must never fire on a
# live-match frame (pressing A there = pass/shoot into live play) or on the settings menu.
SAFE_OVERLAY_HITS = {"bo qua", "skip", "xem lai", "replay", "tiep tuc", "continue"}

# Prompts whose words also appear on live-match HUD / stadium jumbotron / broadcast overlays
# ("LT Goi cau thu" control hint, "HOME VISITOR HALF" jumbotron, "HIEP 1" kickoff banner,
# pause-menu "Doi hinh"/"Thay nguoi"/"Xac nhan" entries). Denied when the frame looks live.
LIVE_RISKY_HITS = {"hiep 1", "hiep 2", "goi cau", "thay nguoi", "doi hinh",
                   "nhan nut", "bat dau", "xac nhan"}

# A frame "looks live" when it carries game-HUD furniture. Strong alone: control-hint buttons
# (LT/RT/LS glyphs OCR'd as 'lt'/'rt'/'ls') and the jumbotron word 'visitor' ("HOME VISITOR HALF").
# Weaker HUD words (vs AI badge, 1st/2nd, LB/RB, home) corroborate a match-clock pair "49 53"
# (':' is normalised to ' ' by _norm). Match-clock seconds are bound to 00-59 so lineup-screen
# stat noise ("4 1 1 99", "1 19" formations) cannot fake a clock without real HUD words too.
# 'al' is deliberately excluded: "voi AI" appears on pre-match lineup/practice screens.
_LIVE_CORE = {"lt", "rt", "ls", "visitor"}
_LIVE_HUD = {"vs", "1st", "2nd", "lb", "rb", "home"}
_CLOCK_RE = re.compile(r"\b\d{1,2}\s[0-5]\d\b")


def _looks_live(tok_set: set, texts: str) -> bool:
    """True when the OCR text carries live-match HUD furniture (not a waiting screen)."""
    if tok_set & _LIVE_CORE:
        return True
    return bool(tok_set & _LIVE_HUD) and bool(_CLOCK_RE.search(texts))


def _phrase_hit(group: tuple, toks: list, flat: str) -> bool:
    """Multi-token prompt present as ordered adjacent tokens (fuzzy per token) or one fused blob
    ("doihinhxi" for "Doi hinh XI"). Scattered matches are OCR noise -- measured P0b."""
    n = len(group)
    for i in range(len(toks) - n + 1):
        if all(_tok_eq(g, t) for g, t in zip(group, toks[i:i + n])):
            return True
    return "".join(group) in flat


class PhaseSkipper:
    """Stateful helper; call maybe_advance(frame_rgb, pad) from the runner's non-pitch branch."""

    KEY = os.environ.get("PHASE_KEY", "A")  # skip = PASS button (keyboard "S"); token = XUSB_GAMEPAD_A. B was wrong (Sep 18/10).
    OCR_EVERY = 1.2   # 2.5 -> 1.2 (18/10): measured OCR cost is only 0.07-0.22s/frame, so halving the
                      # tick cuts replay-skip latency to ~2.4-3.5s (2 confirm ticks + press)
    COOLDOWN = 3.0    # spacing between presses (2.5 -> 4.0 -> 3.0 alongside the faster tick)
    MAX_PRESSES = 200

    def __init__(self, log_dir: Path | str | None = None):
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        elif not SCRATCH.exists():
            SCRATCH.mkdir(parents=True, exist_ok=True)
        self.last_ocr = 0.0
        self.last_press = -1e9
        self.armed = True  # press-once mode: True = may press, False = locked until re-arm
        self.stall_s = float(os.environ.get("PHASE_STALL_S", "30"))    # WAIT_STUCK log threshold (no auto repress)
        self.new_sim = float(os.environ.get("PHASE_NEW_SIM", "0.55"))  # a MATERIAL new screen re-arms
        self.last_pressed_text = ""
        self.new_n = 0            # consecutive OCR ticks on a different screen while locked
        self.pending_hit = None   # WAIT_CONFIRMED: same prompt on 2 consecutive ticks before pressing
        self.pending_n = 0
        self.stuck_log_at = -1e9
        self.n = 0
        self.presses = 0
        self.disabled = False

    # ---------------------------------------------------------------- helpers
    def _write(self, row: dict) -> None:
        if not self.log_dir:
            return
        with (self.log_dir / "phase_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _save_thumb(self, frame_rgb, name: str) -> Path:
        # Full resolution on purpose: OCR reads the 2555px frame reliably and the 960px downscale can
        # drop every text line (measured on the half-time screen: 19 lines at full res, 0 at 960px).
        path = (self.log_dir if self.log_dir else SCRATCH) / name
        cv2.imwrite(str(path), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return path.resolve()

    def on_pitch(self) -> None:
        """Press-once mode: the pitch is back -> the next waiting screen may be pressed again.

        Do NOT clear the WAIT_CONFIRMED pending state here: waiting screens that sit on a green-ish
        background (post-match "Nhan nut bat dau lai", lineup boards) make the pitch gate flicker,
        and resetting pending_hit/pending_n on every flicker livelocks the confirmation so the
        prompt never gets pressed (measured live 18/10: prompt seen on ticks 16-18, never pressed).
        """
        self.new_n = 0
        if not self.armed:
            self.armed = True
            self._write({"n": self.n, "action": "rearm", "reason": "pitch"})

    @staticmethod
    def match_prompt(texts_normalised: str) -> str | None:
        toks = texts_normalised.split()
        tok_set = set(toks)
        flat = texts_normalised.replace(" ", "")
        live = _looks_live(tok_set, texts_normalised)
        # Mid-match menu screens that must not be prompt-pressed: the "Cai dat" settings list
        # (the word pair repeats as menu items, measured >=8x vs <=1 on a pause board) and the
        # in-match tactics board ("Doi hinh" tab + "1. Mac dinh" dropdown + "Xac nhan" -- the
        # latter would CONFIRM formation changes; measured P0b n=554/562).
        settings = flat.count("caidat") >= 2 or "macdinh" in flat
        for group in ADVANCE_PROMPTS:
            label = " ".join(group)
            if live and label in LIVE_RISKY_HITS:
                continue  # right words, wrong screen: HUD hint/jumbotron, not a waiting screen
            if settings and label not in SAFE_OVERLAY_HITS:
                continue
            if len(group) == 1:
                if any(_tok_eq(group[0], t) for t in tok_set):
                    return label
            elif _phrase_hit(group, toks, flat):
                return label
        for fused, label in FUSED_PROMPTS:  # OCR-fused renderings ("böqu@t" -> "boqut")
            if live and label in LIVE_RISKY_HITS:
                continue
            if settings and label not in SAFE_OVERLAY_HITS:
                continue
            if fused in flat:
                return label
        return None

    @staticmethod
    def _similar(a: str, b: str) -> float:
        """Cheap similarity between two normalised OCR texts (0..1)."""
        return difflib.SequenceMatcher(None, a, b).ratio()

    # ---------------------------------------------------------------- main call
    def maybe_advance(self, frame_rgb, pad, _lines=None, quiet=False) -> str | None:
        """Returns the matched prompt when a press was sent, else None. Never raises.

        _lines: test hook -- inject OCR output [(text, y, x)] instead of running Windows OCR.
        quiet: called from the PITCH branch too (goal/offside replays and entrance screens sit on a
               green background, so the pitch gate alone misses them): no-match ticks write one
               overwritten JPEG and no log rows; a match still leaves a phase_XXXX.jpg evidence frame.
        """
        if self.disabled:
            return None
        now = time.perf_counter()
        if now - self.last_ocr < self.OCR_EVERY:
            return None
        self.last_ocr = now
        self.n += 1
        if _lines is not None:
            lines = _lines
        else:
            try:
                from menu_driver import _ocr  # shared Windows-OCR wrapper
            except Exception as exc:  # pragma: no cover - environment dependent
                self._write({"n": self.n, "error": f"ocr import: {exc}"})
                return None
            try:
                name = "_quiet_last.jpg" if quiet else f"phase_{self.n:04d}.jpg"
                thumb = self._save_thumb(frame_rgb, name)
                lines = asyncio.run(_ocr(thumb))
            except Exception as exc:
                self._write({"n": self.n, "error": f"ocr run: {exc}"})
                return None

        texts = _norm(" ".join(t for t, _y, _x in lines))
        hit = self.match_prompt(texts)
        if hit is None:
            if not quiet:
                self._write({"n": self.n, "action": "none", "lines": len(lines), "head": texts[:160]})
            return None
        if quiet:
            self._save_thumb(frame_rgb, f"phase_{self.n:04d}.jpg")  # evidence for pitch-branch matches
        if not self.armed:
            sim = self._similar(texts, self.last_pressed_text) if self.last_pressed_text else 0.0
            if self.last_pressed_text and sim < self.new_sim:
                self.new_n += 1
                if self.new_n >= 2:  # a materially DIFFERENT screen, confirmed twice -> one press
                    self.armed = True
                    self.pending_hit = hit
                    self.pending_n = 2
                    self._write({"n": self.n, "action": "rearm", "reason": "new_screen",
                                 "hit": hit, "sim": round(sim, 2)})
                    print(f"[phase] REARM new screen (sim {sim:.2f}): {hit}", flush=True)
                else:
                    self._write({"n": self.n, "action": "new_wait", "hit": hit,
                                 "sim": round(sim, 2), "head": texts[:160]})
                    return None
            else:
                self.new_n = 0
                if now - self.last_press >= self.stall_s:
                    if now - self.stuck_log_at >= self.stall_s:
                        self.stuck_log_at = now
                        self._write({"n": self.n, "action": "stuck", "hit": hit,
                                     "since_press_s": round(now - self.last_press, 1), "head": texts[:160]})
                        print(f"[phase] WAIT_STUCK {int(now - self.last_press)}s on '{hit}'"
                              f" -- not re-pressing; needs check", flush=True)
                    return None
                self._write({"n": self.n, "action": "hold", "hit": hit,
                             "lock_s": round(now - self.last_press, 1), "head": texts[:160]})
                return None

        # WAIT_CONFIRMED: same prompt on 2 consecutive OCR ticks before any press
        if self.pending_hit == hit:
            self.pending_n += 1
        else:
            self.pending_hit = hit
            self.pending_n = 1
        if self.pending_n < 2:
            self._write({"n": self.n, "action": "wait_confirm", "hit": hit, "head": texts[:160]})
            return None

        if self.presses >= self.MAX_PRESSES:
            self.disabled = True
            self._write({"n": self.n, "action": "disable", "reason": "max presses"})
            return None
        if now - self.last_press < self.COOLDOWN:
            return None
        try:
            from menu_driver import press as md_press
            md_press(pad, self.KEY, 0.12)
        except Exception as exc:
            self._write({"n": self.n, "hit": hit, "error": f"press: {exc}"})
            return None
        self.last_press = now
        self.presses += 1
        self.armed = False  # press-once rev2: LOCK; re-arm on pitch or a confirmed NEW screen
        self.last_pressed_text = texts
        self.new_n = 0
        self.pending_hit = None
        self.pending_n = 0
        self._write({"n": self.n, "action": "press", "hit": hit, "key": self.KEY,
                     "presses_total": self.presses, "head": texts[:160]})
        print(f"[phase] PRESS {self.KEY} on '{hit}' (total {self.presses})", flush=True)
        return hit
