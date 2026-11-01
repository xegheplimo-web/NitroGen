"""Offline per-skill segmenter over recorded sessions (GATE-B / GAP_MATRIX #5).

GAP_MATRIX row "skill_tag segmentation" and SKILL_CATALOG both mark per-skill
tags MISSING: every VALID human frame exists, but nothing says which frames are
switches, passes, shots or defending. This tagger reads the recorded label
streams + radar.jsonl and emits candidate segments -- the data a later
per-skill sampler/curriculum consumes. It is a candidate tagger, not a verdict:
segments are heuristics for review/training, deterministic and pure over logs,
with no video decode (frames/ are never opened).

Sources (read-only):
  human sessions   dataset.jsonl label rows -- record_pad schema carries
                   "buttons" tokens (and "raw"/VK "keys"); the older record_fc
                   schema carries "keys" key NAMES (KeyZ->SOUTH, KeyQ->LB ...)
                   mapped through the same bindings the recorder documents.
  bot diagnostics  episode.jsonl label rows -- bot_eval is diagnostic evidence
                   (D-44: never training labels), still tagged for coverage.
  radar            radar.jsonl rows {i,t,ok,blobs} aligned to label rows on "i"
                   (file-name digits when "i" is absent). Without radar the
                   geometry-dependent tags degrade to null -- the required
                   "no tag for missing radar" behavior.

Segments (one skill_tags.jsonl row per candidate event):
  switch   LEFT_SHOULDER depress. Always tagged; when radar is present the
           evidence records the marker ('+' cursor = controlled player) jump
           so a later pass can score switch success like the T-106 tracker.
  pass     SOUTH depress AND a ball handoff inside --handoff-win-s: either the
           ball blob relocates >= --handoff-dist or the marker teleports
           >= --marker-jump (control moved to the receiver). Else null tag.
  shot     EAST depress AND the shooter (ball position, marker as fallback)
           sits in the opponent third at press time. Else null tag.
  defense  contiguous windows: radar ok + ball inside the own third + input
           active (any digital token or stick moved), merged across
           --merge-gap-s, emitted when >= --min-defense-s.
  other    everything else -- rows that trigger none of the above carry
           skill_tag=null with the reason recorded.

Geometry: radar x is normalized pitch -- 0 = left goal, 1 = right goal.
--attack-direction right|left|auto decides which third is the opponent's;
"auto" infers it per session from the median x of 'own' blobs (a team sits in
its own half on average). Own third is the opposite end.

    python -m agent.skill_tagger --sessions out/fc/dataset/session1 ... \\
        --out out/fc/skill_tags.jsonl
    python -m agent.skill_tagger --ledger E:/NitroGen-main/out/fc/ledger.jsonl \\
        --out out/fc/skill_tags.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # repo root -> agent.* import
sys.path.insert(0, str(REPO / "agent"))  # agent/    -> flat import

SCHEMA_VERSION = 1

# episode_type -> the label_source vocabulary dataset_qa uses downstream.
HUMAN_TYPES = {"human_demo", "human_correction", "human_pilot"}
EPISODE_TYPE_TO_LABEL = {"human_demo": "HUMAN",
                         "human_correction": "human_correction",
                         "human_pilot": "HUMAN",
                         "bot_eval": "bot_observation"}
SWITCH_BUTTON = "LEFT_SHOULDER"
PASS_BUTTON = "SOUTH"
SHOT_BUTTON = "EAST"
DIGITAL_TOKENS = ("SOUTH", "EAST", "WEST", "NORTH",
                  "LEFT_SHOULDER", "RIGHT_SHOULDER")

# record_fc-era key names -> action tokens: the canonical map shared with
# episode_finalize.py / build_bc_dataset.py (FO4 keyboard scheme: arrows are
# the stick, WASD/QEZC are the action buttons -- verified against session1's
# ledger counts: KeyD=3782->EAST, KeyE=1455->RIGHT_TRIGGER, KeyS=546->SOUTH).
KEY_NAME_TO_TOKEN = {
    "KeyS": "SOUTH", "KeyD": "EAST", "KeyA": "WEST", "KeyW": "NORTH",
    "KeyQ": "LEFT_SHOULDER", "KeyZ": "RIGHT_SHOULDER",
    "KeyC": "LEFT_TRIGGER", "KeyE": "RIGHT_TRIGGER"}
# record_pad keyboard source -> VK codes (its DEFAULT_KEY_MAP).
VK_TO_TOKEN = {0x51: "LEFT_SHOULDER", 0x45: "RIGHT_SHOULDER",
               0x5A: "SOUTH", 0x58: "EAST", 0x43: "WEST", 0x56: "NORTH",
               0x10: "RIGHT_TRIGGER", 0xA2: "LEFT_TRIGGER"}

THIRD = 1.0 / 3.0


@dataclass
class TagConfig:
    post_s: float = 2.0           # event segment length after the press
    handoff_win_s: float = 1.2    # pass: ball/marker must move inside this
    handoff_dist: float = 0.08    # ball relocation, pitch fraction
    marker_jump: float = 0.20     # marker displacement => control changed
    attack_direction: str = "right"   # right | left | auto
    min_defense_s: float = 0.8    # defense window min duration
    merge_gap_s: float = 0.5      # merge defense windows closer than this
    stick_eps: float = 0.1        # |lx|+|ly| above -> stick counts as active


# ------------------------------------------------------------- primitives
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _row_i(row: dict, pos: int) -> int | None:
    """Frame index: explicit "i", else frames/NNNNNN.jpg digits, else position."""
    if _num(row.get("i")):
        return int(row["i"])
    fn = row.get("file")
    if isinstance(fn, str):
        stem = Path(fn).stem
        if stem.isdigit():
            return int(stem)
    return pos


def _row_tokens(row: dict) -> set:
    """Action tokens a row claims, normalized across recorder schemas."""
    b = row.get("buttons")
    if isinstance(b, list):
        return {t for t in b if isinstance(t, str)}
    out = set()
    keys = row.get("keys")
    if isinstance(keys, list):
        for k in keys:
            if isinstance(k, str) and k in KEY_NAME_TO_TOKEN:
                out.add(KEY_NAME_TO_TOKEN[k])
            elif _num(k) and int(k) in VK_TO_TOKEN:
                out.add(VK_TO_TOKEN[int(k)])
    return out


def _row_active(row: dict, cfg: TagConfig) -> bool:
    """Input-active evidence: any digital token, trigger, or moved stick."""
    if _row_tokens(row):
        return True
    if (_num(row.get("lt")) and row["lt"] > 30) or \
            (_num(row.get("rt")) and row["rt"] > 30):
        return True
    if abs(row.get("lx") or 0) + abs(row.get("ly") or 0) > cfg.stick_eps:
        return True
    keys = row.get("keys")
    # any real key held (stick arrows, menu keys, unmapped) = input activity
    return isinstance(keys, list) and len(keys) > 0


def _pick_ball(blobs: list) -> dict | None:
    """Pure-python port of radar.pick_ball's band rules (radar.py needs cv2).

    Ball = the smallest bright 'own'-coloured blob inside the player-size band
    (>=4 own blobs for a sane median, area <= 0.7*median-of-big, brightness
    floors). A heuristic -- the candidate tagger only needs the same notion of
    "where the ball dot is" the live tools use.
    """
    own = [b for b in (blobs or []) if b.get("cls") == "own"]
    big = [b["area"] for b in own if _num(b.get("area")) and b["area"] >= 8]
    if len(own) < 4 or not big:
        return None
    med = statistics.median(big)
    cands = [b for b in own
             if _num(b.get("area")) and 3 <= b["area"] <= 0.7 * med
             and _num(b.get("r")) and _num(b.get("g")) and _num(b.get("b"))
             and min(b["r"], b["g"], b["b"]) >= 95
             and (b["area"] >= 8 or min(b["r"], b["g"], b["b"]) >= 175)]
    if not cands:
        return None
    bright = [b for b in cands if min(b["r"], b["g"], b["b"]) >= 165]
    tier = bright or cands
    return min(tier, key=lambda b: (b["area"], b.get("x", 0), b.get("y", 0)))


def _pick_marker(blobs: list, ball: dict | None = None) -> dict | None:
    """The '+' cursor = controlled player; nearest to ball when split glyphs."""
    ms = [b for b in (blobs or []) if b.get("cls") == "marker"]
    if not ms:
        return None
    if ball is None:
        return ms[0]
    bx, by = float(ball["x"]), float(ball["y"])
    return min(ms, key=lambda m: (float(m["x"]) - bx) ** 2
               + (float(m["y"]) - by) ** 2)


def _positions(radar_row: dict | None) -> tuple[dict | None, dict | None]:
    """(ball_xy, marker_xy) for a radar row, or (None, None) when unusable."""
    if not radar_row or not radar_row.get("ok"):
        return None, None
    blobs = radar_row.get("blobs") or []
    ball = _pick_ball(blobs)
    marker = _pick_marker(blobs, ball)
    ball_xy = {"x": ball["x"], "y": ball["y"]} if ball else None
    marker_xy = {"x": marker["x"], "y": marker["y"]} if marker else None
    return ball_xy, marker_xy


def _depress_indices(tokens_by_row: list[set], token: str) -> list[int]:
    out, prev = [], False
    for k, toks in enumerate(tokens_by_row):
        on = token in toks
        if on and not prev:
            out.append(k)
        prev = on
    return out


# ------------------------------------------------------------- session load
def load_session(d: Path) -> dict:
    """Label rows + radar-by-i + meta for one record dir (read-only)."""
    d = Path(d)
    label_file = None
    for name in ("dataset.jsonl", "episode.jsonl"):
        if (d / name).exists():
            label_file = name
            break
    rows = _load_jsonl(d / label_file) if label_file else []
    radar_rows = _load_jsonl(d / "radar.jsonl")
    radar_by_i = {int(r["i"]): r for r in radar_rows if _num(r.get("i"))}
    meta = None
    if (d / "meta.json").exists():
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8",
                                                          errors="replace"))
        except Exception:
            meta = None
    return {"dir": d, "name": d.name, "label_file": label_file,
            "rows": rows, "radar_rows": radar_rows,
            "radar_by_i": radar_by_i, "meta": meta or {}}


def _attack_side(sess: dict, cfg: TagConfig) -> str:
    """Which pitch third is the OPPONENT's: explicit dir or median own-x."""
    if cfg.attack_direction in ("left", "right"):
        return cfg.attack_direction
    xs = [b["x"] for rr in sess["radar_rows"] if rr.get("ok")
          for b in (rr.get("blobs") or [])
          if b.get("cls") == "own" and _num(b.get("x"))]
    if not xs:                       # no evidence -> the default side
        return "right"
    return "right" if statistics.median(xs) < 0.5 else "left"


def _in_third(x: float, side: str) -> bool:
    return x >= 1.0 - THIRD if side == "right" else x <= THIRD


# ------------------------------------------------------------------ tagger
def tag_session(sess: dict, cfg: TagConfig | None = None,
                label_source: str | None = None) -> dict:
    """Candidate skill segments for one loaded session. Pure + deterministic."""
    cfg = cfg or TagConfig()
    rows = sess["rows"]
    radar_by_i = sess["radar_by_i"]
    has_radar = bool(sess["radar_rows"])
    opp_side = _attack_side(sess, cfg)
    own_side = "left" if opp_side == "right" else "right"
    src = label_source or EPISODE_TYPE_TO_LABEL.get(
        str((sess["meta"] or {}).get("episode_type") or ""), "unknown")
    if sess["name"].startswith("bot_round") and src == "unknown":
        src = "bot_observation"

    t_of = [float(r["t"]) if _num(r.get("t")) else None for r in rows]
    i_of = [_row_i(r, k) for k, r in enumerate(rows)]
    toks = [_row_tokens(r) for r in rows]
    active = [_row_active(r, cfg) for r in rows]

    def radar_at(k: int) -> dict | None:
        return radar_by_i.get(i_of[k]) if i_of[k] is not None else None

    def seg_end(k: int) -> tuple[int, float | None]:
        """Segment end = press + post_s (or the last row inside it)."""
        t0 = t_of[k]
        if t0 is None:
            return i_of[k], None
        end_k = k
        while end_k + 1 < len(rows) and t_of[end_k + 1] is not None \
                and t_of[end_k + 1] <= t0 + cfg.post_s:
            end_k += 1
        return i_of[end_k], (t_of[end_k] if t_of[end_k] is not None else t0)

    def _tag(skill, k, evidence, reason=None):
        i1, t1 = seg_end(k)
        return {"session": sess["name"], "label_source": src,
                "skill_tag": skill, "i0": i_of[k], "i1": i1,
                "t0": t_of[k], "t1": t1,
                "evidence": evidence, "reason": reason}

    tags = []
    # -- switch events (LB depress; radar evidence optional, never required)
    for k in _depress_indices(toks, SWITCH_BUTTON):
        mb = _positions(radar_at(k))[1]
        ma = None
        t0 = t_of[k]
        if t0 is not None:
            for j in range(k, len(rows)):
                if t_of[j] is None or t_of[j] > t0 + cfg.handoff_win_s:
                    break
                _, m2 = _positions(radar_at(j))
                if m2 is not None:
                    ma = m2
        jump = (round(math.hypot(ma["x"] - mb["x"], ma["y"] - mb["y"]), 4)
                if mb and ma else None)
        tags.append(_tag("switch", k,
                         {"press": SWITCH_BUTTON, "marker_before": mb,
                          "marker_after": ma, "marker_jump": jump,
                          "radar": has_radar and radar_at(k) is not None},
                         None))

    # -- pass candidates (SOUTH depress + ball/marker handoff inside window)
    for k in _depress_indices(toks, PASS_BUTTON):
        rr = radar_at(k)
        if not has_radar or rr is None:
            tags.append(_tag(None, k, {"press": PASS_BUTTON}, "no_radar"))
            continue
        t0 = t_of[k]
        ball0, mark0 = _positions(rr)
        moved_ball = moved_marker = False
        if t0 is not None:
            for j in range(k, len(rows)):
                if t_of[j] is None or t_of[j] > t0 + cfg.handoff_win_s:
                    break
                b, m = _positions(radar_at(j))
                if ball0 and b and math.hypot(b["x"] - ball0["x"],
                                             b["y"] - ball0["y"]) >= cfg.handoff_dist:
                    moved_ball = True
                if mark0 and m and math.hypot(m["x"] - mark0["x"],
                                             m["y"] - mark0["y"]) >= cfg.marker_jump:
                    moved_marker = True
        ev = {"press": PASS_BUTTON, "ball_at_press": ball0,
              "ball_moved": moved_ball, "marker_moved": moved_marker}
        if moved_ball or moved_marker:
            tags.append(_tag("pass", k, ev))
        else:
            tags.append(_tag(None, k, ev, "no_handoff"))

    # -- shot candidates (EAST depress + shooter in the opponent third)
    for k in _depress_indices(toks, SHOT_BUTTON):
        rr = radar_at(k)
        if not has_radar or rr is None:
            tags.append(_tag(None, k, {"press": SHOT_BUTTON}, "no_radar"))
            continue
        ball, marker = _positions(rr)
        pos = ball or marker
        ev = {"press": SHOT_BUTTON, "pos": pos, "pos_src": ("ball" if ball else
              "marker" if marker else None), "opp_side": opp_side}
        if pos is None:
            tags.append(_tag(None, k, ev, "no_position"))
        elif _in_third(float(pos["x"]), opp_side):
            tags.append(_tag("shot", k, ev))
        else:
            tags.append(_tag(None, k, ev, "not_opp_third"))

    # -- defense windows (ball in own third + input active, contiguous)
    def_rows = []
    if has_radar:
        in_def = []
        for k in range(len(rows)):
            ball, _m = _positions(radar_at(k))
            in_def.append(bool(ball is not None
                               and _in_third(float(ball["x"]), own_side)
                               and active[k]))
        raw = []
        k = 0
        while k < len(rows):
            if not in_def[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(rows) and in_def[j + 1]:
                j += 1
            raw.append((k, j))
            k = j + 1
        # merge windows separated by a short hole (ball flicker / one missed
        # input sample) -- the gap is measured between window edges in time
        for w in raw:
            if def_rows and t_of[w[0]] is not None \
                    and t_of[def_rows[-1][1]] is not None \
                    and t_of[w[0]] - t_of[def_rows[-1][1]] <= cfg.merge_gap_s:
                def_rows[-1] = (def_rows[-1][0], w[1])
            else:
                def_rows.append(w)
    for k, j in def_rows:
        t0, t1 = t_of[k], t_of[j]
        if t0 is None or t1 is None or t1 - t0 < cfg.min_defense_s:
            continue
        tags.append({"session": sess["name"], "label_source": src,
                     "skill_tag": "defense", "i0": i_of[k], "i1": i_of[j],
                     "t0": t0, "t1": t1,
                     "evidence": {"ball_in_own_third": True,
                                  "own_side": own_side,
                                  "window_s": round(t1 - t0, 3)},
                     "reason": None})

    tags.sort(key=lambda r: (r["t0"] if r["t0"] is not None else float("inf"),
                             str(r["skill_tag"])))
    counts = {"switch": 0, "pass": 0, "shot": 0, "defense": 0, "null": 0}
    for r in tags:
        counts[r["skill_tag"] if r["skill_tag"] else "null"] += 1
    matched = sum(1 for k in range(len(rows)) if radar_at(k) is not None)
    coverage = {"session": sess["name"], "dir": str(sess["dir"]),
                "label_file": sess["label_file"], "label_source": src,
                "frames": len(rows), "radar_rows": len(sess["radar_rows"]),
                "radar_matched": matched,
                "radar_coverage": (round(matched / len(rows), 4) if rows else 0.0),
                "attack_direction": opp_side, "tags": counts,
                "events": len(tags)}
    return {"session": sess["name"], "tags": tags, "coverage": coverage}


def discover_from_ledger(ledger_path) -> list[dict]:
    """VALID ledger rows -> session dirs. Human + bot-eval; skipped otherwise."""
    rows = _load_jsonl(Path(ledger_path))
    out = []
    for r in rows:
        if str(r.get("state") or "") != "VALID":
            continue
        et = str(r.get("episode_type") or "")
        if et not in EPISODE_TYPE_TO_LABEL:
            continue
        if r.get("dir"):
            out.append({"id": r.get("id"), "dir": r["dir"],
                        "episode_type": et,
                        "label_source": EPISODE_TYPE_TO_LABEL[et]})
    return out


def tag_all(sessions: list[dict], cfg: TagConfig | None = None) -> dict:
    """Tag every session dir -> {tags, coverage, summary} (deterministic)."""
    cfg = cfg or TagConfig()
    tags, coverage = [], []
    for s in sessions:
        sess = load_session(Path(s["dir"]))
        res = tag_session(sess, cfg, label_source=s.get("label_source"))
        tags.extend(res["tags"])
        coverage.append(res["coverage"])
    totals = {"switch": 0, "pass": 0, "shot": 0, "defense": 0, "null": 0}
    for c in coverage:
        for k in totals:
            totals[k] += c["tags"].get(k, 0)
    summary = {"schema_version": SCHEMA_VERSION, "sessions": coverage,
               "totals": totals, "events": len(tags),
               "config": {"post_s": cfg.post_s,
                          "handoff_win_s": cfg.handoff_win_s,
                          "handoff_dist": cfg.handoff_dist,
                          "marker_jump": cfg.marker_jump,
                          "attack_direction": cfg.attack_direction,
                          "min_defense_s": cfg.min_defense_s,
                          "merge_gap_s": cfg.merge_gap_s}}
    return {"tags": tags, "coverage": coverage, "summary": summary}


def write_tags(path: Path, result: dict) -> str:
    """skill_tags.jsonl, one row per event (sorted keys -> stable bytes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in result["tags"])
    with path.open("w", encoding="utf-8", newline="") as fh:   # byte-stable \n
        fh.write(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sessions", nargs="+", default=None,
                     help="record dirs to tag (human or bot-round)")
    src.add_argument("--ledger", default=None,
                     help="ledger.jsonl -> every VALID human/bot_eval dir")
    ap.add_argument("--out", required=True, help="skill_tags.jsonl path")
    ap.add_argument("--summary", default=None,
                    help="coverage ledger json (default: <out>.summary.json)")
    ap.add_argument("--attack-direction", default="right",
                    choices=["right", "left", "auto"])
    ap.add_argument("--handoff-win-s", type=float, default=1.2)
    ap.add_argument("--handoff-dist", type=float, default=0.08)
    ap.add_argument("--min-defense-s", type=float, default=0.8)
    args = ap.parse_args(argv)

    cfg = TagConfig(attack_direction=args.attack_direction,
                    handoff_win_s=args.handoff_win_s,
                    handoff_dist=args.handoff_dist,
                    min_defense_s=args.min_defense_s)
    if args.sessions:
        sessions = [{"id": Path(d).name, "dir": d} for d in args.sessions]
    else:
        sessions = discover_from_ledger(args.ledger)
    if not sessions:
        print("[tag] no sessions discovered", flush=True)
        return 2
    result = tag_all(sessions, cfg)
    sha = write_tags(Path(args.out), result)
    summary_path = Path(args.summary) if args.summary else \
        Path(args.out).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(result["summary"], indent=2),
                            encoding="utf-8")
    print(json.dumps({"sessions": len(sessions), "events": len(result["tags"]),
                    "totals": result["summary"]["totals"],
                    "tags_sha256": sha, "out": str(args.out),
                    "summary": str(summary_path)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
