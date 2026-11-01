"""Audit every PhaseSkipper 'A' press of a finished run: prompt correctness, skip outcome, latency.

Reads (read-only): <run>/phases/phase_log.jsonl + phase_*.jpg, <run>/episode.jsonl,
<run>/summary.json, <run>/frames/000001.jpg (mtime anchor), <run>/meta.json.

For each press the audit answers, from evidence:
  (a) was the press confirmed (WAIT_CONFIRMED 2-tick rule, or the new_screen 2-tick variant);
  (b) which prompt tokens matched which OCR tokens -- exact, 1-edit fuzzy, or fused -- and
      whether the match is explainable inside the logged 160-char `head` at all;
  (c) did the press actually skip a waiting screen: the next log rows (rearm=pitch /
      new_wait / none / hold / stuck) plus the pitch gate re-run on the saved full-res
      press frame itself (a pitch-looking press frame = the press went into live play);
  (d) skip latency in OCR ticks (n is a tick counter, no timestamps in phase_log) and in
      wall seconds (phase_*.jpg mtimes anchored to the episode clock via frames/000001.jpg).

Suspicion is evidence-based: a press is a suspect when the prompt matched only noisy short
tokens, when the press frame is live pitch, when the match cannot be found inside `head`
(matched on the >160-char tail -- re-check with --reocr), or when the screen shows live
match HUD text. Everything is per-press listed so a human can re-judge the same evidence.

    python agent/audit_phases.py --dir out/fc/run_20261101_live
    python agent/audit_phases.py --dir out/fc/run_20261101_live --dir out/fc/run_20261021_live
    python agent/audit_phases.py --dir out/fc/run_20261101_live --no-reocr
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "agent"))
ANALYSIS_DIR = REPO / "out" / "fc" / "analysis"

from phase_skip import ADVANCE_PROMPTS, FUSED_PROMPTS, PhaseSkipper, _norm, _tok_eq  # noqa: E402

OCR_EVERY = 1.2          # PhaseSkipper.OCR_EVERY: seconds per OCR tick n
GATE = {"green_frac_min": 0.45, "dark_max": 0.12, "white_max": 0.05}  # play_bc_pad.py gate v3

# Tokens that mark live-match HUD text (scoreboard, position pips, control hints). Their
# presence means the "prompt" was read off an in-match overlay, not a waiting screen.
HUD_MARKERS = {
    "vs", "al", "1st", "2nd", "ht", "ft",
    "irm", "icm", "ilm", "icam", "icdm", "icb", "ircb", "ilcb", "irb", "ilb", "irw", "ilw",
    "igk", "gk", "st", "cf", "lw", "rw", "lm", "rm", "cam", "cdm", "cm", "dm", "cb", "lb", "rb", "fw",
    "sut", "chuyen", "chuyenset", "chuyenbong", "choc", "khe", "tac", "bong", "nem", "bien",
    "cuu", "thua", "xoac", "upamecano", "kimmich", "musiala", "kane", "diaz", "ronaldo",
    "ronaldinho", "ginola", "buffon", "dembetle", "dembele", "schick", "tonali", "eggestein",
    "kvaratskhelia", "doue", "hakimi", "mendes", "dijk", "vandijk", "aina", "etoo", "berge",
    "zubimendi", "szoboszlai", "capdevila", "mina", "ibafiez", "simeone", "home", "visitor",
}
CLOCK_RE = re.compile(r"\b\d{1,2}\s+\d{2}\b")  # match-clock pair "26 04" in normalised text

# Prompts whose WORDS also appear on live-match HUD / broadcast overlays (control hints like
# "LT Goi cau thu", "An nut" hints, stadium "HALF" boards, "HIEP 1/2" kickoff banners). For
# these, a real phrase on a HUD-dominated head means "right text, wrong screen" -- the press
# went into live play or a broadcast cam, not a waiting screen.
HINT_CONTEXT_PROMPTS = {"goi cau", "an nut", "nhan nut", "half", "hiep 1", "hiep 2"}


# ----------------------------------------------------------------------------- io helpers
def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _episode_clock_anchor(run: Path) -> tuple[float | None, str]:
    """Return (epoch of episode t=0, source). Episode t is perf_counter()-based; anchor it to
    file mtimes via frames/000001.jpg (written in the same loop iteration as episode row 1)."""
    ep = _load_jsonl(run / "episode.jsonl")
    if not ep:
        return None, "no_episode"
    f1 = run / "frames" / "000001.jpg"
    if f1.exists():
        return os.path.getmtime(f1) - float(ep[0]["t"]), "frame1_mtime"
    meta = run / "meta.json"
    if meta.exists():
        try:
            started = datetime.fromisoformat(json.loads(meta.read_text(encoding="utf-8"))["started"])
            return started.timestamp(), "meta_started"
        except Exception:
            pass
    return None, "no_anchor"


def _tick_wall(n: int, anchor: float | None, phases: Path) -> float | None:
    """Episode-clock seconds for OCR tick n, from the evidence frame's file mtime."""
    if anchor is None:
        return None
    jpg = phases / f"phase_{n:04d}.jpg"
    if not jpg.exists():
        return None
    return round(os.path.getmtime(jpg) - anchor, 1)


def _pitch_gate(jpg: Path) -> dict | None:
    """Re-run the play_bc_pad pitch gate on a saved full-res phase frame."""
    if not jpg.exists():
        return None
    img = cv2.imread(str(jpg))
    if img is None:
        return None
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    r = small[:, :, 2].astype(np.float32)
    g = small[:, :, 1].astype(np.float32)
    b = small[:, :, 0].astype(np.float32)
    green = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
    dark = float((small.mean(axis=2) < 40).mean())
    white = float((small.mean(axis=2) > 200).mean())
    on = green >= GATE["green_frac_min"] and dark <= GATE["dark_max"] and white <= GATE["white_max"]
    return {"green": round(green, 2), "dark": round(dark, 2), "white": round(white, 2), "pitch": bool(on)}


# ----------------------------------------------------------------------------- prompt forensics
def match_detail(texts_norm: str) -> dict | None:
    """Like PhaseSkipper.match_prompt but also reports WHICH ocr tokens satisfied the group."""
    toks = set(texts_norm.split())
    for group in ADVANCE_PROMPTS:
        mapped, ok = [], True
        for g in group:
            cands = sorted(t for t in toks if _tok_eq(g, t))
            if not cands:
                ok = False
                break
            mapped.append({"prompt": g, "ocr": cands, "exact": g in cands})
        if ok:
            return {"hit": " ".join(group), "via": "tokens", "tokens": mapped}
    flat = texts_norm.replace(" ", "")
    for fused, label in FUSED_PROMPTS:
        if fused in flat:
            return {"hit": label, "via": "fused", "fused_key": fused}
    return None


def hud_markers(head: str) -> list[str]:
    toks = head.split()
    found = sorted(t for t in set(toks) & HUD_MARKERS)
    if CLOCK_RE.search(head):
        found.append("clock_pair")
    return found


def phrase_evidence(det: dict | None, head: str, hit: str | None) -> tuple[str, str | None]:
    """Locate the prompt's evidence inside the logged head.

    The decisive test for a multi-token group is ADJACENCY: a real prompt is an ordered
    phrase ("bd qua", "gqi cau tha"); tokens that matched scattered positions are OCR
    noise ("an nut" satisfied by 'al' + 'sut' metres apart)."""
    if det is None or det["hit"] != hit:
        return "not_in_head", None
    if det.get("via") == "fused":
        return "fused", det.get("fused_key")
    gt = [m["prompt"] for m in det["tokens"]]
    if len(gt) == 1:
        m = det["tokens"][0]
        if m["exact"] and len(gt[0]) >= 3:
            return "exact_token", m["ocr"][0]
        return "weak_token", ",".join(m["ocr"])
    toks = head.split()
    for i in range(len(toks) - len(gt) + 1):
        if all(_tok_eq(g, t) for g, t in zip(gt, toks[i:i + len(gt)])):
            return "adjacent_phrase", " ".join(toks[i:i + len(gt)])
    # OCR often fuses the whole phrase into one blob ("doihinhxi" for "Doi hinh XI"): the
    # space-stripped text containing the concatenated prompt is proof of presence too.
    if "".join(gt) in head.replace(" ", ""):
        return "merged_phrase", "".join(gt)
    return "scattered", None


# ----------------------------------------------------------------------------- optional re-OCR
async def _ocr(path: Path) -> list[tuple[str, float, float]]:
    """Windows OCR, same engine as menu_driver._ocr (kept local so this tool never needs vgamepad)."""
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage import FileAccessMode, StorageFile

    file = await StorageFile.get_file_from_path_async(str(path))
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("no OCR engine available")
    result = await engine.recognize_async(bitmap)
    out = []
    for line in result.lines:
        ws = line.words
        if ws:
            out.append((" ".join(w.text for w in ws),
                        sum(w.bounding_rect.y for w in ws) / len(ws),
                        min(w.bounding_rect.x for w in ws)))
    return out


def _reocr(jpg: Path) -> dict:
    try:
        lines = asyncio.run(_ocr(jpg.resolve()))
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    text = _norm(" ".join(t for t, _y, _x in lines))
    return {"ok": True, "text": text, "match": match_detail(text)}


# ----------------------------------------------------------------------------- per-press audit
def audit_run(run: Path, reocr: bool) -> dict:
    phases = run / "phases"
    log_rows = _load_jsonl(phases / "phase_log.jsonl")
    summary = {}
    if (run / "summary.json").exists():
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ep_rows = _load_jsonl(run / "episode.jsonl")
    ep_ts = [float(r["t"]) for r in ep_rows]
    anchor, anchor_src = _episode_clock_anchor(run)

    press_rows = [r for r in log_rows if r.get("action") == "press"]
    audits = []
    for idx, row in enumerate(log_rows):
        if row.get("action") != "press":
            continue
        n = int(row["n"])
        hit = row.get("hit")
        head = row.get("head", "")
        jpg = phases / f"phase_{n:04d}.jpg"

        # --- arm: what re-armed the skipper before this press
        arm_reason = "initial"
        for prev in reversed(log_rows[:idx]):
            if prev.get("action") == "rearm":
                arm_reason = prev.get("reason")
                break
            if prev.get("action") == "press":
                break  # armed=False was never lifted (should not happen; defensive)

        # --- confirm evidence: for the same-hit path the pending is built by wait_confirm
        # rows; for the new_screen path the rearm tick forced pending_n=2 and the evidence
        # is the preceding new_wait row(s). Both count toward the 2-tick rule.
        prev_press_i = max((j for j in range(idx) if log_rows[j].get("action") == "press"),
                           default=-1)
        rule_path = ("new_screen_2tick" if idx > 0 and
                     log_rows[idx - 1].get("action") == "rearm"
                     and log_rows[idx - 1].get("reason") == "new_screen"
                     else "same_hit_2tick")
        if rule_path == "new_screen_2tick":
            # The rearm tick forced pending_n=2: evidence = the trailing new_wait row(s)
            # (the different-screen observations) + the rearm tick + any same-hit
            # wait_confirm rows after it. Hits on the new_wait ticks may differ from the
            # press hit -- what matters is 2 consecutive observations of a NEW screen.
            evidence = {n}
            j = idx - 1
            while j > prev_press_i and log_rows[j].get("action") == "wait_confirm" \
                    and log_rows[j].get("hit") == hit:
                evidence.add(int(log_rows[j]["n"]))
                j -= 1
            if j > prev_press_i and log_rows[j].get("action") == "rearm" \
                    and log_rows[j].get("reason") == "new_screen":
                evidence.add(int(log_rows[j]["n"]))
                j -= 1
            while j > prev_press_i and log_rows[j].get("action") == "new_wait":
                evidence.add(int(log_rows[j]["n"]))
                j -= 1
            confirm_ticks = len(evidence)
            evidence = sorted(evidence - {n})
        else:
            evidence, run_n = [], 0
            for p in log_rows[prev_press_i + 1:idx]:
                if p.get("action") not in ("wait_confirm", "new_wait"):
                    continue  # none/hold rows leave the pending state untouched
                if p.get("hit") == hit:
                    run_n += 1
                    evidence.append(int(p["n"]))
                else:
                    run_n = 0  # a different hit resets the pending confirmation
                    evidence = []
            confirm_ticks = run_n + 1  # +1 = the press tick itself

        # --- outcome: rows after this press until the next press
        nxt = []
        for p in log_rows[idx + 1:]:
            if p.get("action") == "press":
                break
            nxt.append(p)
        first = nxt[0] if nxt else None
        holds = sum(1 for p in nxt if p.get("action") == "hold")
        saw_change = next((p for p in nxt if p.get("action") in ("rearm", "new_wait", "none", "stuck")), None)
        pitch_row = next((p for p in nxt if p.get("action") == "rearm" and p.get("reason") == "pitch"), None)
        newscr_row = next((p for p in nxt if p.get("action") in ("new_wait",) or
                          (p.get("action") == "rearm" and p.get("reason") == "new_screen")), None)
        stuck_row = next((p for p in nxt if p.get("action") == "stuck"), None)
        ticks_to_change = int(saw_change["n"]) - n if saw_change is not None else None
        ticks_to_pitch = int(pitch_row["n"]) - n if pitch_row is not None else None
        latency_s = round(ticks_to_change * OCR_EVERY, 1) if ticks_to_change is not None else None

        gate = _pitch_gate(jpg)
        if gate is None:
            outcome = "no_frame"
        elif gate["pitch"]:
            outcome = "pressed_on_pitch_frame"
        elif pitch_row is not None and newscr_row is None and holds == 0:
            outcome = "skipped_to_pitch"
        elif pitch_row is not None and holds > 0:
            outcome = "held_then_pitch"
        elif newscr_row is not None and pitch_row is None:
            outcome = "advanced_to_next_screen"
        elif newscr_row is not None:
            outcome = "held_then_screen" if holds else "advanced_then_pitch"
        elif stuck_row is not None:
            outcome = "persisted_stuck"
        elif first is None:
            outcome = "end_of_log"
        else:
            outcome = "screen_cleared_no_prompt"

        # --- wall-clock skip latency: first recorded gate=1 episode row after the press
        t_wall = _tick_wall(n, anchor, phases)
        s_to_gate1 = None
        if t_wall is not None and ep_ts:
            after = [t for t in ep_ts if t > t_wall]
            if after:
                s_to_gate1 = round(min(after) - t_wall, 1)

        # --- forensics on the logged head (truncated at 160 chars by the skipper)
        det = match_detail(head) if head else None
        pe, pe_detail = phrase_evidence(det, head, hit)
        re = _reocr(jpg) if (reocr and jpg.exists()) else None
        re_pe = None
        if re and re.get("ok") and re.get("match"):
            re_pe, _ = phrase_evidence(re["match"], re.get("text", ""), hit)
        markers = hud_markers(head)
        context_flags, reasons = [], []
        if pe == "scattered":
            reasons.append("false_prompt:scattered_token_match")
        elif pe == "weak_token":
            reasons.append("false_prompt:weak_token_match")
        elif pe == "not_in_head":
            # The logged head is cut at 160 chars; the match may live in the unseen tail.
            if re_pe in ("adjacent_phrase", "merged_phrase", "exact_token", "fused"):
                context_flags.append("match_on_tail_reocr_verified")
            elif re is not None and re.get("ok"):
                reasons.append("false_prompt:not_in_head_nor_reocr")
            else:
                context_flags.append("match_not_in_head_needs_reocr")
        if len(markers) >= 4:
            context_flags.append(f"hud_context:{len(markers)}")
            if hit in HINT_CONTEXT_PROMPTS and pe in ("adjacent_phrase", "merged_phrase", "exact_token", "fused"):
                reasons.append("prompt_on_match_hud")
        if gate and gate["pitch"]:
            context_flags.append("pitch_frame")
            if reasons or hit in HINT_CONTEXT_PROMPTS:
                reasons.append("pressed_on_live_pitch")
        if outcome == "persisted_stuck":
            reasons.append("screen_did_not_skip")

        rec = {
            "n": n,
            "press_index": row.get("presses_total"),
            "t_approx_from_log_order": round(n * OCR_EVERY, 1),
            "t_wall_episode_s": t_wall,
            "hit": hit, "key": row.get("key"), "head": head,
            "confirm_ticks": confirm_ticks, "rule_path": rule_path,
            "confirm_evidence_ns": evidence + [n],
            "two_tick_ok": confirm_ticks >= 2,
            "rearm_reason": arm_reason,
            "frame_gate": (gate or {}).get("pitch"),
            "frame_gate_detail": gate,
            "hud_markers": markers,
            "prompt_match": det,
            "phrase_evidence": pe,
            "phrase_evidence_detail": pe_detail,
            "context_flags": context_flags,
            "outcome": outcome,
            "result": outcome,
            "ticks_to_change": ticks_to_change,
            "ticks_to_pitch": ticks_to_pitch,
            "skip_latency_s_est": latency_s,
            "s_to_next_gate1_frame": s_to_gate1,
            "suspect_reasons": reasons,
        }
        if re is not None:
            rec["reocr"] = re
            if re.get("ok") and re.get("match"):
                rec["reocr_hit"] = re["match"]["hit"]
                rec["reocr_phrase_evidence"] = re_pe
        audits.append(rec)

    # ---------- aggregate
    by_hit = Counter(r["hit"] for r in press_rows)
    lats = [r["skip_latency_s_est"] for r in audits if r["skip_latency_s_est"] is not None]
    lats_sorted = sorted(lats)
    lat_sum = {
        "p50": round(float(np.percentile(lats_sorted, 50)), 1) if lats_sorted else None,
        "p90": round(float(np.percentile(lats_sorted, 90)), 1) if lats_sorted else None,
        "max": max(lats_sorted) if lats_sorted else None,
        "n_measured": len(lats_sorted),
        "unit": "s (est, n-delta * OCR_EVERY=1.2s, ±1 tick)",
    }
    wall = [r["s_to_next_gate1_frame"] for r in audits
            if r["s_to_next_gate1_frame"] is not None and r["frame_gate"] is False]
    wall_sorted = sorted(wall)
    lat_sum["gate1_return_wall_s"] = {
        "p50": round(float(np.percentile(wall_sorted, 50)), 1) if wall_sorted else None,
        "p90": round(float(np.percentile(wall_sorted, 90)), 1) if wall_sorted else None,
        "max": max(wall_sorted) if wall_sorted else None,
        "n_measured": len(wall_sorted),
        "note": "press->next recorded pitch frame, wall s (includes any occlusion pause)",
    }

    def _kind(r: dict) -> str:
        rs = " ".join(r["suspect_reasons"])
        if "false_prompt" in rs:
            return "false_prompt"
        if "pressed_on_live_pitch" in rs or "prompt_on_match_hud" in rs:
            return "context_mismatch"
        return "other"

    suspects = [{"n": r["n"], "press_index": r["press_index"], "hit": r["hit"],
                 "kind": _kind(r), "reasons": r["suspect_reasons"],
                 "context_flags": r["context_flags"], "head": r["head"]}
                for r in audits if r["suspect_reasons"]]
    log_presses = len(press_rows)
    sum_skips = summary.get("phase_skips")
    two_tick_fails = [r["n"] for r in audits if not r["two_tick_ok"]]
    outs = Counter(r["outcome"] for r in audits)
    verdict = (f"{log_presses} presses in phase_log vs summary.phase_skips={sum_skips} "
               f"({'MATCH' if log_presses == sum_skips else 'MISMATCH'}); "
               f"2-tick rule ok on {log_presses - len(two_tick_fails)}/{log_presses}; "
               f"outcomes: {dict(outs)}; suspects: {len(suspects)}/{log_presses}.")

    return {
        "run": run.name,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"phase_log_rows": len(log_rows), "phase_log": str(phases / "phase_log.jsonl"),
                   "episode_rows": len(ep_rows), "clock_anchor": anchor_src},
        "press_total": log_presses,
        "press_by_hit": dict(by_hit.most_common()),
        "press_rows": audits,
        "latency_summary": lat_sum,
        "mis_press_suspects": suspects,
        "phase_skips_summary": {"log_presses": log_presses, "summary_phase_skips": sum_skips,
                                "match": log_presses == sum_skips},
        "two_tick_failures": two_tick_fails,
        "verdict": verdict,
        "notes": [
            "t_approx_from_log_order = n*1.2s of ACTIVE (non-paused) time; occlusion pauses do not tick.",
            "t_wall_episode_s: phase_*.jpg mtime mapped to the episode clock via frames/000001.jpg; ±0.5s.",
            "skip_latency_s_est = (n of first post-press log row - n of press) * 1.2s; ±1 OCR tick.",
            "s_to_next_gate1_frame = wall seconds to next recorded (gate=1) episode row; includes occlusion pauses, and is ~0 by construction for presses fired on pitch frames.",
            "frame_gate re-runs the production pitch gate on the saved press frame; pitch=True means the press went into live play (quiet branch) -- nothing was skipped. Legit exceptions: green-bg replay 'Bo qua' overlays.",
            "phrase_evidence: adjacent_phrase/fused/exact_token = prompt really displayed; scattered/weak_token = OCR noise; not_in_head = head truncated at 160 chars (reocr resolves).",
            "context_flags are informational only; suspect_reasons are the grounds for mis-press suspicion.",
        ],
    }


# ----------------------------------------------------------------------------- markdown
def _md(report: dict) -> str:
    L = []
    L.append(f"# Phase-skipper A-press audit — {report['run']}")
    L.append("")
    L.append(f"Generated: {report['generated']}  |  phase_log rows: {report['inputs']['phase_log_rows']}  "
             f"|  clock anchor: {report['inputs']['clock_anchor']}")
    L.append("")
    L.append(f"**VERDICT:** {report['verdict']}")
    L.append("")
    s = report["phase_skips_summary"]
    L.append(f"- presses in phase_log: **{s['log_presses']}** vs summary.json `phase_skips`: "
             f"**{s['summary_phase_skips']}** → {'MATCH' if s['match'] else 'MISMATCH'}")
    lat = report["latency_summary"]
    L.append(f"- skip latency (est, ±1 tick): p50={lat['p50']}s p90={lat['p90']}s max={lat['max']}s "
             f"(n={lat['n_measured']})")
    w = lat.get("gate1_return_wall_s", {})
    if w.get("n_measured"):
        L.append(f"- wall s to next gate=1 frame (non-pitch presses): p50={w['p50']} p90={w['p90']} "
                 f"max={w['max']} (n={w['n_measured']})")
    L.append(f"- press hits: {report['press_by_hit']}")
    L.append("")
    L.append("| # | n | t_wall | hit | conf | arm | gate | pe | outcome | lat(s) | suspects | head |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in report["press_rows"]:
        tw = r["t_wall_episode_s"]
        L.append(f"| {r['press_index']} | {r['n']} | {tw if tw is not None else '?'} | {r['hit']} | "
                 f"{r['confirm_ticks']} | {r['rearm_reason']} | "
                 f"{'pitch' if r['frame_gate'] else 'nonpitch' if r['frame_gate'] is False else '?'} | "
                 f"{r['phrase_evidence']} | {r['outcome']} | {r['skip_latency_s_est']} | "
                 f"{';'.join(r['suspect_reasons']) or '-'} | {r['head'][:70]} |")
    L.append("")
    if report["mis_press_suspects"]:
        L.append("## Mis-press suspects (evidence, not verdict)")
        L.append("")
        for r in report["mis_press_suspects"]:
            L.append(f"- **press {r['press_index']} (n={r['n']}, '{r['hit']}', {r['kind']})**: "
                     f"{'; '.join(r['reasons'])} — `{r['head'][:110]}`")
        L.append("")
    L.append("## Method notes")
    L.append("")
    for note in report["notes"]:
        L.append(f"- {note}")
    L.append("")
    L.append("Classification guide — `outcome`: `skipped_to_pitch`/`advanced_*`/`cleared` = "
             "screen changed after the press; `held_*` = prompt persisted ≥1 tick then changed; "
             "`pressed_on_pitch_frame` = press frame passed the pitch gate (press went into live "
             "play — nothing to skip); `persisted_stuck` = screen never changed. "
             "`pe` (phrase evidence): `adjacent_phrase`/`fused`/`exact_token` = prompt text really "
             "present; `scattered`/`weak_token` = matched OCR noise, prompt probably NOT displayed; "
             "`not_in_head` = hit unverifiable inside the 160-char logged head (see reocr fields). "
             "Suspect kinds: `false_prompt` = the prompt was not really there; `context_mismatch` = "
             "prompt text present but on a live-match HUD/broadcast screen, not a waiting screen.")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True, help="run dir (repeatable)")
    ap.add_argument("--out", default=str(ANALYSIS_DIR), help="output dir for json/md")
    ap.add_argument("--reocr", dest="reocr", action="store_true", default=True,
                    help="re-OCR each press frame fully (default on; auto-skips on failure)")
    ap.add_argument("--no-reocr", dest="reocr", action="store_false")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for d in args.dir:
        run = Path(d)
        if not (run / "phases" / "phase_log.jsonl").exists():
            print(f"[skip] {run}: no phases/phase_log.jsonl")
            rc = 2
            continue
        rep = audit_run(run, args.reocr)
        jpath = outdir / f"audit_phases_{run.name}.json"
        mpath = outdir / f"audit_phases_{run.name}.md"
        jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        mpath.write_text(_md(rep), encoding="utf-8")
        print(f"[audit] {run.name}: {rep['verdict']}")
        print(f"[audit] wrote {jpath} + {mpath}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
