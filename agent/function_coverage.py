"""Function coverage audit — Sếp's standing rule: train on ALL functions.

- KHÔNG xoá dữ liệu ghi được (mọi session giữ nguyên).
- LỌC = chỉ gỡ phần tử hỏng (frame corrupt, radar thiếu) — KHÔNG lọc bỏ
  frame chỉ vì một chức năng chưa có nhãn ở đó (masked-loss đã đảm nhiệm).
- GATE: trước khi train phải có đủ nhãn cho TẤT CẢ chức năng (sút, sprint,
  chuyền, đổi người, kỹ thuật, hướng di chuyển...), nếu thiếu → FAIL,
  tập trung thu thêm session như T-141 thay vì train missing.

Usage:
    python -m agent.function_coverage out/fc/kbd_trial/sessions [--min-file f]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

# VK -> action token (Bản chuẩn của Sếp, đồng bộ build_bc_dataset.VK_TO_TOKEN)
VK_TO_TOKEN = {
    83: "SOUTH", 68: "EAST", 65: "WEST", 87: "NORTH",
    81: "LEFT_SHOULDER", 90: "RIGHT_SHOULDER", 67: "LEFT_TRIGGER",
    69: "RIGHT_TRIGGER", 32: "LEFT_TRIGGER",
    16: "RIGHT_SHOULDER", 160: "RIGHT_SHOULDER", 161: "RIGHT_SHOULDER",
}
ARROWS = {"lx+": 39, "lx-": 37, "ly-": 38, "ly+": 40}

# Ngưỡng tối thiểu cho 1 bộ dữ liệu huấn luyện đầy đủ (điều chỉnh được qua CLI)
DEFAULT_GATES = {
    "SOUTH": 500,             # chuyền đổi người — lớp dồi dào nhất
    "EAST": 100,              # sút/tắc bóng
    "WEST": 50,               # chuyền bổng/tạt
    "NORTH": 20,              # chọc khe
    "LEFT_SHOULDER": 50,      # kỹ thuật / gọi cầu thủ thứ 2
    "RIGHT_SHOULDER": 30,     # sút xoáy / skill
    "LEFT_TRIGGER": 50,       # che bóng
    "RIGHT_TRIGGER": 200,     # sprint (bấm giữ, sự kiện xuống phím nhiều)
}

ARROW_GATE = 200  # mỗi hướng di chuyển


def audit_sessions(sessions_dir: Path, gates: dict[str, int], arrow_gate: int):
    counts: Counter = Counter()
    arrow_counts: Counter = Counter()
    n_sessions = 0
    sessions_detail = []
    for d in sorted(sessions_dir.iterdir()):
        if not d.is_dir():
            continue
        keys_path = d / "keys.jsonl"
        if not keys_path.exists():
            continue
        n_sessions += 1
        s_tokens: Counter = Counter()
        s_arrows: Counter = Counter()
        with keys_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("evt") != "down":
                    continue
                vk = int(e.get("vk", -1))
                tok = VK_TO_TOKEN.get(vk)
                if tok:
                    counts[tok] += 1
                    s_tokens[tok] += 1
                elif vk in ARROWS.values():
                    arrow_counts[vk] += 1
                    s_arrows[vk] += 1
        sessions_detail.append({
            "session": d.name,
            "tokens": dict(s_tokens),
            "n_events": sum(s_tokens.values()), "n_arrows": sum(s_arrows.values()),
        })
    return counts, arrow_counts, n_sessions, sessions_detail


def evaluate(counts: Counter, arrow_counts: Counter, gates, arrow_gate):
    checks = []
    for tok, need in sorted(gates.items()):
        got = counts.get(tok, 0)
        checks.append({"fn": tok, "have": got, "need": need,
                       "ok": got >= need})
    name_by_vk = {v: k for k, v in ARROWS.items()}
    for vk, need in ((v, arrow_gate) for v in ARROWS.values()):
        got = arrow_counts.get(vk, 0)
        tok = name_by_vk[vk]
        checks.append({"fn": f"arrow:{tok}", "have": got, "need": need,
                       "ok": got >= need})
    failed = [c for c in checks if not c["ok"]]
    return checks, failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions_dir")
    ap.add_argument("--min-file", default=None, help="override gate json: {tok: n}")
    args = ap.parse_args()
    gates = dict(DEFAULT_GATES)
    if args.min_file:
        gates.update(json.loads(Path(args.min_file).read_text(encoding="utf-8")))
    counts, arrow_counts, n_sessions, detail = audit_sessions(Path(args.sessions_dir), gates, ARROW_GATE)
    checks, failed = evaluate(counts, arrow_counts, gates, ARROW_GATE)

    print(f"sessions audited: {n_sessions}")
    for c in checks:
        mark = "OK " if c["ok"] else "MISS"
        print(f"  [{mark}] {c['fn']:<18} {c['have']:>6} / {c['need']}")
    if failed:
        print(f"data_coverage: FAIL ({len(failed)} function/th){' — THÊM SESSION, ĐỪNG TRAIN THIẾU'}")
        return 2
    print("data_coverage: PASS — mọi chức năng có đủ nhãn, train được")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
