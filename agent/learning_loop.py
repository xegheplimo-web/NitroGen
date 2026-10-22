"""Day 5 of the continuous-learning loop: one command that turns a finished session into a decision.

    python agent/learning_loop.py --session out/fc/dataset/corr1
    python agent/learning_loop.py --session out/fc/dataset/corr1 --promote

Steps (each is a separate, already-verified script):
  1. episode_finalize  — VALID/INVALID + provenance (a bad session stops the loop here)
  2. replay_buffer     — human labels only, session-locked holdout, corrections weighted
  3. train_bc          — challenger warm-started from the champion (no scratch training, no drift)
  4. eval_checkpoint   — champion vs challenger on the locked holdout
  5. promote/rollback  — atomic pointer swap, only on CANDIDATE_PASS with --promote

A bot session never enters training: it only counts as evaluation evidence, so `--session` on a bot_eval
episode stops after step 1 with a clear reason.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "out" / "fc"
BC = OUT / "bc"
CHAMPION_PTR = BC / "champion.json"
PY = Path(sys.executable)


def _run(cmd: list[str], timeout: int = 3600) -> tuple[int, str]:
    print("  $ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    tail = "\n".join(out.strip().splitlines()[-8:])
    if tail:
        print("\n".join("    " + ln for ln in tail.splitlines()))
    return r.returncode, out


def _champion() -> dict:
    if CHAMPION_PTR.exists():
        try:
            return json.loads(CHAMPION_PTR.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Bootstrap: the verified stack-3 policy is the first champion.
    return {"path": "out/fc/bc/policy_s3.pt", "promoted_at": None, "parent": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="record dir (bot or human)")
    ap.add_argument("--promote", action="store_true", help="swap the champion pointer on CANDIDATE_PASS")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    session = Path(args.session)
    if not session.is_absolute():
        session = REPO / session
    tag = args.tag or (session.name + "_" + time.strftime("%m%d_%H%M"))

    print(f"[1/5] finalize {session.name}")
    code, out = _run([PY, REPO / "agent" / "episode_finalize.py", "--dir", session])
    verdict = {}
    vf = session / "verdict.json"
    if vf.exists():
        verdict = json.loads(vf.read_text(encoding="utf-8"))
    if verdict.get("state") != "VALID":
        print(f"[stop] phiên không VALID: {verdict.get('reasons')}")
        return 3
    etype = verdict.get("episode_type")
    if etype not in ("human_demo", "human_correction"):
        print(f"[stop] phiên {etype} chỉ dùng để đánh giá — không đưa vào train (PLAN_CL_V1.md §2)")
        return 0

    print("[2/5] replay buffer")
    replay = BC / f"replay_{tag}.npz"
    code, out = _run([PY, REPO / "agent" / "replay_buffer.py", "--out", replay])
    if code != 0:
        print("[stop] replay buffer lỗi")
        return 4
    holdout = replay.with_name(replay.stem + "_holdout.npz")
    if not holdout.exists():
        print("[stop] chưa có holdout (cần >=2 phiên người VALID). Ghi thêm 1 phiên nữa rồi chạy lại.")
        return 0

    champ = _champion()
    cand = BC / f"cand_{tag}.pt"
    print(f"[3/5] train challenger từ champion {champ['path']}")
    code, out = _run([PY, REPO / "agent" / "train_bc.py", replay,
                      "--epochs", str(args.epochs), "--batch", "48",
                      "--lr", str(args.lr), "--lr-backbone", str(args.lr_backbone),
                      "--init-from", str(REPO / champ["path"]),
                      "--stack", "3", "--val-mode", "middle", "--patience", "2",
                      "--out", cand])
    if code != 0 or not cand.exists():
        print("[stop] train lỗi")
        return 5

    print("[4/5] eval trên holdout")
    report = BC / f"eval_{tag}.json"
    code, out = _run([PY, REPO / "agent" / "eval_checkpoint.py", "--npz", holdout,
                      "--champion", REPO / champ["path"], "--candidate", cand, "--json", report])
    res = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {"verdict": "UNKNOWN"}
    print(f"[eval] {res.get('verdict')} Δmacro_f1={res.get('delta_macro_f1')}")

    print("[5/5] quyết định")
    if res.get("verdict") != "CANDIDATE_PASS":
        print("[rollback] giữ nguyên champion — challenger không qua cổng offline")
        return 0
    if not args.promote:
        print(f"[candidate] đạt cổng offline nhưng chưa promote (thêm --promote): {cand}")
        return 0
    prev = BC / f"prev_{tag}.pt"
    if (REPO / champ["path"]).exists() and champ.get("promoted_at"):
        shutil.copy2(REPO / champ["path"], prev)  # keep a physical rollback copy
    shutil.copy2(cand, REPO / "out" / "fc" / "bc" / "champion.pt")
    CHAMPION_PTR.write_text(json.dumps({
        "path": "out/fc/bc/champion.pt", "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "parent": champ["path"], "from_session": session.name,
        "rollback_copy": str(prev.relative_to(REPO)) if prev.exists() else None,
        "eval": {"delta_macro_f1": res.get("delta_macro_f1"), "report": str(report.relative_to(REPO))},
    }, indent=2), encoding="utf-8")
    print("[promote] champion mới = out/fc/bc/champion.pt (rollback: champion.json.parent)")
    print("[note] 'CANDIDATE_PASS' vẫn chưa phải IMPROVED — cần bằng chứng gameplay (10 trận/model)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
