"""Probe: does FC Online flip its control-device setting back to "Bàn phím" when the virtual pad disappears?

Open the in-game control-settings screen first so the current value is on screen, then this script does:
  A) capture+OCR (pad absent)      B) create a ViGEmBus pad, hold it, capture+OCR
  C) remove the pad, wait, capture+OCR
If B/C differ from A, the setting is re-evaluated on device presence; if all equal, the flip is triggered
by another event (match start/end, menu navigation, login) and needs a different probe.

    python agent/probe_pad_setting.py --tag run1
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from nitrogen.fc_env import DxgiCapture, find_window  # noqa: E402


def shot_and_ocr(tag: str, out: Path) -> list[str]:
    from agent.eval_run import ocr_lines  # noqa: E402

    hwnd = find_window("FC ONLINE")
    cap = DxgiCapture(hwnd)
    frame = cap.grab()
    cap.close()
    p = (out / f"pad_probe_{tag}.png").resolve()
    cv2.imwrite(str(p), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    lines = asyncio.run(ocr_lines(p))
    texts = [t for t, _, _ in lines]
    interesting = [t for t in texts if any(k in t.lower() for k in ("phím", "phim", "tay", "điều", "cầm", "bộ"))]
    print(f"[{tag}] saved {p.name} | lines={len(texts)}")
    print(f"[{tag}] control-ish lines: {interesting}")
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--hold", type=float, default=4.0)
    args = ap.parse_args()
    out = REPO / "out" / "fc"
    out.mkdir(parents=True, exist_ok=True)

    print("== A) trước khi tạo pad ==")
    a = shot_and_ocr(f"{args.tag}_A_nopad", out)

    print("== B) đang giữ pad ảo ==")
    import vgamepad as vg
    pad = vg.VX360Gamepad()
    pad.reset()
    pad.update()
    time.sleep(args.hold)
    b = shot_and_ocr(f"{args.tag}_B_pad", out)

    print("== C) sau khi gỡ pad ==")
    pad.reset()
    pad.update()
    del pad
    time.sleep(3.0)
    c = shot_and_ocr(f"{args.tag}_C_removed", out)

    same = (a == b == c)
    print(f"\n[result] A==B==C ? {same}")
    if not same:
        print("[A-B]", set(a) ^ set(b))
        print("[B-C]", set(b) ^ set(c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
