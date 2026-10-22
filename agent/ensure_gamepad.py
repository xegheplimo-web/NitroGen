"""Read — and if needed fix — FC Online's control-device setting ("Bộ điều khiển: Tay cầm").

Why: the client keeps that value in RAM only (no file/registry value — `customoptions.ini` holds graphics
and audio). After a bot session ends the virtual pad disappears and the client is back on "Bàn phím", so
every new session needs the device re-selected. Menus accept pad input even while the client is on
"Bàn phím" (D-014), so this script can drive the settings pane with the pad it creates.

The settings screen (opened with START from the hub) shows a category column at x≈700-1340; the selected
category is rendered bright (measured ≈226) while the others are dark (≈57-70), so the cursor is readable
from a screenshot. The pane preview to the right lists "Bộ điều khiển" and its current value.

Modes
  --check-only   open the settings screen, report the current value, leave without changing anything
  (default)      same, but switch the value to "Tay cầm" when it reads "Bàn phím"
  --recon        stop right after entering the option column and dump, for discovering the toggle keys

Every step re-reads the screen and aborts on an unexpected layout instead of pressing blindly.

    python agent/ensure_gamepad.py --check-only
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agent"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from nitrogen.fc_env import DxgiCapture, find_window  # noqa: E402

CATEGORY_HINTS = ("cai dat camera", "cai dat hinh anh", "cai dat hud", "thiet lap khan gia",
                  "am thanh", "cau hinh ai", "cai dat dieu khien", "cai dat")
CAT_X_MIN, CAT_X_MAX = 650, 1360
CAT_Y_MIN, CAT_Y_MAX = 80, 1200
VAL_X_MIN = 1300
CURSOR_BRIGHT_MIN = 150.0
PAD_BUTTON_SECONDS = 0.12


def norm(text: str) -> str:
    import unicodedata

    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class Screen:
    """Capture + OCR of the live game window; every read keeps a PNG for the log."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def grab(self) -> np.ndarray:
        cap = DxgiCapture(find_window("FC ONLINE"))
        frame = cap.grab()
        cap.close()
        return frame

    def read(self, tag: str) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
        frame = self.grab()
        self.n += 1
        path = (self.out_dir / f"{self.n:02d}_{tag}.png").resolve()
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        from menu_driver import _ocr

        lines = [(t, int(y), int(x)) for t, y, x in asyncio.run(_ocr(path))]
        return frame, lines

    @staticmethod
    def is_settings(lines: list[tuple[str, int, int]]) -> bool:
        cats = [l for l in lines if CAT_X_MIN <= l[2] <= CAT_X_MAX and CAT_Y_MIN <= l[1] <= CAT_Y_MAX]
        hits = sum(1 for l in cats if any(h in norm(l[0]) for h in CATEGORY_HINTS))
        return hits >= 3

    @staticmethod
    def categories(lines: list[tuple[str, int, int]]) -> list[tuple[str, int]]:
        out = []
        for text, y, x in lines:
            if CAT_X_MIN <= x <= CAT_X_MAX and CAT_Y_MIN <= y <= CAT_Y_MAX:
                n = norm(text)
                if any(h in n for h in CATEGORY_HINTS):
                    out.append((n, y))
        return sorted(out, key=lambda r: r[1])

    @staticmethod
    def cursor_row(frame: np.ndarray, rows: list[tuple[str, int]]) -> tuple[str, int] | None:
        best, best_val = None, -1.0
        for name, y in rows:
            band = frame[max(0, y - 30):y + 30, 700:1340].astype(np.float32)
            if band.size == 0:
                continue
            val = float(band.mean())
            if val > best_val:
                best, best_val = (name, y), val
        if best is not None and best_val >= CURSOR_BRIGHT_MIN:
            return best
        return None

    @staticmethod
    def device_value(lines: list[tuple[str, int, int]]) -> str | None:
        for text, y, x in lines:
            if x >= VAL_X_MIN and y < 400:
                n = norm(text)
                if "tay cam" in n:
                    return "tay_cam"
                if "ban phim" in n:
                    return "ban_phim"
        return None


def press(pad, key: str, hold: float = PAD_BUTTON_SECONDS) -> None:
    from menu_driver import press as md_press

    md_press(pad, key, hold)


def _pitch_like(frame: np.ndarray) -> bool:
    """Same discriminator as the runner's gate v2: a real pitch frame is green and bright."""
    small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    r, g, b = small[:, :, 2], small[:, :, 1], small[:, :, 0]
    green = float(((g > r * 1.05) & (g > b * 1.05) & (g > 60)).mean())
    dark = float((small.mean(axis=2) < 40).mean())
    return green >= 0.12 and dark <= 0.20


def _leave_menu(pad, scr: "Screen", opened: bool) -> None:
    """START was pressed but the screen is not the settings list: close it again.

    A pause menu left open would freeze the player's match, so never return from an aborted run
    without trying to get back to the pitch.
    """
    if not opened:
        return
    for attempt in range(3):
        press(pad, "B")
        time.sleep(0.6)
        frame, lines = scr.read(f"99_close{attempt + 1}")
        if _pitch_like(frame):
            print("[cleanup] đã đóng menu, trở lại trận")
            return
    print("[cleanup] không xác nhận được màn trận — kiểm tra tay trên màn hình game")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--recon", action="store_true")
    ap.add_argument("--out", default="out/fc/ensure_gamepad")
    args = ap.parse_args()

    scr = Screen(REPO / args.out)
    import vgamepad as vg

    pad = vg.VX360Gamepad()
    pad.reset()
    pad.update()
    opened = False
    try:
        frame, lines = scr.read("00_start")
        if not scr.is_settings(lines):
            if not _pitch_like(frame):
                # Unknown screen (post-match stats, hub, cutscene): pressing START here can skip or
                # confirm things, so refuse to send any input.
                print("[abort] màn hình hiện tại không phải trận/Cài đặt — không gửi input. Ảnh: %s"
                      % scr.out_dir)
                for text, y, x in lines[:10]:
                    print(f"    y={y:4d} x={x:4d}  {text}")
                return 5
            print("[nav] đang trong trận -> nhấn START mở menu")
            press(pad, "START")
            opened = True
            time.sleep(1.0)
            frame, lines = scr.read("01_after_start")
        if not scr.is_settings(lines):
            print("[abort] không nhận ra màn Cài đặt — không bấm mù. Ảnh: %s" % scr.out_dir)
            for text, y, x in lines[:12]:
                print(f"    y={y:4d} x={x:4d}  {text}")
            _leave_menu(pad, scr, opened)
            return 2

        rows = scr.categories(lines)
        print(f"[nav] thấy {len(rows)} mục cài đặt: {[r[0] for r in rows]}")
        target = next((r for r in rows if "dieu khien" in r[0]), None)
        if target is None:
            print("[abort] không thấy mục 'Cài đặt điều khiển'")
            return 2

        # Walk the cursor down until the bright row is the control-settings category.
        cur = scr.cursor_row(frame, rows)
        for step in range(len(rows) + 2):
            if cur is not None and "dieu khien" in cur[0]:
                break
            print(f"[nav] con trỏ ở {cur[0] if cur else 'không xác định'} -> DOWN")
            press(pad, "DOWN")
            time.sleep(0.55)
            frame, lines = scr.read(f"02_down{step + 1}")
            rows = scr.categories(lines) or rows
            target = next((r for r in rows if "dieu khien" in r[0]), target)
            cur = scr.cursor_row(frame, rows)
        else:
            print("[abort] không đưa được con trỏ tới 'Cài đặt điều khiển'")
            return 2
        print("[nav] con trỏ đã ở 'Cài đặt điều khiển'")

        value = scr.device_value(lines)
        print(f"[state] giá trị hiện tại: {value or 'không đọc được'}")
        if args.check_only:
            print("[done] check-only")
            _leave_menu(pad, scr, opened)
            return 0 if value else 3
        if value == "tay_cam":
            print("[done] đã là Tay cầm — không cần đổi")
            _leave_menu(pad, scr, opened)
            return 0

        if args.recon:
            press(pad, "RIGHT")
            time.sleep(0.7)
            frame, lines = scr.read("03_after_right")
            print("[recon] sau RIGHT (chưa đổi gì):")
            for text, y, x in sorted(lines, key=lambda l: l[1])[:25]:
                print(f"    y={y:4d} x={x:4d}  {text}")
            return 0

        # Enter the option column, aim at the "Bộ điều khiển" row, and cycle the value.
        press(pad, "RIGHT")
        time.sleep(0.7)
        for attempt in range(6):
            frame, lines = scr.read(f"04_toggle{attempt + 1}")
            value = scr.device_value(lines)
            print(f"[toggle] lần {attempt + 1}: {value or 'không đọc được'}")
            if not scr.is_settings(lines):
                print("[abort] màn hình đổi khác giữa chừng — dừng toggle, không bấm mù")
                _leave_menu(pad, scr, opened)
                return 2
            if value == "tay_cam":
                print("[done] đã chuyển sang Tay cầm")
                press(pad, "B")
                time.sleep(0.5)
                return 0
            press(pad, "A" if attempt % 2 == 0 else "LEFT")
            time.sleep(0.6)
        print("[fail] không đổi được sang Tay cầm — dừng, không bấm thêm")
        return 4
    finally:
        pad.reset()
        pad.update()
        del pad


if __name__ == "__main__":
    raise SystemExit(main())
