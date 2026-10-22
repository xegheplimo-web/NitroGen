"""Drive FC Online's menus with the virtual pad and read them back with Windows OCR.

Why: the game keeps its control-device setting in RAM (no ini/registry key), so switching between keyboard
play and bot play means walking the in-game menu. The virtual pad reaches menus (D-014) and Windows OCR reads
the screen (English engine still parses the Vietnamese UI well enough to find items), so the switch can be
done without a human.

    python agent/menu_driver.py --dump                       # OCR the current screen (read-only)
    python agent/menu_driver.py --press START                # open/close the pause menu
    python agent/menu_driver.py --seq DOWN,DOWN,A --dump     # navigate, then dump

Always releases every button and resets the pad on exit, so a crash cannot leave a button stuck down.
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
import vgamepad as vg  # noqa: E402

from nitrogen.fc_env import DxgiCapture, find_window, foreground_title  # noqa: E402

BUTTONS = {
    "A": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
    "B": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
    "X": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
    "Y": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
    "UP": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
    "DOWN": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
    "LEFT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
    "RIGHT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
    "LB": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
    "RB": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
    "START": vg.XUSB_BUTTON.XUSB_GAMEPAD_START,
    "BACK": vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK,
}


def shot(path: Path, title: str = "FC ONLINE"):
    hwnd = find_window(title)
    if not hwnd:
        raise SystemExit(f"window {title!r} not found")
    cap = DxgiCapture(hwnd)
    frame = cap.grab()
    cap.close()
    if frame is None:
        raise SystemExit("capture failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return path


async def _ocr(path: Path) -> list[tuple[str, float, float]]:
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage import FileAccessMode, StorageFile

    file = await StorageFile.get_file_from_path_async(str(path))
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise SystemExit("no OCR engine available")
    result = await engine.recognize_async(bitmap)
    out = []
    for line in result.lines:
        ws = line.words
        if not ws:
            continue
        y = sum(w.bounding_rect.y for w in ws) / len(ws)
        x = min(w.bounding_rect.x for w in ws)
        out.append((" ".join(w.text for w in ws), y, x))
    return out


def dump(path: Path) -> list[tuple[str, float, float]]:
    lines = asyncio.run(_ocr(path.resolve()))
    for text, y, x in sorted(lines, key=lambda t: (t[1], t[2])):
        print(f"y={y:6.0f} x={x:6.0f}  {text}")
    print(f"[ocr] {len(lines)} lines -> {path}")
    return lines


def normalize(s: str) -> str:
    """Windows' English OCR mangles Vietnamese diacritics; strip them so keyword matching still works."""
    import unicodedata
    s = s.lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d")


def find(lines, *keywords, y_min: float = 0.0) -> tuple[str, float, float] | None:
    keys = [normalize(k) for k in keywords]
    for text, y, x in sorted(lines, key=lambda t: t[1]):
        if y < y_min:
            continue
        n = normalize(text)
        if any(k in n for k in keys):
            return text, y, x
    return None


def press(pad, name: str, hold: float = 0.09) -> None:
    btn = BUTTONS[name]
    pad.press_button(button=btn)
    pad.update()
    time.sleep(hold)
    pad.release_button(button=btn)
    pad.update()
    time.sleep(0.18)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--press", default=None, help="single button: A/B/X/Y/UP/DOWN/LEFT/RIGHT/LB/RB/START/BACK")
    ap.add_argument("--seq", default=None, help="comma list, e.g. DOWN,DOWN,A; wait:,0.5 for a pause")
    ap.add_argument("--dump", action="store_true", help="OCR the screen after the actions")
    ap.add_argument("--shot", default="out/fc/menu_shot.png")
    ap.add_argument("--delay", type=float, default=0.6, help="settle time before OCR")
    args = ap.parse_args()

    if not args.dump and not args.press and not args.seq:
        ap.error("nothing to do: pass --dump, --press or --seq")

    fg = foreground_title()
    if args.title.lower() not in fg.lower():
        print(f"[warn] foreground is {fg!r}, not the game -- pad input would go elsewhere")

    pad = vg.VX360Gamepad()
    pad.reset()
    pad.update()
    try:
        if args.press:
            print(f"[pad] press {args.press}")
            press(pad, args.press.upper())
        if args.seq:
            for step in [s.strip() for s in args.seq.split(",") if s.strip()]:
                if step.lower().startswith("wait"):
                    _, _, val = step.partition(":")
                    time.sleep(float(val or 0.5))
                    continue
                if step.lower().startswith("hold"):
                    # hold:LEFT:1.5 -- push the left stick (used to test in-match movement)
                    _, direction, secs = step.split(":")
                    dx, dy = {"LEFT": (-1.0, 0.0), "RIGHT": (1.0, 0.0),
                              "UP": (0.0, 1.0), "DOWN": (0.0, -1.0)}[direction.upper()]
                    pad.left_joystick_float(x_value_float=dx, y_value_float=dy)
                    pad.update()
                    time.sleep(float(secs))
                    pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
                    pad.update()
                    continue
                print(f"[pad] {step.upper()}")
                press(pad, step.upper())
    finally:
        pad.reset()
        pad.update()

    if args.dump:
        time.sleep(args.delay)
        dump(shot(Path(args.shot)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
