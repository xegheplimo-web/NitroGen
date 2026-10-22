"""Read on-screen text from the game window with the built-in Windows OCR engine.

Needed because FC Online stores its control-device setting in RAM (no config file, no registry key), so
switching to gamepad means navigating the in-game menu -- and navigating blind risks changing unrelated
settings. Windows ships an OCR engine (Windows.Media.Ocr); this wraps it.

    python agent/ocr.py --langs          # list installed OCR languages
    python agent/ocr.py                  # OCR the FC ONLINE window now
    python agent/ocr.py --file shot.png
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from winsdk.windows.globalization import Language  # noqa: E402
from winsdk.windows.graphics.imaging import BitmapDecoder  # noqa: E402
from winsdk.windows.media.ocr import OcrEngine  # noqa: E402
from winsdk.windows.storage import FileAccessMode, StorageFile  # noqa: E402


def list_langs() -> None:
    langs = OcrEngine.available_recognizer_languages
    for lang in langs:
        print(f"{lang.language_tag}\t{lang.display_name}")


async def ocr_file(path: Path, lang_tag: str | None) -> list[tuple[str, float]]:
    file = await StorageFile.get_file_from_path_async(str(path))
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()

    engine = None
    if lang_tag:
        engine = OcrEngine.try_create_from_language(Language(lang_tag))
        if engine is None:
            print(f"[ocr] language {lang_tag} not available, falling back to profile languages")
    if engine is None:
        engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise SystemExit("no OCR engine available (install a language pack with OCR support)")

    result = await engine.recognize_async(bitmap)
    out = []
    for line in result.lines:
        words = [(w.text, w.bounding_rect) for w in line.words]
        y = sum(r.y for _, r in words) / max(len(words), 1)
        out.append((" ".join(t for t, _ in words), y))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", action="store_true")
    ap.add_argument("--file", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--title", default="FC ONLINE")
    ap.add_argument("--out", default="out/fc/ocr_shot.png")
    ap.add_argument("--scale", type=float, default=1.0, help="upscale before OCR; small UI text reads better at 2x")
    args = ap.parse_args()

    if args.langs:
        list_langs()
        return 0

    if args.file:
        path = Path(args.file)
    else:
        from nitrogen.fc_env import DxgiCapture, find_window
        hwnd = find_window(args.title)
        if not hwnd:
            print(f"[ocr] window {args.title!r} not found")
            return 2
        cap = DxgiCapture(hwnd)
        frame = cap.grab()
        cap.close()
        if frame is None:
            print("[ocr] capture failed")
            return 2
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"[ocr] saved {path} ({frame.shape[1]}x{frame.shape[0]})")

    lines = asyncio.run(ocr_file(path.resolve(), args.lang))
    for text, y in sorted(lines, key=lambda t: t[1]):
        print(f"y={y:6.0f}  {text}")
    print(f"[ocr] {len(lines)} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
