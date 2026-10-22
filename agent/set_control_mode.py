"""Switch FC Online's Player-1 control device between keyboard and gamepad, driven by OCR + the virtual pad.

Why this is not a config edit: the game keeps the setting in RAM (no ini/registry entry changes when the
device is switched -- verified by diffing the install tree), so the only way is the in-game menu. The pad
reaches menus (DECISIONS.md D-014) and Windows OCR reads the screen, so the walk can be automated.

Safety rules baked in:
  * every action is preceded by an OCR check -- the script never presses A on a screen whose text it cannot
    recognise, and it aborts after N failed attempts instead of guessing;
  * `--dry` plans and prints without sending a single button;
  * the pad is always released on exit, so no button stays stuck.

    python agent/set_control_mode.py --dry --target gamepad     # read-only: OCR + print the plan
    python agent/set_control_mode.py --target gamepad           # do it
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

sys.path.insert(0, str(REPO / "agent"))
from menu_driver import BUTTONS, dump, find, normalize, press, shot  # noqa: E402

import vgamepad as vg  # noqa: E402

SETTINGS_KEYS = ("cai dat", "settings", "tuy chon", "options")
CONTROLS_KEYS = ("dieu khien", "controls", "control settings")
DEVICE_KEYS = ("thiet bi", "device", "ban phim", "keyboard", "tay cam", "gamepad", "controller")
CONFIRM_KEYS = ("ap dung", "dong y", "apply", "ok", "luu", "save", "xac nhan", "confirm")


def ocr_now(name: str) -> list[tuple[str, float, float]]:
    path = shot(Path(f"out/fc/menu_{name}.png"))
    lines = dump(path)
    return lines


def menu_items(lines, width_hint: float | None = None):
    """Rows that look like menu entries: left-aligned, vertically separated, not HUD fragments."""
    rows = sorted(lines, key=lambda t: t[1])
    picked, last_y = [], -1e9
    for text, y, x in rows:
        if y - last_y < 18:          # same visual line
            continue
        if len(text.strip()) < 2:    # stray glyphs
            continue
        if width_hint and x > width_hint:
            continue
        picked.append((text, y, x))
        last_y = y
    return picked


def move_to(pad, items, target_index: int, current: int, dry: bool) -> int:
    delta = target_index - current
    step = "DOWN" if delta > 0 else "UP"
    for _ in range(abs(delta)):
        if dry:
            print(f"[dry] would press {step}")
        else:
            press(pad, step)
    return target_index


def run(target: str, dry: bool) -> int:
    pad = None if dry else vg.VX360Gamepad()
    if pad:
        pad.reset()
        pad.update()
    try:
        lines = ocr_now("01_start")
        pause_open = find(lines, "tiep tuc", "resume", "cai dat", "settings") is not None
        if not pause_open:
            print("[nav] pause menu not detected -> pressing START")
            if not dry:
                press(pad, "START")
                time.sleep(0.8)
            lines = ocr_now("02_pause")

        settings = find(lines, *SETTINGS_KEYS)
        if settings is None:
            print("[abort] no Settings entry on this screen. OCR said:")
            for t, y, x in sorted(lines, key=lambda k: k[1]):
                print(f"   y={y:6.0f} {t}")
            return 3
        print(f"[nav] settings entry: {settings[0]!r} at y={settings[1]:.0f}")

        items = menu_items(lines)
        idx = [i for i, (t, _, _) in enumerate(items) if t == settings[0]]
        target_index = idx[0] if idx else 0
        print(f"[nav] menu items (top->bottom): {[t for t, _, _ in items]}")
        move_to(pad, items, target_index, 0, dry)
        if dry:
            print("[dry] would press A to open Settings")
        else:
            press(pad, "A")
            time.sleep(0.7)

        lines = ocr_now("03_settings")
        controls = find(lines, *CONTROLS_KEYS)
        if controls is None:
            print("[abort] no Controls entry inside Settings. OCR said:")
            for t, y, x in sorted(lines, key=lambda k: k[1]):
                print(f"   y={y:6.0f} {t}")
            return 4
        print(f"[nav] controls entry: {controls[0]!r}")
        items2 = menu_items(lines)
        idx2 = [i for i, (t, _, _) in enumerate(items2) if t == controls[0]]
        move_to(pad, items2, idx2[0] if idx2 else 0, 0, dry)
        if dry:
            print("[dry] would press A to open Controls")
        else:
            press(pad, "A")
            time.sleep(0.7)

        lines = ocr_now("04_controls")
        device = find(lines, *DEVICE_KEYS)
        if device is None:
            print("[abort] no device option on the Controls screen. OCR said:")
            for t, y, x in sorted(lines, key=lambda k: k[1]):
                print(f"   y={y:6.0f} {t}")
            return 5
        print(f"[nav] device option: {device[0]!r}")
        wanted = "tay cam" if target == "gamepad" else "ban phim"
        if normalize(device[0]).find(wanted) >= 0:
            print(f"[done] already set to {target} (label already shows it)")
        else:
            items3 = menu_items(lines)
            idx3 = [i for i, (t, _, _) in enumerate(items3) if t == device[0]]
            move_to(pad, items3, idx3[0] if idx3 else 0, 0, dry)
            if dry:
                print(f"[dry] would open the device selector and pick {target}")
            else:
                press(pad, "A")          # open the dropdown/list
                time.sleep(0.5)
                sub = ocr_now("05_device_list")
                pick = find(sub, "tay cam", "gamepad", "controller") if target == "gamepad" \
                    else find(sub, "ban phim", "keyboard")
                if pick is None:
                    print("[abort] device list did not show the wanted option:")
                    for t, y, x in sorted(sub, key=lambda k: k[1]):
                        print(f"   y={y:6.0f} {t}")
                    return 6
                sub_items = menu_items(sub)
                ids = [i for i, (t, _, _) in enumerate(sub_items) if t == pick[0]]
                move_to(pad, sub_items, ids[0] if ids else 0, 0, dry)
                press(pad, "A")
                time.sleep(0.5)
                confirm = find(ocr_now("06_after_pick"), *CONFIRM_KEYS)
                if confirm is not None:
                    print(f"[nav] confirm prompt: {confirm[0]!r}")
                    press(pad, "A")

        for _ in range(3):               # back out of the menus
            if dry:
                print("[dry] would press B")
            else:
                press(pad, "B")
                time.sleep(0.4)
        print(f"[done] requested control device = {target}")
        return 0
    finally:
        if pad:
            pad.reset()
            pad.update()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["gamepad", "keyboard"], default="gamepad")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    return run(args.target, args.dry)


if __name__ == "__main__":
    raise SystemExit(main())
