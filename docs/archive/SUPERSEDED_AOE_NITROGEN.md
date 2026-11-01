# NitroGen × Age of Empires 1 (`Empiresx.exe`)

An unmodified NitroGen checkpoint driving **Age of Empires 1** — a 1998
keyboard+mouse RTS with no controller support — through an OS-level
mouse/keyboard layer.

```
frame ──► DxgiCapture ──► policy.predict ──► decode_actions ──► AoEEnv.apply ──► SendInput
(256²)      (nitrogen.fc_env)   (scripts/serve.py)              (nitrogen/aoe_env.py)
```

## Why a wrapper is needed

NitroGen speaks **Xbox gamepad** (21 buttons + 2 sticks).  AoE1 has no gamepad
support at all, so the gamepad action vector is mapped onto mouse + keyboard:

| gamepad token | AoE meaning |
|---|---|
| `AXIS_LEFTX/Y` | cursor position inside the window (`absolute`) or delta (`velocity`) |
| `SOUTH` | left click (select) |
| `EAST` | right click (move / command) |
| `LEFT_THUMB` | middle click |
| `LEFT_SHOULDER` | `H` — town centre *(unverified in-game)* |
| `RIGHT_SHOULDER` | `.` — next idle villager *(unverified)* |
| `WEST` | `B` — build menu *(unverified)* |
| `DPAD_*` | 12 px cursor nudge |
| `START` / `BACK` / `GUIDE` | suppressed unless `--allow-menu` |

The three hotkeys are the *default guess* and are game-specific — confirm them
against the running game before trusting them.

## Getting the game to start (the real blocker)

AoE1 is DirectDraw; on Windows 11 it fails with

> `Could not initialize graphics system. Make sure that your video card and driver are compatible with DirectDraw.`

and then exits.  Compatibility modes do **not** help.  The fix is a drop-in
DirectDraw wrapper:

1. download `cnc-ddraw` (open source, <https://github.com/FunkyFr3sh/cnc-ddraw>,
   release `v7.1.0.0` — `ddraw.dll` + `ddraw.ini` + `cnc-ddraw config.exe`);
2. copy `ddraw.dll` and `ddraw.ini` into the game directory;
3. in `ddraw.ini` set `windowed=true` under `[ddraw]` (windowed mode keeps the
   capture region small and avoids display-mode switches).

Without this the game never reaches a frame, so nothing downstream can be
verified — fix this first.

## Focus: input is silently swallowed otherwise

The game only accepts input while it is the **foreground** window.  Two traps:

* `SetForegroundWindow` is ignored unless the caller owns the foreground lock
  (the Hermes desktop app does, in practice).  A synthetic `VK_MENU` press
  grants that right — see `AoEEnv.focus()`.  `AttachThreadInput` was tried first
  and **fails here (returns 0)**, so do not rely on it.
* A Windows Security (`PickerHost` / `Shell_SystemDialog`) prompt can steal the
  foreground at any time.  `scripts/play_aoe.py` therefore only sends input while
  `AoEEnv.is_foreground()` is true, and retries the focus at most every 2 s.
  Never send input unconditionally — it would click whatever app is in front.

## Running

```bash
# 1. model server (headless: no interactive game-conditioning prompt)
.venv/Scripts/python.exe scripts/serve.py checkpoints/ng.pt --port 5555

# 2. agent
.venv/Scripts/python.exe scripts/play_aoe.py --port 5555 --fps 8 --exec 3 --duration 120
```

`--exec 3` is the receding horizon: the model predicts 18 gamepad actions aimed
at a ~60 Hz stream, but an RTS runs at 5-15 Hz, so only a prefix is executed
before the next observation.

Outputs (under `out_aoe/<ckpt>/<run_id>_*`): `*_CLEAN.mp4`, `*_DEBUG.mp4`
(action overlay), `frames/*.jpg` (per-step JPEGs — they survive a hard kill,
which `cv2.VideoWriter`/PyAV mp4s do not), and `*_ACTIONS.jsonl`.

## Verified

* capture: 256², 96.8 % non-black, **noise floor 0.00** over 5 frames;
* input: `Enter` 21.6 / `ArrowDown` 45.7 / click 56.4 mean-abs-diff against a
  0.00 noise floor;
* the agent drives the UI: it opened the *Multiplayer Connection* dialog from
  the main menu on its own (confirmed by Windows OCR via `agent/ocr.py`).

## Limitation

`ng.pt` is a generalist **gamepad** policy.  AoE is a mouse+keyboard RTS with a
different action vocabulary, so its outputs are effectively arbitrary: the agent
interacts (moves the cursor, clicks, opens menus) but does not play.  A competent
agent needs fine-tuning on AoE demonstrations — see `agent/build_bc_dataset.py`
and `agent/auto_train.py` for the existing behaviour-cloning pipeline.

## Notes

* `nitrogen/actions.py:actions_from_prediction` raises `KeyError` on
  `RIGHT_BOTTOM/RIGHT_LEFT/RIGHT_RIGHT/RIGHT_UP` (present in
  `BUTTON_ACTION_TOKENS`, absent from `zero_action()`); `scripts/play_aoe.py`
  decodes actions itself and skips those tokens.
* The game must be launched **without elevation**; `subprocess.Popen` fails with
  `WinError 740` if an `AppCompatFlags\Layers` entry marks the exe as requiring
  administrator.
