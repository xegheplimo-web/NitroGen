"""Action dicts shared by every NitroGen runner (browser env and native FC env).

Kept in one place so the two runners cannot drift: the same gamepad action must mean the same keys
whether the pixels came from a canvas or from DXGI.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from nitrogen.shared import BUTTON_ACTION_TOKENS

BUTTON_PRESS_THRES = 0.5

ZERO_ACTION_TEMPLATE = OrderedDict(
    [
        ("WEST", 0), ("SOUTH", 0), ("BACK", 0),
        ("DPAD_DOWN", 0), ("DPAD_LEFT", 0), ("DPAD_RIGHT", 0), ("DPAD_UP", 0),
        ("GUIDE", 0),
        ("AXIS_LEFTX", np.array([0], dtype=np.long)), ("AXIS_LEFTY", np.array([0], dtype=np.long)),
        ("LEFT_SHOULDER", 0), ("LEFT_TRIGGER", np.array([0], dtype=np.long)),
        ("AXIS_RIGHTX", np.array([0], dtype=np.long)), ("AXIS_RIGHTY", np.array([0], dtype=np.long)),
        ("LEFT_THUMB", 0), ("RIGHT_THUMB", 0),
        ("RIGHT_SHOULDER", 0), ("RIGHT_TRIGGER", np.array([0], dtype=np.long)),
        ("START", 0), ("EAST", 0), ("NORTH", 0),
    ]
)


def zero_action() -> OrderedDict:
    return OrderedDict((k, (v.copy() if isinstance(v, np.ndarray) else v)) for k, v in ZERO_ACTION_TEMPLATE.items())


def actions_from_prediction(pred: dict) -> list[dict]:
    j_left, j_right, buttons = pred["j_left"], pred["j_right"], pred["buttons"]
    out = []
    for i in range(len(buttons)):
        act = zero_action()
        xl, yl = j_left[i]
        xr, yr = j_right[i]
        act["AXIS_LEFTX"] = np.array([int(xl * 32767)], dtype=np.long)
        act["AXIS_LEFTY"] = np.array([int(yl * 32767)], dtype=np.long)
        act["AXIS_RIGHTX"] = np.array([int(xr * 32767)], dtype=np.long)
        act["AXIS_RIGHTY"] = np.array([int(yr * 32767)], dtype=np.long)
        for name, value in zip(BUTTON_ACTION_TOKENS, buttons[i]):
            act[name] = np.array([value * 255], dtype=np.long) if "TRIGGER" in name else (
                1 if value > BUTTON_PRESS_THRES else 0
            )
        act["START"] = 0  # never let a policy open menus mid-run
        act["BACK"] = 0
        act["GUIDE"] = 0
        out.append(act)
    return out


def scripted_actions(t: float) -> list[dict]:
    """Deterministic baseline so pipeline failures are separable from policy failures.

    Cycle (2.6 s) exercises four distinct action types (sprint, short pass, shot, through pass)
    plus all four directions, which is what the G2 evidence gate requires.
    """
    phase = t % 2.6
    act = zero_action()
    if phase < 0.6:
        act["AXIS_LEFTX"] = np.array([22000], dtype=np.long)
        act["LEFT_SHOULDER"] = 1              # sprint while running
    elif phase < 0.75:
        act["SOUTH"] = 1                      # short pass
    elif phase < 1.25:
        act["AXIS_LEFTY"] = np.array([-22000], dtype=np.long)
        act["LEFT_SHOULDER"] = 1
    elif phase < 1.4:
        act["EAST"] = 1                       # shot
    elif phase < 1.9:
        act["AXIS_LEFTX"] = np.array([-22000], dtype=np.long)
    elif phase < 2.05:
        act["NORTH"] = 1                      # through pass
    elif phase < 2.3:
        act["AXIS_LEFTY"] = np.array([22000], dtype=np.long)
    else:
        act["AXIS_LEFTX"] = np.array([22000], dtype=np.long)
    return [act]
