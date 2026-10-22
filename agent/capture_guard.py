"""Realtime capture guard: is the game's captured region free of foreign windows?

Why this exists (D-23): DXGI Desktop Duplication captures the COMPOSITED desktop. Cropping the frame to
the game's window rect does NOT exclude other windows drawn above it -- on 18/10 the live phase log shows
in-game OCR frames that had read chat/terminal text out of the capture ("e nitrogen main venv scripts
python exe ... bo qua"), i.e. contaminated input to the policy and to recorded labels.

What it checks: walk the z-order chain from the topmost window DOWN to the game window. Any visible,
non-minimized, non-cloaked window (excluding the shell/IME classes) whose rect intersects the game rect
by at least `min_frac` of the game area (and at least `min_area_px` pixels) is a contaminating occluder.
Windows BELOW the game in z-order cannot occlude it and are ignored.

Contract with the runners:
  - while not usable: never send input, never press waiting screens, never record a training frame;
  - after a dirty phase, at least `recover_frames` consecutive clean frames are required before frames
    count as usable again (GPT rule 18/10: >=5 clean frames);
  - the guard starts TRUSTED (fresh run, nothing observed yet).

Pure stdlib (ctypes) -- no extra deps. poll() is cheap: the window enumeration is cached for `every`
seconds, so per-frame callers still enumerate only ~2x/second.
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

_user32 = ctypes.windll.user32
_dwmapi = ctypes.windll.dwmapi

_GW_HWNDNEXT = 2
_DWMWA_CLOAKED = 14

# Shell / system windows that are always present and never a contamination source.
_SKIP_CLASSES = {
    "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
    "Windows.UI.Core.CoreWindow", "MultitaskingViewFrame", "TaskListThumbnailWnd",
    "ForegroundStaging", "EdgeUiInputTopWndClass",
}
_SKIP_TITLES = {"", "Program Manager", "Default IME", "MSCTFIME UI", "Windows Input Experience"}


class _RectG(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


def _window_rect(hwnd):
    r = _RectG()
    if not _user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r)):
        return None
    if r.right <= r.left or r.bottom <= r.top:
        return None
    return (r.left, r.top, r.right, r.bottom)


def _inter_area(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def _is_occluder(rect, grect, min_frac=0.005, min_area_px=900) -> bool:
    """Pure decision: does `rect` contaminate the game region `grect`? (kept separate for unit tests)"""
    inter = _inter_area(rect, grect)
    if inter <= 0:
        return False
    garea = (grect[2] - grect[0]) * (grect[3] - grect[1])
    return inter >= min_area_px and (inter / garea) >= min_frac


def _title(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetWindowTextW(wintypes.HWND(hwnd), buf, 256)
    return buf.value


def _cls(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(wintypes.HWND(hwnd), buf, 256)
    return buf.value


def _cloaked(hwnd) -> bool:
    val = ctypes.c_int(0)
    try:
        hr = _dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), _DWMWA_CLOAKED,
                                           ctypes.byref(val), ctypes.sizeof(val))
        return hr == 0 and val.value != 0
    except Exception:
        return False


def _setup_api():
    try:
        _user32.GetTopWindow.restype = wintypes.HWND
        _user32.GetWindow.restype = wintypes.HWND
        _user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
        _user32.GetForegroundWindow.restype = wintypes.HWND
        _user32.IsWindowVisible.argtypes = [wintypes.HWND]
        _user32.IsIconic.argtypes = [wintypes.HWND]
        _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RectG)]
        _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        _dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD,
                                                  ctypes.c_void_p, wintypes.DWORD]
    except Exception:
        pass


_setup_api()


class CaptureGuard:
    def __init__(self, hwnd, every: float = 0.5, min_frac: float = 0.005,
                 min_area_px: int = 900, recover_frames: int = 5, quiet: bool = False):
        self.hwnd = int(hwnd)
        self.every = float(every)
        self.min_frac = float(min_frac)
        self.min_area_px = int(min_area_px)
        self.recover_frames = int(recover_frames)
        self.quiet = quiet
        self.ok_streak = self.recover_frames  # start trusted
        self.stats = {"checks": 0, "dirty_checks": 0, "clean_checks": 0,
                      "dirty_frames": 0, "fg_other_frames": 0}
        self.occluder_counts: dict = {}
        self._verdict = None
        self._last_t = -1e9
        self._usable_prev = True

    # ------------------------------------------------------------------ internals
    def _enumerate(self):
        game = self.hwnd
        grect = _window_rect(game)
        fg = _user32.GetForegroundWindow()
        fg_hwnd = int(fg) if fg else 0
        if grect is None:
            return False, [{"hwnd": 0, "title": "<game window gone>", "cls": "", "frac": 1.0}], fg_hwnd
        garea = (grect[2] - grect[0]) * (grect[3] - grect[1])
        occ = []
        h = _user32.GetTopWindow(None)
        steps = 0
        while h and steps < 5000:
            steps += 1
            if int(h) == game:
                break  # everything below the game in z-order cannot occlude it
            if _user32.IsWindowVisible(h) and not _user32.IsIconic(h) and not _cloaked(h):
                t = _title(h)
                c = _cls(h)
                if t not in _SKIP_TITLES and c not in _SKIP_CLASSES:
                    r = _window_rect(h)
                    if r is not None:
                        inter = _inter_area(r, grect)
                        if inter > 0 and _is_occluder(r, grect, self.min_frac, self.min_area_px):
                            occ.append({"hwnd": int(h), "title": t[:60], "cls": c,
                                        "frac": round(inter / garea, 4)})
            h = _user32.GetWindow(h, _GW_HWNDNEXT)
        return (len(occ) == 0), occ, fg_hwnd

    # ------------------------------------------------------------------ public
    def poll(self):
        """Call once per frame. Returns (usable, info); cheap due to the `every` cache."""
        now = time.perf_counter()
        if self._verdict is None or (now - self._last_t) >= self.every:
            clean, occ, fg_hwnd = self._enumerate()
            self._verdict = (clean, occ, fg_hwnd)
            self._last_t = now
            self.stats["checks"] += 1
            if clean:
                self.stats["clean_checks"] += 1
            else:
                self.stats["dirty_checks"] += 1
                for o in occ:
                    key = o["title"] or o["cls"] or "?"
                    self.occluder_counts[key] = self.occluder_counts.get(key, 0) + 1
        clean, occ, fg_hwnd = self._verdict
        if clean:
            self.ok_streak += 1
        else:
            self.ok_streak = 0
            self.stats["dirty_frames"] += 1
        if fg_hwnd and fg_hwnd != self.hwnd:
            self.stats["fg_other_frames"] += 1
        usable = clean and self.ok_streak >= self.recover_frames
        if usable != self._usable_prev and not self.quiet:
            if not usable:
                desc = ", ".join(f"{o['title'] or o['cls']} ({o['frac'] * 100:.1f}%)" for o in occ) or "?"
                print(f"[guard] capture INVALID -- occluded by: {desc}", flush=True)
            else:
                print(f"[guard] capture CLEAN again (recovered, {self.ok_streak} clean frames)", flush=True)
        self._usable_prev = usable
        return usable, {"clean": clean, "occluders": occ, "fg_other": bool(fg_hwnd and fg_hwnd != self.hwnd),
                        "ok_streak": self.ok_streak}

    def meta(self):
        top = sorted(self.occluder_counts.items(), key=lambda kv: -kv[1])[:5]
        return {"enabled": True, "recover_frames": self.recover_frames, "min_frac": self.min_frac,
                "checks": self.stats["checks"], "dirty_checks": self.stats["dirty_checks"],
                "dirty_frames": self.stats["dirty_frames"], "fg_other_frames": self.stats["fg_other_frames"],
                "top_occluders": dict(top)}
