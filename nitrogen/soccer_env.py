"""Open Soccer (browser) environment for NitroGen-style policies.

Design constraints (deliberate, see docs in E:\\NitroGen-main\\agent\\README.md):
  * Pixels come from a local page only (127.0.0.1) -> no protected/online process is touched.
  * Actuation is CDP keyboard input into that page -> no OS-level injection, no focus stealing,
    no DLL injection, no speedhack. Nothing in this module opens a handle to a game process.
  * Ground-truth state is read from the page's own engine (window.__pkState()) and is used ONLY
    for scoring/verification, never as policy input.

The module keeps NitroGen's gamepad action shape (the dict produced by scripts/play.py) and
translates it into key presses for Open Soccer, so an unmodified policy can drive it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------
# Window discovery / capture
# --------------------------------------------------------------------------------------


def find_window(title_substr: str) -> dict[str, Any]:
    """Return {'hwnd', 'title', 'pid', 'rect': (l, t, w, h)} for the first visible window
    whose title contains ``title_substr``. Read-only: uses EnumWindows only."""
    import win32gui

    matches: list[dict[str, Any]] = []

    def _cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if title and title_substr.lower() in title.lower():
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            if r - l > 100 and b - t > 100:
                matches.append({"hwnd": hwnd, "title": title, "rect": (l, t, r - l, b - t)})
        return True

    win32gui.EnumWindows(_cb, None)
    if not matches:
        raise RuntimeError(f"No visible window matching {title_substr!r}")
    # Largest window wins (the game tab is the biggest one).
    matches.sort(key=lambda m: m["rect"][2] * m["rect"][3], reverse=True)
    return matches[0]


class DxcamCapture:
    """Fast region capture (DXGI desktop duplication). Falls back to PIL/ImageGrab.

    ``bbox`` follows the (left, top, width, height) convention used by win32 GetWindowRect
    consumers; it is converted to dxcam's exclusive (left, top, right, bottom) rect and clamped
    to the desktop, because dxcam raises "Invalid Region" for off-screen or negative coords.
    """

    def __init__(self, bbox: tuple[int, int, int, int], fps: int = 30):
        import win32api

        l, t, w, h = bbox
        sw = win32api.GetSystemMetrics(0)
        sh = win32api.GetSystemMetrics(1)
        self.rect = (max(0, l), max(0, t), min(sw, l + w), min(sh, t + h))
        if self.rect[2] - self.rect[0] < 16 or self.rect[3] - self.rect[1] < 16:
            raise RuntimeError(f"Capture rect degenerate after clamping: {self.rect} (screen {sw}x{sh})")
        self.fps = fps
        self._cam = None
        self._last = None
        try:
            import dxcam  # type: ignore

            self._cam = dxcam.create(output_color="RGB")
            self._cam.start(region=self.rect, target_fps=fps, video_mode=True)
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[capture] dxcam unavailable ({exc}); using ImageGrab fallback")
            self._cam = None

    def grab(self) -> np.ndarray:
        if self._cam is not None:
            frame = self._cam.get_latest_frame()
            if frame is not None:
                self._last = frame
                return frame
        from PIL import ImageGrab

        l, t, r, b = self.rect
        img = ImageGrab.grab(bbox=(l, t, r, b))
        arr = np.asarray(img.convert("RGB"))
        self._last = arr
        return arr

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.stop()
            except Exception:
                pass


# --------------------------------------------------------------------------------------
# Chrome DevTools Protocol client (minimal, synchronous)
# --------------------------------------------------------------------------------------

_KEY_CODES = {
    "ArrowUp": (38, "ArrowUp"),
    "ArrowDown": (40, "ArrowDown"),
    "ArrowLeft": (37, "ArrowLeft"),
    "ArrowRight": (39, "ArrowRight"),
    "KeyE": (69, "e"),
    "KeyD": (68, "d"),
    "KeyS": (83, "s"),
    "KeyA": (65, "a"),
    "KeyW": (87, "w"),
    "KeyQ": (81, "q"),
    "KeyC": (67, "c"),
    "Enter": (13, "Enter"),
    "Space": (32, " "),
}


class CDPPage:
    """Thin CDP client bound to one page target (websocket-client based)."""

    def __init__(self, cdp_http: str = "http://127.0.0.1:9222", url_substr: str = "127.0.0.1:5180"):
        import urllib.request

        with urllib.request.urlopen(f"{cdp_http}/json", timeout=5) as resp:
            targets = json.loads(resp.read())
        pages = [t for t in targets if t.get("type") == "page" and url_substr in (t.get("url") or "")]
        if not pages:
            available = "\n".join(f"  {t.get('type')}: {t.get('url')}" for t in targets)
            raise RuntimeError(f"No page target matching {url_substr!r}. Targets:\n{available}")
        self.target = pages[0]
        self._ws = None
        self._id = 0

    def connect(self) -> None:
        import websocket  # type: ignore

        # Chrome >= 111 rejects WebSocket upgrades that carry an Origin header unless it was
        # launched with --remote-allow-origins. Suppressing the Origin header is the standard
        # client-side workaround and needs no Chrome restart.
        try:
            self._ws = websocket.create_connection(
                self.target["webSocketDebuggerUrl"], timeout=15, suppress_origin=True
            )
        except TypeError:  # older websocket-client
            self._ws = websocket.create_connection(self.target["webSocketDebuggerUrl"], timeout=15)

    def call(self, method: str, **params) -> dict:
        if self._ws is None:
            self.connect()
        self._id += 1
        mid = self._id
        self._ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self._ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    # -- input -----------------------------------------------------------------
    def key_down(self, code: str) -> None:
        vk, key = _KEY_CODES[code]
        params = {
            "type": "rawKeyDown",
            "code": code,
            "key": key,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        if code not in {"ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"}:
            params["text"] = key
            params["unmodifiedText"] = key
        self.call("Input.dispatchKeyEvent", **params)

    def key_up(self, code: str) -> None:
        vk, key = _KEY_CODES[code]
        self.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            code=code,
            key=key,
            windowsVirtualKeyCode=vk,
            nativeVirtualKeyCode=vk,
        )

    def press(self, code: str, hold_s: float = 0.05) -> None:
        self.key_down(code)
        time.sleep(hold_s)
        self.key_up(code)

    # -- oracle ----------------------------------------------------------------
    def state(self, full: bool = False) -> dict | None:
        expr = "JSON.stringify(window.__pkState ? window.__pkState({full:%s}) : null)" % ("true" if full else "false")
        res = self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        raw = res.get("result", {}).get("value")
        return json.loads(raw) if raw else None

    # -- pixels ----------------------------------------------------------------
    def canvas_rect(self) -> dict | None:
        """CSS-pixel rect of the game canvas inside the viewport (plus dpr for reference)."""
        expr = """(() => {const c = document.querySelector('canvas');
            if (!c) return null;
            const r = c.getBoundingClientRect();
            return JSON.stringify({x: r.x, y: r.y, w: r.width, h: r.height, dpr: devicePixelRatio});})()"""
        res = self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        raw = res.get("result", {}).get("value")
        return json.loads(raw) if raw else None

    def screenshot(self, clip: dict | None = None, quality: int = 80) -> "np.ndarray":
        """Capture the tab as a BGR numpy frame.

        Uses Page.captureScreenshot, so it keeps working when another window (e.g. a game)
        covers the browser, and it is independent of screen scaling/DPI.
        """
        import base64

        import cv2
        import numpy as np

        params: dict = {"format": "jpeg", "quality": quality, "captureBeyondViewport": False}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        res = self.call("Page.captureScreenshot", **params)
        raw = base64.b64decode(res["data"])
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

    def obs_256(self, size: int = 256, quality: int = 80) -> "np.ndarray":
        """Grab the game canvas downscaled to the model's input size, in-page.

        ~17 ms/frame (vs ~150 ms for Page.captureScreenshot) because the downscale+JPEG happens
        inside the page and only a few KB cross the wire. The canvas is a 2D context, so
        drawImage() copies its live contents reliably.
        """
        import base64

        import cv2
        import numpy as np

        expr = (
            "(() => {const c = document.querySelector('canvas'); if (!c) return null;\n"
            f"const o = document.createElement('canvas'); o.width = {size}; o.height = {size};\n"
            f"o.getContext('2d').drawImage(c, 0, 0, {size}, {size});\n"
            f"const d = o.toDataURL('image/jpeg', {quality / 100});\n"
            "return d.substring(d.indexOf(',') + 1);})()"
        )
        res = self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        raw = res.get("result", {}).get("value")
        if not raw:
            raise RuntimeError("obs_256: canvas not found in page")
        buf = base64.b64decode(raw)
        frame = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("obs_256: JPEG decode failed")
        return frame

    def bring_to_front(self) -> None:
        """Make the tab active AND un-throttled.

        A background tab reports document.visibilityState === 'hidden' and Chrome then drops
        injected input events (verified: window keydown listener never fires). Page.setWebLifecycleState
        flips it back to 'visible' without stealing OS focus from whatever window the user has open.
        """
        try:
            self.call("Page.bringToFront")
        except Exception:
            pass
        for method, params in (
            ("Page.setWebLifecycleState", {"state": "active"}),
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}),
        ):
            try:
                self.call(method, **params)
            except Exception as exc:
                print(f"[cdp] {method} unavailable: {exc}")

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None


# --------------------------------------------------------------------------------------
# Gamepad -> keyboard adapter (NitroGen action dict -> Open Soccer keys)
# --------------------------------------------------------------------------------------

DEFAULT_KEYMAP = {
    # action name in NitroGen's dict  -> keyboard code for Open Soccer
    "SOUTH": "KeyS",          # short pass
    "EAST": "KeyD",           # shot / standing tackle
    "NORTH": "KeyW",          # through pass
    "WEST": "KeyA",           # long pass / slide
    "LEFT_SHOULDER": "KeyE",  # sprint (hold)
    "RIGHT_SHOULDER": "KeyC",  # contain / jockey (hold)
    "DPAD_LEFT": "KeyQ",      # switch player
    "DPAD_UP": "KeyQ",
    "DPAD_RIGHT": "KeyQ",
    "DPAD_DOWN": "KeyQ",
}

STICK_THRESHOLD = 0.45  # normalized joystick deflection that counts as a held arrow key


@dataclass
class AdapterStats:
    frames: int = 0
    key_events: int = 0


class KeyboardAdapter:
    """Turns a NitroGen gamepad action dict into a held-key set for Open Soccer."""

    def __init__(self, page: CDPPage, keymap: dict[str, str] | None = None, threshold: float = STICK_THRESHOLD):
        self.page = page
        self.keymap = dict(keymap or DEFAULT_KEYMAP)
        self.threshold = threshold
        self._held: set[str] = set()
        self.stats = AdapterStats()

    @staticmethod
    def _axis(action: dict, name: str) -> float:
        v = action.get(name)
        if v is None:
            return 0.0
        if isinstance(v, np.ndarray):
            v = v[0]
        return float(v) / 32767.0

    def desired_keys(self, action: dict) -> set[str]:
        keys: set[str] = set()
        x = self._axis(action, "AXIS_LEFTX")
        y = self._axis(action, "AXIS_LEFTY")
        if x <= -self.threshold:
            keys.add("ArrowLeft")
        if x >= self.threshold:
            keys.add("ArrowRight")
        if y >= self.threshold:
            keys.add("ArrowUp")
        if y <= -self.threshold:
            keys.add("ArrowDown")
        for name, code in self.keymap.items():
            val = action.get(name, 0)
            if isinstance(val, np.ndarray):
                val = val[0]
            if val:
                keys.add(code)
        return keys

    def apply(self, action: dict) -> None:
        want = self.desired_keys(action)
        for code in want - self._held:
            self.page.key_down(code)
            self.stats.key_events += 1
        for code in self._held - want:
            self.page.key_up(code)
            self.stats.key_events += 1
        self._held = want
        self.stats.frames += 1

    def release_all(self) -> None:
        for code in list(self._held):
            try:
                self.page.key_up(code)
            except Exception:
                pass
        self._held.clear()


# --------------------------------------------------------------------------------------
# Episode logging
# --------------------------------------------------------------------------------------


def ensure_match(page: CDPPage, timeout: float = 25.0, verbose: bool = True) -> dict:
    """Drive the menus until a match is actually running, and return its oracle state.

    Menu flow (verified against the live page): intro -> click "PLAY MATCH" -> team select,
    where the first KeyS/Enter locks your nation and the second starts the match. "REMATCH"
    appears on the full-time screen. Every step is idempotent, so calling this on a page that
    already has a live match is a no-op.
    """
    deadline = time.time() + timeout
    st = page.state()
    if st and st.get("running"):
        return st

    while time.time() < deadline:
        # The live HUD ALWAYS contains a "REMATCH" button, so the engine state — not the body
        # text — is the authoritative signal for "is a match running right now".
        st = page.state()
        if st and st.get("running"):
            return st

        body = page.call("Runtime.evaluate", expression="document.body.innerText.slice(0,300)", returnByValue=True)
        text = (body.get("result", {}).get("value") or "").upper()

        if "SELECT TEAMS" in text:
            page.press("KeyS", hold_s=0.07)
            time.sleep(0.7)
            continue

        if "PLAY MATCH" in text:
            clicked = page.call(
                "Runtime.evaluate",
                expression="(()=>{const b=[...document.querySelectorAll('button')].find(x=>(x.innerText||'').toUpperCase().includes('PLAY MATCH'));if(b){b.click();return true}return false})()",
                returnByValue=True,
            )
            if verbose:
                print(f"[match] clicked PLAY MATCH ({clicked.get('result', {}).get('value')})")
            time.sleep(1.0)
            continue

        if st and not st.get("running") and "REMATCH" in text:
            page.call(
                "Runtime.evaluate",
                expression="(()=>{const b=[...document.querySelectorAll('button')].find(x=>(x.innerText||'').toUpperCase()==='REMATCH');if(b){b.click();return true}return false})()",
                returnByValue=True,
            )
            if verbose:
                print("[match] full time -> clicked REMATCH")
            time.sleep(1.2)
            continue

        time.sleep(0.5)

    st = page.state()
    raise RuntimeError(f"Could not start a match within {timeout}s (state={st})")


class EpisodeLogger:
    """JSONL log of (t, keys, state) so every run is auditable after the fact."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    def log(self, **row) -> None:
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
