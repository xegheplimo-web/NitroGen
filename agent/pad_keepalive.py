"""Keep a virtual Xbox 360 pad alive so FC Online always sees a controller.

FC Online enumerates controllers when it needs them; a pad that appears only when a run starts is easy to
miss. This holds an idle pad (all inputs neutral) for the requested duration.

    python agent/pad_keepalive.py --seconds 3600
"""

from __future__ import annotations

import argparse
import time

import vgamepad as vg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3600)
    args = ap.parse_args()

    pad = vg.VX360Gamepad()
    pad.reset()
    pad.update()
    print(f"[pad] alive for {args.seconds}s (neutral state)", flush=True)
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        pad.reset()
        pad.update()
    print("[pad] released", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
