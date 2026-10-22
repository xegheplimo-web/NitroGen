"""Smoke test: prove capture + CDP keyboard input + oracle read work on the local game tab.

Run:  .venv-harness/Scripts/python.exe agent/smoke_pipeline.py [--url http://127.0.0.1:5180/?agent=hermes1]

Prints a JSON report. Read-only w.r.t. the filesystem outside the repo; sends keys only to the
local page it opens itself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

sys.path.insert(0, r"E:/NitroGen-main")

from nitrogen.soccer_env import CDPPage, KeyboardAdapter, find_window  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:5180/?agent=hermes1")
p.add_argument("--cdp", default="http://127.0.0.1:9222")
p.add_argument("--title", default="World Cup 2026")
args = p.parse_args()

report: dict = {"url": args.url}

# 1) open our own tab (PUT /json/new)
req = urllib.request.Request(f"{args.cdp}/json/new?{args.url}", method="PUT")
with urllib.request.urlopen(req, timeout=10) as r:
    tab = json.loads(r.read())
report["tab_id"] = tab.get("id")
print("[1] tab opened:", tab.get("id"))

time.sleep(6)  # let React + canvas boot

# 2) attach
page = CDPPage(cdp_http=args.cdp, url_substr="agent=hermes1")
page.connect()
page.bring_to_front()
report["attached_url"] = page.target.get("url")
print("[2] attached:", page.target.get("url"))

# 3) oracle present?
state = page.state()
report["oracle_state_1"] = state
print("[3] oracle:", json.dumps(state)[:400] if state else None)

# 4) capture the window region
win = find_window(args.title)
report["window"] = {"title": win["title"], "rect": win["rect"]}
from nitrogen.soccer_env import DxcamCapture  # noqa: E402

cap = DxcamCapture(win["rect"], fps=30)
t0 = time.time()
frames = 0
means = []
while time.time() - t0 < 1.0:
    f = cap.grab()
    frames += 1
    means.append(float(f.mean()))
cap.close()
report["capture"] = {"frames_in_1s": frames, "mean_min": min(means), "mean_max": max(means)}

# 5) send a key and see whether the page reacts (menu: ArrowRight changes team selection)
before = page.state()
page.press("ArrowRight", hold_s=0.08)
time.sleep(0.4)
page.press("ArrowRight", hold_s=0.08)
time.sleep(0.4)
after = page.state()
report["oracle_state_2"] = after
report["state_changed"] = bool(before and after and before != after)

# also verify a raw DOM-level key listener sees our event
listener = """(() => { window.__keyLog = []; window.addEventListener('keydown', e => window.__keyLog.push(e.code), {once:false}); return 'ok'; })()"""
page.call("Runtime.evaluate", expression=listener, returnByValue=True)
page.press("KeyD", hold_s=0.05)
time.sleep(0.2)
res = page.call("Runtime.evaluate", expression="JSON.stringify(window.__keyLog||[])", returnByValue=True)
report["dom_key_log"] = json.loads(res.get("result", {}).get("value") or "[]")

print(json.dumps(report, indent=2, ensure_ascii=False))
with open(r"E:/NitroGen-main/agent/smoke_report.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2, ensure_ascii=False)
page.close()
