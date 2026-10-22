"""Local dashboard to control the FC Online BC bot.

One file, stdlib only (http.server + subprocess + threading). Serves a dark single-page UI on
http://127.0.0.1:8799 with:

  * Start / Stop of `agent/play_bc_pad.py` (one child at a time; an already-running bot started from a
    shell is detected and shown read-only),
  * live game preview (DXGI grab -> JPEG, ~2 fps) and the newest HUD snapshot of the session,
  * session stats parsed from episode.jsonl (frames, actions, stick share, buttons/frame) and the
    runner log tail,
  * control-device check/fix (`agent/ensure_gamepad.py`) — only while no bot owns the pad.

    .venv/Scripts/python.exe agent/bot_ui.py --port 8799

Binds 127.0.0.1 only. No auth: it is a local operator tool, not a service.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = REPO / ".venv" / "Scripts" / "python.exe"
OUT = REPO / "out" / "fc"
RUNNER = REPO / "agent" / "play_bc_pad.py"
ENSURE = REPO / "agent" / "ensure_gamepad.py"
RECORDER = REPO / "agent" / "record_pad.py"
FINALIZE = REPO / "agent" / "episode_finalize.py"
DATASET = OUT / "dataset"

BUTTONS = ["EAST", "LEFT_SHOULDER", "LEFT_TRIGGER", "NORTH",
           "RIGHT_SHOULDER", "RIGHT_TRIGGER", "SOUTH", "WEST"]

_lock = threading.Lock()
_capture_lock = threading.Lock()
_child: subprocess.Popen | None = None
_child_meta: dict = {}
_episode_cache: dict[str, dict] = {}
_ensure_log: list[str] = []
_ensure_proc: subprocess.Popen | None = None
_rec: subprocess.Popen | None = None
_rec_meta: dict = {}


# ---------------------------------------------------------------- helpers

def _safe_record(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", (name or "").strip())[:60]
    return name or time.strftime("ui_%Y%m%d_%H%M%S")


def _list_policies() -> list[str]:
    # Champion first: the select defaults to the first entry and cand_*.pt has twice been
    # started by accident (alphabetical sort puts "cand_smoke" before "policy_s3").
    # Pointer = out/fc/bc/champion.json {"path": ...}, same bootstrap as learning_loop.py.
    names = sorted(str(p.relative_to(REPO)).replace("\\", "/") for p in (OUT / "bc").glob("*.pt"))
    want = "out/fc/bc/policy_s3.pt"
    ptr = OUT / "bc" / "champion.json"
    if ptr.exists():
        try:
            want = json.loads(ptr.read_text(encoding="utf-8")).get("path") or want
        except Exception:
            pass
    names.sort(key=lambda n: n != want)
    return names


def _recent_records(limit: int = 8) -> list[dict]:
    rows = []
    for d in sorted((p for p in OUT.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        summ = d / "summary.json"
        info = {"dir": d.name, "mtime": int(d.stat().st_mtime)}
        if summ.exists():
            try:
                info.update(json.loads(summ.read_text(encoding="utf-8")))
            except Exception:
                pass
        rows.append(info)
        if len(rows) >= limit:
            break
    return rows


def _scan_external() -> list[dict]:
    """Find play_bc_pad processes not owned by this server (e.g. started from a shell).

    wmic is absent on this Windows 11 box, so enumerate through CIM + PowerShell JSON.
    """
    ps = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
          "Where-Object { $_.CommandLine -match 'play_bc_pad' } | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        cp = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                            capture_output=True, text=True, timeout=25,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return []
    raw = (cp.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    found: dict[str, dict] = {}
    for row in data:
        pid = row.get("ProcessId")
        if not pid:
            continue
        if _child is not None and int(pid) == _child.pid:
            continue
        cmd = (row.get("CommandLine") or "")[:180]
        m = re.search(r"--record\s+(\S+)", cmd)
        # one launch appears twice (venv shim + real uv worker); keep a single row per record
        found[m.group(1) if m else str(pid)] = {"pid": int(pid), "cmdline": cmd}
    return list(found.values())


def _tail(path: Path, n: int = 60) -> list[str]:
    if not path.exists():
        return []
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            back = min(size, 32_768)
            fh.seek(size - back)
            data = fh.read().decode("utf-8", "replace")
    except Exception as exc:
        return [f"[log error] {exc}"]
    return data.splitlines()[-n:]


def _episode_stats(record_dir: Path) -> dict:
    """Incremental scan of episode.jsonl: counts actions without re-reading the file each poll."""
    path = record_dir / "episode.jsonl"
    key = str(record_dir)
    cache = _episode_cache.setdefault(key, {"offset": 0, "frames": 0, "t": 0.0,
                                            "buttons": Counter(), "stick": 0, "rt": 0})
    if not path.exists():
        return {"frames": 0, "t": 0.0, "buttons": {}, "stick_pct": 0.0, "buttons_per_frame": 0.0}
    try:
        with path.open("rb") as fh:
            fh.seek(cache["offset"])
            for raw in fh:
                if not raw.endswith(b"\n"):
                    break
                cache["offset"] += len(raw)
                try:
                    row = json.loads(raw)
                except Exception:
                    continue
                cache["frames"] += 1
                cache["t"] = float(row.get("t") or 0.0)
                for b in row.get("buttons") or []:
                    cache["buttons"][b] += 1
                if abs(float(row.get("lx") or 0)) > 0.1 or abs(float(row.get("ly") or 0)) > 0.1:
                    cache["stick"] += 1
                if float(row.get("rt") or 0) > 10:
                    cache["rt"] += 1
    except Exception as exc:
        return {"error": str(exc)}
    n = cache["frames"] or 1
    return {
        "frames": cache["frames"],
        "t": round(cache["t"], 2),
        "buttons": {b: cache["buttons"].get(b, 0) for b in BUTTONS},
        "stick_pct": round(100.0 * cache["stick"] / n, 1),
        "rt_pct": round(100.0 * cache["rt"] / n, 1),
        "buttons_per_frame": round(sum(cache["buttons"].values()) / n, 2),
    }


def _newest_hud(record_dir: Path) -> dict:
    hud = record_dir / "hud"
    if not hud.is_dir():
        return {}
    files = sorted(hud.glob("*.jpg"))
    if not files:
        return {}
    newest = files[-1]
    return {"file": newest.name, "count": len(files),
            "age_s": int(time.time() - newest.stat().st_mtime)}


def _state() -> dict:
    with _lock:
        child = None
        if _child is not None and _child.poll() is None:
            record_dir = OUT / _child_meta.get("record", "")
            child = {
                "pid": _child.pid,
                "elapsed_s": int(time.time() - _child_meta.get("started", time.time())),
                "record": _child_meta.get("record", ""),
                "args": _child_meta.get("args", {}),
                "log_tail": _tail(record_dir / "log.txt"),
                "stats": _episode_stats(record_dir),
                "hud": _newest_hud(record_dir),
                "alive": True,
            }
        elif _child is not None:
            child = {"pid": _child.pid, "alive": False, "exit_code": _child.returncode,
                     "record": _child_meta.get("record", ""),
                     "stats": _episode_stats(OUT / _child_meta.get("record", "")),
                     "log_tail": _tail(OUT / _child_meta.get("record", "") / "log.txt")}
        external = _scan_external() if child is None else []
        return {
            "child": child,
            "external": external,
            "policies": _list_policies(),
            "recent": _recent_records(),
            "ensure": {"running": _ensure_proc is not None and _ensure_proc.poll() is None,
                       "log": _ensure_log[-40:]},
            "recorder": _recorder_state(),
            "server_time": time.strftime("%H:%M:%S"),
        }


_capture_cache: dict = {"t": 0.0, "bytes": b""}


def _capture_jpeg(width: int = 960, min_interval: float = 1.5) -> bytes:
    """Grab a frame for the dashboard, cached: a second DXGI duplication on the same window steals
    time from the running bot's capture loop (observed fps 11.8 -> 6.6), so serve the last JPEG
    unless it is older than `min_interval`."""
    now = time.time()
    if _capture_cache["bytes"] and now - _capture_cache["t"] < min_interval:
        return _capture_cache["bytes"]
    import cv2
    sys.path.insert(0, str(REPO))
    from nitrogen.fc_env import DxgiCapture, find_window

    with _capture_lock:
        if _capture_cache["bytes"] and time.time() - _capture_cache["t"] < min_interval:
            return _capture_cache["bytes"]
        cap = DxgiCapture(find_window("FC ONLINE"))
        frame = cap.grab()
        cap.close()
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        h = int(bgr.shape[0] * width / bgr.shape[1])
        bgr = cv2.resize(bgr, (width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        _capture_cache["bytes"] = buf.tobytes()
        _capture_cache["t"] = time.time()
        return _capture_cache["bytes"]


# ---------------------------------------------------------------- actions

def _start_bot(args: dict) -> dict:
    global _child, _child_meta
    with _lock:
        if _child is not None and _child.poll() is None:
            return {"ok": False, "error": "bot đang chạy"}
        if _scan_external():
            return {"ok": False, "error": "có bot khác đang chạy ngoài UI — dừng nó trước"}
        policy = str(args.get("policy") or "").strip()
        if not (REPO / policy).exists():
            return {"ok": False, "error": f"policy không tồn tại: {policy}"}
        record = _safe_record(str(args.get("record") or ""))
        seconds = max(10, min(3600, int(args.get("seconds") or 600)))
        fps = max(3, min(30, int(args.get("fps") or 12)))
        stack = max(1, min(5, int(args.get("stack") or 3)))
        hud = max(0, min(600, int(args.get("hud_every") or 20)))
        # Runtime smoothing/commitment knobs (play_bc_pad defaults are the same; pass them
        # explicitly so the run's meta.json always records what was active).
        ema = max(0.0, min(0.95, float(args.get("stick_ema") if args.get("stick_ema") is not None else 0.4)))
        min_hold = max(0, min(10, int(args.get("btn_min_hold") if args.get("btn_min_hold") is not None else 2)))
        record_dir = OUT / record
        record_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), str(RUNNER), "--policy", policy, "--seconds", str(seconds),
               "--fps", str(fps), "--stack", str(stack), "--record", f"out/fc/{record}",
               "--stick-ema", str(ema), "--btn-min-hold", str(min_hold)]
        if hud:
            cmd += ["--hud-every", str(hud)]
        if args.get("radar_log"):
            cmd += ["--radar-log"]
        if args.get("dry_run"):
            cmd += ["--dry-run"]
            if args.get("allow_non_pitch"):
                cmd += ["--allow-non-pitch"]
        log_path = record_dir / "log.txt"
        log = log_path.open("w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _child = proc
        _child_meta = {"record": record, "started": time.time(),
                       "args": {"policy": policy, "seconds": seconds, "fps": fps,
                                "stack": stack, "hud_every": hud,
                                "stick_ema": ema, "btn_min_hold": min_hold,
                                "radar_log": bool(args.get("radar_log")),
                                "dry_run": bool(args.get("dry_run"))}}
        _episode_cache.pop(str(record_dir), None)
        return {"ok": True, "pid": proc.pid, "record": record, "cmd": " ".join(cmd)}


def _stop_bot() -> dict:
    global _child
    with _lock:
        if _child is None or _child.poll() is not None:
            return {"ok": False, "error": "không có bot nào do UI quản lý đang chạy"}
        pid = _child.pid
        # Graceful first: the runner watches <record>/.stop and exits through its finally-block,
        # so summary.json is written and the mp4 keeps its moov atom (a terminate() loses both).
        rec = _child_meta.get("record")
        if rec:
            try:
                (OUT / rec / ".stop").write_text("stop\n", encoding="utf-8")
            except OSError:
                pass
        try:
            _child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _child.terminate()
            try:
                _child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _child.kill()
                _child.wait(timeout=5)
        code = _child.returncode
        return {"ok": True, "pid": pid, "exit_code": code}


def _recorder_state() -> dict:
    if _rec is None:
        return {"alive": False}
    name = _rec_meta.get("name", "")
    ddir = DATASET / name
    frames = 0
    ds = ddir / "dataset.jsonl"
    if ds.exists():
        with ds.open("rb") as fh:
            frames = sum(1 for _ in fh)
    return {"alive": _rec.poll() is None, "name": name,
            "error": None if _rec.poll() is None or _rec.returncode == 0
            else ((_tail(ddir / "log.txt", 2) or [f"exit {_rec.returncode}"])[0]),
            "elapsed_s": int(time.time() - _rec_meta.get("started", time.time())),
            "frames": frames, "seconds": _rec_meta.get("seconds"),
            "exit_code": None if _rec.poll() is None else _rec.returncode,
            "log_tail": _tail(ddir / "log.txt", 20)}


def _xinput_pads() -> int:
    """How many XInput controllers are connected (0-4). record_pad.py needs at least one."""
    import ctypes
    for dll in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
        try:
            lib = ctypes.windll.LoadLibrary(dll)
        except OSError:
            continue
        state = (ctypes.c_byte * 16)()
        n = 0
        for i in range(4):
            try:
                if lib.XInputGetState(i, ctypes.byref(state)) == 0:
                    n += 1
            except Exception:
                break
        return n
    return 0


def _start_record(args: dict) -> dict:
    """Record a human session with the physical pad — the only source of clean new labels.

    The recorder needs to own the controller, so a running bot (or another recorder) is refused rather
    than paused: with two pads bound, some of the human input is silently dropped by the game.
    """
    global _rec, _rec_meta
    with _lock:
        if _child is not None and _child.poll() is None:
            return {"ok": False, "error": "dừng bot trước khi ghi correction (chỉ 1 tay cầm)"}
        if _rec is not None and _rec.poll() is None:
            return {"ok": False, "error": "đang ghi một phiên khác"}
        if _ensure_proc is not None and _ensure_proc.poll() is None:
            return {"ok": False, "error": "đang kiểm tra thiết bị"}
        if _scan_external():
            return {"ok": False, "error": "có bot ngoài UI đang giữ pad"}
        seconds = max(20, min(1800, int(args.get("seconds") or 180)))
        etype = str(args.get("episode_type") or "human_correction")
        if etype not in ("human_demo", "human_correction"):
            etype = "human_correction"
        mode = str(args.get("mode") or "pad")
        if mode == "pad" and _xinput_pads() == 0:
            return {"ok": False, "error": "chưa cắm tay cầm XInput — cắm pad rồi thử lại "
                                          "(hoặc ghi bằng bàn phím: cần UAC, em sẽ bật sau)"}
        name = _safe_record(str(args.get("name") or "")) or ("corr_" + time.strftime("%m%d_%H%M%S"))
        ddir = DATASET / name
        ddir.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), str(RECORDER), "--seconds", str(seconds), "--out", f"out/fc/dataset/{name}",
               "--episode-type", etype, "--require-pitch"]
        log = (ddir / "log.txt").open("w", encoding="utf-8", buffering=1)
        _rec = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _rec_meta = {"name": name, "started": time.time(), "seconds": seconds, "type": etype}
        time.sleep(2.0)
        if _rec.poll() is not None:  # recorder died at startup (no pad, window missing, ...)
            err = (_tail(ddir / "log.txt", 3) or ["recorder exited immediately"])[0]
            return {"ok": False, "error": err, "name": name, "exit_code": _rec.returncode}
        return {"ok": True, "pid": _rec.pid, "name": name, "episode_type": etype,
                "cmd": " ".join(cmd)}


def _stop_record() -> dict:
    global _rec, _rec_meta
    with _lock:
        if _rec is None or _rec.poll() is not None:
            return {"ok": False, "error": "không có phiên ghi nào đang chạy"}
        pid = _rec.pid
        # Graceful first: record_pad watches <dataset>/.stop and exits through its finally-block
        # (meta.json). dataset.jsonl is flushed per row, but a hard kill loses meta + session stats.
        nm = _rec_meta.get("name")
        if nm:
            try:
                (DATASET / nm / ".stop").write_text("stop\n", encoding="utf-8")
            except OSError:
                pass
        try:
            _rec.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _rec.terminate()
            try:
                _rec.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _rec.kill()
                _rec.wait(timeout=5)
        name = _rec_meta.get("name")
        verdict = {}
        try:
            r = subprocess.run([str(PY), str(FINALIZE), "--dir", f"out/fc/dataset/{name}"],
                               cwd=str(REPO), capture_output=True, text=True, timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            verdict = {"ok": r.returncode == 0, "line": (r.stdout or "").strip().splitlines()[-1:]}
        except Exception as exc:  # never fail the stop because validation hiccuped
            verdict = {"ok": False, "error": str(exc)}
        return {"ok": True, "pid": pid, "name": name, "exit_code": _rec.returncode,
                "finalize": verdict}


def _run_ensure(check_only: bool) -> dict:
    global _ensure_proc, _ensure_log
    with _lock:
        if _child is not None and _child.poll() is None:
            return {"ok": False, "error": "dừng bot trước khi kiểm tra thiết bị (chỉ 1 pad)"}
        if _rec is not None and _rec.poll() is None:
            return {"ok": False, "error": "đang ghi correction — dừng ghi trước"}
        if _scan_external():
            return {"ok": False, "error": "có bot ngoài UI đang chạy"}
        if _ensure_proc is not None and _ensure_proc.poll() is None:
            return {"ok": False, "error": "đang kiểm tra rồi"}
        cmd = [str(PY), str(ENSURE)] + (["--check-only"] if check_only else [])
        _ensure_log = ["$ " + " ".join(cmd)]
        _ensure_proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def _pump(p: subprocess.Popen) -> None:
            for line in p.stdout or []:
                _ensure_log.append(line.rstrip())
                del _ensure_log[:-200]

        threading.Thread(target=_pump, args=(_ensure_proc,), daemon=True).start()
        return {"ok": True, "pid": _ensure_proc.pid}


# ---------------------------------------------------------------- HTTP

INDEX = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>FC Bot Console</title>
<style>
:root{--bg:#0b0e13;--card:#141922;--line:#232c3a;--fg:#e6edf6;--mut:#8b9bb0;--ok:#3ddc84;--warn:#ffb454;--bad:#ff5d6c;--acc:#4ea1ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 "Segoe UI",system-ui,sans-serif}
header{display:flex;align-items:center;gap:14px;padding:12px 18px;border-bottom:1px solid var(--line);background:#0e131a;position:sticky;top:0;z-index:5}
h1{font-size:15px;margin:0;letter-spacing:.3px;font-weight:600}
.pill{padding:3px 10px;border-radius:999px;font-size:12px;border:1px solid var(--line);color:var(--mut)}
.pill.run{color:#062;background:var(--ok);border-color:var(--ok);font-weight:700}
.pill.stop{color:var(--mut)}
.main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px;padding:14px 18px 28px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.card h2{margin:0 0 10px;font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);font-weight:600}
.preview{width:100%;border-radius:8px;background:#000;display:block;min-height:180px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{background:#1d2634;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:9px 16px;font-size:13px;cursor:pointer}
button:hover{border-color:var(--acc)}button:disabled{opacity:.45;cursor:not-allowed}
button.go{background:var(--ok);color:#062;border-color:var(--ok);font-weight:700}
button.halt{background:var(--bad);color:#300;border-color:var(--bad);font-weight:700}
label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--mut)}
input,select{background:#0e131a;color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:7px 9px;font-size:13px;min-width:110px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px}
.stat{background:#0e131a;border:1px solid var(--line);border-radius:8px;padding:9px 11px}
.stat b{display:block;font-size:19px;font-weight:650}
.stat span{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
.bars{display:flex;flex-direction:column;gap:6px}
.bar{display:grid;grid-template-columns:104px 1fr 44px;gap:8px;align-items:center;font-size:12px}
.bar i{height:8px;background:#1d2634;border-radius:5px;overflow:hidden;display:block}
.bar i u{display:block;height:100%;background:var(--acc);text-decoration:none}
pre{margin:0;background:#0a0e14;border:1px solid var(--line);border-radius:8px;padding:10px;height:210px;overflow:auto;font:11.5px/1.5 "Cascadia Mono",Consolas,monospace;color:#b9c8da;white-space:pre-wrap}
.mut{color:var(--mut)}.err{color:var(--bad)}.okc{color:var(--ok)}.warn{color:var(--warn)}
.small{font-size:12px}
</style></head><body>
<header>
  <h1>FC Bot Console</h1>
  <span id="status" class="pill stop">STOPPED</span>
  <span id="meta" class="pill">—</span>
  <span id="ext" class="pill" style="display:none"></span>
  <span style="flex:1"></span>
  <span class="mut small" id="clock">—</span>
</header>
<div class="main">
  <div style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <h2>Live game</h2>
      <img id="live" class="preview" alt="live capture">
      <div class="row small mut" style="margin-top:8px"><span id="liveinfo">—</span></div>
    </div>
    <div class="card">
      <h2>Điều khiển</h2>
      <div class="row" style="margin-bottom:10px">
        <button id="start" class="go">▶ Start bot</button>
        <button id="stop" class="halt">■ Stop</button>
        <button id="chk">Kiểm tra thiết bị điều khiển</button>
        <button id="fix">Tự chuyển sang Tay cầm</button>
      </div>
      <div class="row">
        <label>Policy<select id="policy"></select></label>
        <label>Thời lượng (giây)<input id="seconds" type="number" value="600" min="10" max="3600"></label>
        <label>FPS<input id="fps" type="number" value="12" min="3" max="30"></label>
        <label>Stack<input id="stack" type="number" value="3" min="1" max="5"></label>
        <label>HUD mỗi N frame<input id="hud" type="number" value="20" min="0" max="600"></label>
        <label>Stick EMA<input id="ema" type="number" value="0.4" min="0" max="0.95" step="0.05"></label>
        <label>Min-hold nút<input id="minhold" type="number" value="2" min="0" max="10"></label>
        <label style="flex-direction:row;align-items:center;gap:6px"><input id="radar" type="checkbox" checked>Log radar</label>
        <label>Thư mục ghi<input id="record" placeholder="tự sinh"></label>
      </div>
      <div id="msg" class="small" style="margin-top:8px"></div>
    </div>
    <div class="card">
      <h2>Ghi correction — Sếp chơi tay cầm</h2>
      <div class="row" style="margin-bottom:8px">
        <button id="rec" class="go">● Bắt đầu ghi</button>
        <button id="recstop" class="halt">■ Dừng &amp; chốt phiên</button>
        <label>Giây<input id="recseconds" type="number" value="180" min="20" max="1800"></label>
        <label>Loại<select id="rectype">
          <option value="human_correction">correction (ưu tiên)</option>
          <option value="human_demo">demo</option>
        </select></label>
      </div>
      <div class="small mut" id="recinfo">Bot phải dừng trước khi ghi — chỉ 1 tay cầm. Ghi xong bấm "Dừng &amp; chốt phiên".</div>
    </div>
    <div class="card">
      <h2>Log runner</h2>
      <pre id="log">—</pre>
    </div>
  </div>
  <div style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <h2>Phiên hiện tại</h2>
      <div class="grid" id="stats"></div>
    </div>
    <div class="card">
      <h2>Phân bố phím</h2>
      <div class="bars" id="bars"></div>
    </div>
    <div class="card">
      <h2>HUD mới nhất</h2>
      <img id="hud" class="preview" style="min-height:120px" alt="hud">
      <div class="small mut" id="hudinfo" style="margin-top:6px">—</div>
    </div>
    <div class="card">
      <h2>Phiên gần đây</h2>
      <div class="small" id="recent">—</div>
    </div>
    <div class="card" id="ensurecard" style="display:none">
      <h2>Kiểm tra thiết bị</h2>
      <pre id="ensurelog" style="height:150px"></pre>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
/* innerHTML below renders only this server's own /api/state payload (local file names, counters).
   It is a localhost-only operator tool; record names are sanitised server-side to [A-Za-z0-9_.-]. */
let hudDir = null;
function fmt(v, d=0){ return v===undefined||v===null ? '—' : (typeof v==='number' ? v.toFixed(d) : v); }
async function api(path, opt){ const r = await fetch(path, opt); return r.json(); }
function stat(box, items){ box.innerHTML = items.map(([k,v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join(''); }
function bars(box, counts, total){
  const max = Math.max(1, ...Object.values(counts||{}));
  const label = {EAST:'B (sút)', SOUTH:'A (chuyền)', NORTH:'Y', WEST:'X', LEFT_SHOULDER:'LB', RIGHT_SHOULDER:'RB', LEFT_TRIGGER:'LT', RIGHT_TRIGGER:'RT'};
  box.innerHTML = Object.entries(counts||{}).sort((a,b)=>b[1]-a[1]).map(([k,v]) => {
    const pc = total ? (100*v/total).toFixed(1) : '0.0';
    return `<div class="bar"><span class="mut">${label[k]||k}</span><i><u style="width:${Math.round(100*v/max)}%"></u></i><span>${pc}%</span></div>`;
  }).join('') || '<span class="mut small">chưa có dữ liệu</span>';
}
async function refresh(){
  let s;
  try { s = await api('/api/state'); } catch(e){ $('status').textContent='OFFLINE'; $('status').className='pill stop err'; return; }
  $('clock').textContent = s.server_time || '';
  const c = s.child;
  const ext = (s.external||[])[0];
  if (c && c.alive){
    $('status').textContent = 'RUNNING'; $('status').className = 'pill run';
    $('meta').textContent = `pid ${c.pid} · ${c.record} · ${c.elapsed_s}s`;
  } else if (ext){
    $('status').textContent = 'RUNNING (ngoài UI)'; $('status').className='pill run';
    $('meta').textContent = `pid ${ext.pid}`;
  } else {
    $('status').textContent = c && c.exit_code!==undefined ? `STOPPED (exit ${c.exit_code})` : 'STOPPED';
    $('status').className = 'pill stop';
    $('meta').textContent = c && c.record ? c.record : '—';
  }
  $('ext').style.display = ext ? 'inline-block' : 'none';
  if (ext) $('ext').textContent = 'bot ngoài UI — dừng trước khi start';
  const running = !!(c && c.alive) || !!ext;
  $('start').disabled = running;
  $('stop').disabled = !(c && c.alive);
  $('chk').disabled = running; $('fix').disabled = running;
  const st = (c && c.stats) || {};
  stat($('stats'), [
    ['frames', fmt(st.frames)], ['t (s)', fmt(st.t,1)], ['FPS log', (c&&c.args? '': '—')],
    ['nút/frame', fmt(st.buttons_per_frame,2)], ['stick %', fmt(st.stick_pct,1)], ['RT %', fmt(st.rt_pct,1)]
  ]);
  bars($('bars'), st.buttons||{}, st.frames||0);
  const log = (c && c.log_tail) || [];
  $('log').textContent = log.join('\n') || '—';
  $('log').scrollTop = $('log').scrollHeight;
  const fpsLine = [...log].reverse().find(l => l.includes(' fps '));
  if (fpsLine) $('liveinfo').textContent = fpsLine.trim();
  const hud = c && c.hud;
  if (hud && hud.file && hud.file !== hudDir){ hudDir = hud.file; $('hud').src = `/api/hud.jpg?dir=${encodeURIComponent(c.record)}&t=${Date.now()}`; }
  $('hudinfo').textContent = hud && hud.count ? `${hud.count} ảnh · mới nhất ${hud.age_s}s trước` : 'chưa có HUD';
  $('recent').innerHTML = (s.recent||[]).map(r => {
    const bits = [`<b>${r.dir}</b>`];
    if (r.frames) bits.push(`${r.frames} frame`);
    if (r.fps) bits.push(`${(+r.fps).toFixed(1)} fps`);
    if (r.pitch_pct!==undefined) bits.push(`sân ${(+r.pitch_pct).toFixed(1)}%`);
    if (r.seconds) bits.push(`${Math.round(r.seconds)}s`);
    return `<div style="padding:3px 0;border-bottom:1px solid #1b2331">${bits.join(' · ')}</div>`;
  }).join('') || '—';
  const rc = s.recorder || {};
  if (rc.name) {
    const dot = rc.alive ? '● đang ghi' : '■ đã dừng';
    $('recinfo').textContent = `${dot} ${rc.name} · ${rc.frames||0} frame · ${rc.elapsed_s||0}s`
      + (rc.alive ? '' : ' — bấm Dừng & chốt phiên để kiểm định');
  }
  const en = s.ensure || {};
  if (en.running || (en.log||[]).length){ $('ensurecard').style.display='block'; $('ensurelog').textContent = (en.log||[]).join('\n'); $('ensurelog').scrollTop = 1e9; }
  if (!running && (en.log||[]).length) { $('ensurecard').style.display='block'; }
}
async function post(path, body){
  $('msg').textContent = '…';
  try {
    const r = await api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{})});
    $('msg').innerHTML = r.ok ? `<span class="okc">OK${r.pid?` · pid ${r.pid}`:''}${r.record?` · ${r.record}`:''}</span>` : `<span class="err">${r.error||'lỗi'}</span>`;
  } catch(e){ $('msg').innerHTML = `<span class="err">${e}</span>`; }
  refresh();
}
$('start').onclick = () => post('/api/start', {
  policy: $('policy').value, seconds: +$('seconds').value, fps: +$('fps').value,
  stack: +$('stack').value, hud_every: +$('hud').value, record: $('record').value || null,
  stick_ema: +$('ema').value, btn_min_hold: +$('minhold').value, radar_log: $('radar').checked
});
$('stop').onclick = () => post('/api/stop', {});
$('rec').onclick = () => post('/api/record', {seconds: +$('recseconds').value, episode_type: $('rectype').value});
$('recstop').onclick = () => post('/api/record-stop', {});
$('chk').onclick = () => post('/api/ensure', {check_only: true});
$('fix').onclick = () => post('/api/ensure', {check_only: false});
async function boot(){
  const s = await api('/api/state');
  $('policy').innerHTML = (s.policies||[]).map(p => `<option>${p}</option>`).join('');
  $('record').placeholder = 'ui_' + new Date().toISOString().slice(0,16).replace(/[-:T]/g,'');
}
boot(); refresh(); setInterval(refresh, 1500);
setInterval(() => { if ($('live').complete !== undefined) $('live').src = '/api/frame.jpg?t=' + Date.now(); }, 1200);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "FCBotConsole/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, INDEX.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/state":
            try:
                return self._json(_state())
            except Exception as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/api/frame.jpg":
            try:
                return self._send(200, _capture_jpeg(), "image/jpeg")
            except Exception as exc:
                return self._send(503, f"capture failed: {exc}".encode(), "text/plain; charset=utf-8")
        if path == "/api/hud.jpg":
            from urllib.parse import parse_qs, urlparse

            q = parse_qs(urlparse(self.path).query)
            record = _safe_record((q.get("dir") or [""])[0])
            hud = OUT / record / "hud"
            files = sorted(hud.glob("*.jpg")) if hud.is_dir() else []
            if not files:
                return self._send(404, b"no hud", "text/plain")
            return self._send(200, files[-1].read_bytes(), "image/jpeg")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            body = {}
        path = self.path.split("?")[0]
        try:
            if path == "/api/start":
                return self._json(_start_bot(body))
            if path == "/api/stop":
                return self._json(_stop_bot())
            if path == "/api/ensure":
                return self._json(_run_ensure(bool(body.get("check_only"))))
            if path == "/api/record":
                return self._json(_start_record(body))
            if path == "/api/record-stop":
                return self._json(_stop_record())
        except Exception as exc:
            return self._json({"ok": False, "error": str(exc)}, 500)
        return self._json({"ok": False, "error": "unknown route"}, 404)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[ui] FC Bot Console -> http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
