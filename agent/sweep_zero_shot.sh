#!/usr/bin/env bash
# Plan A: bounded zero-shot sweep. Three configs x SECS seconds, each with a fresh model server.
# Usage: SECS=120 bash agent/sweep_zero_shot.sh
set -u
cd /e/NitroGen-main || exit 1
SECS=${SECS:-120}

names=(ctx1_cfg1.5_fps15 ctx1_cfg1.0_fps20)
ctxs=(1 1)
cfgs=(1.5 1.0)
fpss=(15 20)

kill_server() {
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*scripts/serve.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >/dev/null 2>&1
  for _ in $(seq 1 20); do
    netstat -ano | grep -q ':5555 .*LISTENING' || return 0
    sleep 1
  done
  echo "WARN: port 5555 still listening after kill"
  return 1
}

for i in 0 1; do
  name=${names[$i]}
  echo "=== $name (ctx=${ctxs[$i]} cfg=${cfgs[$i]} fps=${fpss[$i]}) ==="
  kill_server || exit 1
  .venv/Scripts/python.exe scripts/serve.py wheels/ng.pt --port 5555 \
      --ctx "${ctxs[$i]}" --cfg "${cfgs[$i]}" > "out/soccer/serve3_$name.log" 2>&1 &

  ready=0
  for _ in $(seq 1 90); do
    if netstat -ano | grep -q ':5555.*[Ll][Ii][Ss][Tt][Ee][Nn][Ii][Nn][Gg]'; then ready=1; break; fi
    sleep 2
  done
  if [ "$ready" -ne 1 ]; then
    echo "SERVER FAILED for $name (see out/soccer/serve_$name.log)"
    tail -5 "out/soccer/serve_$name.log"
    continue
  fi
  sleep 3

  .venv/Scripts/python.exe scripts/play_soccer.py --policy nitrogen --port 5555 \
      --seconds "$SECS" --fps "${fpss[$i]}" --reload \
      --out "out/soccer/sweep3_$name" > "out/soccer/sweep3_$name.log" 2>&1
  echo "$name exit=$?"
  grep -h "\[policy\]" "out/soccer/sweep3_$name.log" | head -1
done

kill_server
echo SWEEP_DONE
