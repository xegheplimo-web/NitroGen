#!/usr/bin/env bash
# Final gate evidence: 3 x 300 s NitroGen episodes with the config chosen by the plan-A sweep
# (ctx=1, cfg=1.0, fps=20). One model server for the whole batch.
set -u
cd /e/NitroGen-main || exit 1
SECS=${SECS:-300}
FPS=${FPS:-20}

powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*scripts/serve.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >/dev/null 2>&1
for _ in $(seq 1 20); do netstat -ano | grep -q ':5555 .*LISTENING' || break; sleep 1; done

.venv/Scripts/python.exe scripts/serve.py wheels/ng.pt --port 5555 --ctx 1 --cfg 1.0 > out/soccer/serve_final.log 2>&1 &
ready=0
for _ in $(seq 1 90); do
  if netstat -ano | grep -q ':5555 .*LISTENING'; then ready=1; break; fi
  sleep 2
done
[ "$ready" -eq 1 ] || { echo "SERVER FAILED"; tail -5 out/soccer/serve_final.log; exit 1; }
echo "server up (ctx=1 cfg=1.0)"
sleep 3

for i in 1 2 3; do
  echo "=== final run $i ==="
  .venv/Scripts/python.exe scripts/play_soccer.py --policy nitrogen --port 5555 \
      --seconds "$SECS" --fps "$FPS" --reload --record \
      --out "out/soccer/final_run$i" > "out/soccer/final_run$i.log" 2>&1
  echo "run $i exit=$?"
  grep -h "\[policy\]" "out/soccer/final_run$i.log" | head -1
done

echo FINAL_DONE
