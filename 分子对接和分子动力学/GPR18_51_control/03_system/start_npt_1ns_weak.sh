#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
test ! -s "$PROJECT/npt_1ns_weak.pid"
nohup bash "$PROJECT/run_npt_1ns_weak.sh" > "$PROJECT/npt_1ns_weak.runner.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PROJECT/npt_1ns_weak.pid"
sleep 2
kill -0 "$pid"
echo "weak NPT runner PID $pid"
