#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
test ! -s "$PROJECT/npt_2ns_unrestrained_trial.pid"
nohup bash "$PROJECT/run_npt_2ns_unrestrained_trial.sh" > "$PROJECT/npt_2ns_unrestrained_trial.runner.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PROJECT/npt_2ns_unrestrained_trial.pid"
sleep 2
kill -0 "$pid"
echo "unrestrained 2ns NPT runner PID $pid"
