#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
PY=/home/qsargpu/opt/acpype_env/bin/python
test ! -s "$PROJECT/pipeline.pid"
nohup "$PY" -u "$PROJECT/run_to_100ns.py" > "$PROJECT/pipeline_runner.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PROJECT/pipeline.pid"
sleep 2
kill -0 "$pid"
echo "51 to 100 ns pipeline PID $pid"
