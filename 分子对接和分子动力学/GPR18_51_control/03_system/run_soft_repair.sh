#!/usr/bin/env bash
set -euo pipefail
cd /home/qsargpu/gpr18_51_control
/home/qsargpu/opt/acpype_env/bin/python /mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system/soft_repair_openmm.py > /mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system/soft_repair.log 2>&1
test -s soft_repaired.gro
cp soft_repair_audit.json /mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system/
echo '51 membrane coordinate repair complete'
