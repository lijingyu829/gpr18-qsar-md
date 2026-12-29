#!/usr/bin/env bash
set -euo pipefail
cd /home/qsargpu/gpr18_51a_apl115/rep2_60ns
printf 'Temperature\nPressure\nBox-X\nBox-Y\nDensity\n0\n' | /home/qsargpu/opt/gromacs_gpu/bin/gmx energy -f production_rep2_60ns.edr -o production_rep2_100ns_all_energy.xvg > production_rep2_100ns_all_energy_summary.log 2>&1
