#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control
WORK=/home/qsargpu/gpr18_51_control
AMBER=/home/qsargpu/opt/acpype_env/lib/python3.12/site-packages/acpype/amber_linux
cp "$PROJECT/02_ligand_params/GPR18_51_neutral.acpype/GPR18_51_neutral_AC.frcmod" "$WORK/"
cp "$PROJECT/02_ligand_params/GPR18_51_neutral_AC_UNL_neutral.lib" "$WORK/"
cp "$PROJECT/03_system/leap_51_membrane.in" "$WORK/"
cd "$WORK"
export AMBERHOME="$AMBER"
"$AMBER/bin/tleap" -f leap_51_membrane.in > "$PROJECT/03_system/leap_51_membrane.log" 2>&1
test -s GPR18_51_POPC_CHL1_lipid.top
test -s GPR18_51_POPC_CHL1_lipid.crd
echo "51 matched membrane Amber topology created"
