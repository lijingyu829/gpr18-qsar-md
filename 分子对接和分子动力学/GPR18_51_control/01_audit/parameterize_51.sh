#!/usr/bin/env bash
set -euo pipefail
WORK=/home/qsargpu/gpr18_51_control
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control
ACPYPE=/home/qsargpu/opt/acpype_env/bin/acpype
mkdir -p "$WORK" "$PROJECT/02_ligand_params"
cp "$PROJECT/01_audit/compound51_neutral_for_acpype.mdl" "$WORK/compound51_neutral.mdl"
cd "$WORK"
"$ACPYPE" -i compound51_neutral.mdl -b GPR18_51_neutral -n 0 -a gaff2 -c bcc > "$PROJECT/02_ligand_params/acpype_run.log" 2>&1
test -s GPR18_51_neutral.acpype/GPR18_51_neutral_AC.frcmod
test -s GPR18_51_neutral.acpype/GPR18_51_neutral_AC.lib
cp -a GPR18_51_neutral.acpype "$PROJECT/02_ligand_params/"
echo "Neutral 51 GAFF2/AM1-BCC parameterization complete"
