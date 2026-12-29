"""Continue the matched 51 control to one 100 ns production run, with gates.

Run in the existing WSL ACPYPE Python environment. The active 2 ns trial is
allowed to finish first. A failed physical or numerical gate stops the queue;
the last checkpoint and every completed stage remain on disk.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import re
import shutil
import subprocess
import time

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import distance_array

PROJECT = Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system')
WORK = Path('/home/qsargpu/gpr18_51_control')
BACKUP = PROJECT / 'checkpoints'
GMX = '/home/qsargpu/opt/gromacs_gpu/bin/gmx'
BASE = 'GPR18_51_POPC_CHL1_gmx.gro'
TOP = 'GPR18_51_POPC_CHL1_equil.top'
EVENTS = PROJECT / 'pipeline_events.jsonl'
STATUS = PROJECT / 'pipeline_status.json'


def emit(stage, state, **details):
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'stage': stage,
              'state': state, **details}
    with EVENTS.open('a') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    temp = STATUS.with_suffix('.json.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temp.replace(STATUS)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def command(args, log, input_text=None):
    with (PROJECT / log).open('w') as handle:
        result = subprocess.run(args, cwd=WORK, input=input_text, text=True,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'command failed ({result.returncode}); see {log}: {args}')


def backup_stage(stage):
    BACKUP.mkdir(exist_ok=True)
    for suffix in ('tpr', 'gro', 'cpt', 'edr', 'xtc'):
        source = WORK / f'{stage}.{suffix}'
        assert source.is_file() and source.stat().st_size > 0, source
        target = BACKUP / source.name
        if suffix == 'cpt' or not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
    for filename in (f'{stage}.log',):
        source = WORK / filename
        if source.exists():
            shutil.copy2(source, PROJECT / filename)


def energy_stats(stage, duration_ps):
    xvg = WORK / f'{stage}_qc_energy.xvg'
    terms = 'Temperature\nPressure\nDensity\nBox-X\nBox-Y\nBox-Z\n0\n'
    command([GMX, 'energy', '-f', f'{stage}.edr', '-o', str(xvg)],
            f'energy_{stage}.log', terms)
    names = re.findall(r'^@ s\d+ legend "([^"]+)"', xvg.read_text(), re.M)
    data = np.loadtxt(xvg, comments=('@', '#'))
    assert data.ndim == 2 and data.shape[1] == len(names) + 1, (names, data.shape)
    assert abs(data[-1, 0] - duration_ps) < 2.1, (stage, data[-1, 0], duration_ps)
    values = {name: data[:, i + 1] for i, name in enumerate(names)}
    for name in ('Temperature', 'Pressure', 'Density', 'Box-X', 'Box-Y', 'Box-Z'):
        assert name in values, (name, names)
    time_ps = data[:, 0]
    last = time_ps >= max(0, duration_ps - min(1000, duration_ps / 2))
    area = values['Box-X'] * values['Box-Y']
    result = {'tail_temperature_K': float(values['Temperature'][last].mean()),
              'tail_pressure_bar': float(values['Pressure'][last].mean()),
              'tail_density_kg_m3': float(values['Density'][last].mean()),
              'tail_box_x_nm': float(values['Box-X'][last].mean()),
              'tail_box_y_nm': float(values['Box-Y'][last].mean()),
              'tail_area_nm2': float(area[last].mean())}
    if duration_ps >= 2000:
        earlier = (time_ps >= duration_ps - 2000) & (time_ps < duration_ps - 1000)
        later = time_ps >= duration_ps - 1000
        result['last_two_1ns_area_change_percent'] = float(
            100 * (area[later].mean() / area[earlier].mean() - 1))
    return result


def trajectory_stats(stage, duration_ps):
    u = mda.Universe(str(WORK / BASE), str(WORK / f'{stage}.xtc'))
    ref = mda.Universe(str(WORK / BASE))
    ligand = u.select_atoms('resname UNL and not name H*')
    ca = u.select_atoms('protein and name CA')
    protein = u.select_atoms('protein and not name H*')
    assert len(ligand) == 33 and len(ca) == 278
    ref_lig = ref.atoms[ligand.indices].positions.copy()
    ref_ca = ref.atoms[ca.indices].positions.copy()
    observations = []
    for ts in u.trajectory:
        xyz = ca.positions.copy()
        a, b = xyz.mean(0), ref_ca.mean(0)
        left, _, right = np.linalg.svd((xyz - a).T @ (ref_ca - b))
        corr = np.eye(3)
        corr[-1, -1] = np.linalg.det(left @ right)
        rotation = left @ corr @ right
        aligned = (ligand.positions - a) @ rotation + b
        rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref_lig) ** 2, axis=1))))
        contacts = distance_array(ligand.positions, protein.positions, box=ts.dimensions)
        nearest = contacts.min(axis=1)
        observations.append((float(ts.time), rmsd, float(nearest.min()),
                             int(np.count_nonzero(nearest < 4))))
    assert observations and abs(observations[-1][0] - duration_ps) < 11
    tail = [row for row in observations if row[0] >= duration_ps * .8]
    result = {'frames': len(observations), 'last_time_ps': observations[-1][0],
              'ligand_RMSD_A_max': max(row[1] for row in observations),
              'ligand_RMSD_A_last': observations[-1][1],
              'ligand_protein_min_A': min(row[2] for row in observations),
              'ligand_heavy_contacts_4A_last20pct_min': min(row[3] for row in tail),
              'ligand_heavy_contacts_4A_last20pct_mean': float(np.mean([row[3] for row in tail]))}
    return result


def quality_gate(stage, duration_ps, require_area_stable=False):
    mdrun_text = (PROJECT / f'mdrun_{stage}.log').read_text(errors='replace')
    assert 'Writing final coordinates.' in mdrun_text, f'{stage}: no final coordinates marker'
    assert not re.search(r'LINCS WARNING|Fatal error|Segmentation fault', mdrun_text, re.I)
    values = {**energy_stats(stage, duration_ps), **trajectory_stats(stage, duration_ps)}
    issues = []
    if not 305 <= values['tail_temperature_K'] <= 315:
        issues.append('temperature outside 305–315 K')
    if not 950 <= values['tail_density_kg_m3'] <= 1100:
        issues.append('density outside 950–1100 kg/m3')
    if values['ligand_protein_min_A'] < 1.8:
        issues.append('severe protein–ligand overlap')
    if values['ligand_heavy_contacts_4A_last20pct_min'] < 5:
        issues.append('ligand lost pocket contact in late frames')
    if require_area_stable and abs(values.get('last_two_1ns_area_change_percent', 100)) > 1.5:
        issues.append('last two 1ns membrane areas differ by >1.5%')
    report = {'stage': stage, 'duration_ps': duration_ps, 'metrics': values,
              'passed': not issues, 'issues': issues}
    (PROJECT / f'qc_{stage}.json').write_text(json.dumps(report, indent=2) + '\n')
    emit(stage, 'quality_passed' if not issues else 'quality_failed',
         duration_ps=duration_ps, metrics=values, passed=not issues, issues=issues)
    return report


def run_stage(stage, previous, mdp_source, duration_ps, gate_area=False):
    source = PROJECT / mdp_source
    assert source.is_file(), source
    shutil.copy2(source, WORK / f'{stage}.mdp')
    assert (WORK / f'{previous}.gro').stat().st_size > 0
    assert (WORK / f'{previous}.cpt').stat().st_size > 0
    emit(stage, 'preparing', previous=previous, duration_ps=duration_ps)
    command([GMX, 'grompp', '-f', f'{stage}.mdp', '-c', f'{previous}.gro',
             '-t', f'{previous}.cpt', '-p', TOP, '-o', f'{stage}.tpr',
             '-maxwarn', '0'], f'grompp_{stage}.log')
    emit(stage, 'running', previous=previous, duration_ps=duration_ps)
    command([GMX, 'mdrun', '-deffnm', stage, '-nb', 'gpu', '-pme', 'gpu',
             '-ntmpi', '1', '-ntomp', '8'], f'mdrun_{stage}.log')
    report = quality_gate(stage, duration_ps, gate_area)
    backup_stage(stage)
    if not report['passed']:
        raise RuntimeError(f'{stage} failed quality gate: {report["issues"]}')
    emit(stage, 'complete', duration_ps=duration_ps)
    return stage, report


def wait_for_active_trial():
    stage = 'npt_2ns_unrestrained_trial'
    started = time.monotonic()
    while True:
        status = (PROJECT / f'{stage}.status').read_text().strip()
        if status.startswith('unrestrained 2ns complete'):
            break
        if time.monotonic() - started > 3 * 3600:
            raise TimeoutError('Existing 2 ns trial did not complete within 3 h')
        time.sleep(30)
    report = quality_gate(stage, 2000)
    backup_stage(stage)
    if not report['passed']:
        raise RuntimeError(f'2 ns trial failed quality gate: {report["issues"]}')
    emit(stage, 'complete', duration_ps=2000)
    return stage


def resume_paused_stage(stage, duration_ps):
    """Append to the existing GROMACS output from the saved checkpoint."""
    for suffix in ('tpr', 'cpt', 'xtc', 'edr'):
        path = WORK / f'{stage}.{suffix}'
        assert path.is_file() and path.stat().st_size > 0, path
    assert not (WORK / f'{stage}.gro').exists(), 'Stage already completed; inspect before resume'
    emit(stage, 'resuming_from_checkpoint', duration_ps=duration_ps,
         checkpoint=str(WORK / f'{stage}.cpt'))
    command([GMX, 'mdrun', '-deffnm', stage, '-cpi', f'{stage}.cpt',
             '-append', '-nb', 'gpu', '-pme', 'gpu', '-ntmpi', '1', '-ntomp', '8'],
            f'mdrun_{stage}.log')
    report = quality_gate(stage, duration_ps)
    backup_stage(stage)
    if not report['passed']:
        raise RuntimeError(f'{stage} failed quality gate: {report["issues"]}')
    emit(stage, 'complete', duration_ps=duration_ps)
    return stage, report


def main():
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if (status.get('state') == 'paused_by_user' and
            status.get('stage') == 'production_51_100ns'):
        resume_paused_stage('production_51_100ns', 100000)
        emit('pipeline', '100ns_complete', output=str(WORK / 'production_51_100ns.xtc'))
        return
    resumed = (status.get('state') == 'paused_by_user' and
               status.get('stage') == 'npt_5ns_unrestrained_extension3')
    if resumed:
        previous, report = resume_paused_stage('npt_5ns_unrestrained_extension3', 5000)
        stable = abs(report['metrics']['last_two_1ns_area_change_percent']) <= 1.5
        if stable:
            emit(previous, 'membrane_area_gate_passed', after_extensions=3)
        start_extension = 9 if stable else 4
    else:
        emit('pipeline', 'waiting_for_2ns_trial')
        previous = wait_for_active_trial()
        start_extension = 1
    for i in range(start_extension, 9):
        stage = 'npt_5ns_unrestrained_extension' + (str(i) if i > 1 else '')
        mdp = f'{stage}.mdp' if i <= 3 else 'npt_5ns_unrestrained_extension3.mdp'
        previous, report = run_stage(stage, previous, mdp, 5000)
        stable = abs(report['metrics']['last_two_1ns_area_change_percent']) <= 1.5
        if i >= 3 and stable:
            emit(stage, 'membrane_area_gate_passed', after_extensions=i)
            break
        if i == 8:
            raise RuntimeError('Membrane area did not meet stability gate after 8 extensions')
    previous, _ = run_stage('production_pilot_10ns', previous,
                            'production_pilot_10ns.mdp', 10000, gate_area=True)
    run_stage('production_51_100ns', previous,
              'production_51_100ns.mdp', 100000)
    emit('pipeline', '100ns_complete', output=str(WORK / 'production_51_100ns.xtc'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        emit('pipeline', 'stopped', error=repr(exc))
        raise
