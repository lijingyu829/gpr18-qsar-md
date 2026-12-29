"""Reproducible late-window analysis of the three finished GPR18–51a runs.

All distances are in Angstrom and all times are in ps unless stated otherwise.
The source trajectories and TPR files are read only. This script does not run MD.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import warnings

import MDAnalysis as mda
from MDAnalysis.lib.mdamath import make_whole
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform


OUT = Path(__file__).resolve().parent
LINUX = Path('/home/qsargpu/gpr18_51a_apl115')
RUNS = (
    (LINUX, 'production_rep1_100ns', 'production_rep1_100ns'),
    (LINUX / 'rep2_60ns', 'production_rep2_100ns', 'production_rep2_60ns'),
    (LINUX / 'rep3_100ns', 'production_rep3_100ns', 'production_rep3_100ns'),
)
WINDOW_START_PS = 80000
SAMPLE_PS = 100
CLUSTER_CUTOFF_A = 2.0
HB_DA_MAX_A = 3.5
HB_DHA_MIN_DEG = 150.0
KEY_RESIDUES = (83, 156, 157, 173, 230, 245, 254, 257)


def fit_row(mobile: np.ndarray, reference: np.ndarray):
    """Return row-vector rotation and centroids for a proper Kabsch fit."""
    a = mobile.mean(axis=0)
    b = reference.mean(axis=0)
    uu, _, vv = np.linalg.svd((mobile - a).T @ (reference - b))
    sign = np.linalg.det(uu @ vv)
    diag = np.diag([1, 1, 1 if sign >= 0 else -1])
    rot = uu @ diag @ vv
    return rot, a, b


def bonded_hydrogen_pairs(group):
    result = []
    for atom in group:
        if atom.element not in ('N', 'O', 'S'):
            continue
        for other in atom.bonded_atoms:
            if other.element == 'H':
                result.append((atom.index, other.index))
    return result


def acceptor_indices(group):
    result = []
    for atom in group:
        if atom.element == 'O':
            result.append(atom.index)
        elif atom.element == 'N' and atom.charge <= -0.3 and not any(
            other.element == 'H' for other in atom.bonded_atoms
        ):
            result.append(atom.index)
    return np.asarray(result, dtype=int)


def hbond_pairs(positions, box, donors, acceptors):
    """D–A <= 3.5 A and D–H···A >= 150 degrees, minimum-image box."""
    if not donors or not len(acceptors):
        return []
    dh = np.asarray(donors, dtype=int)
    d = positions[dh[:, 0]]
    h = positions[dh[:, 1]]
    a = positions[acceptors]
    da = a[None, :, :] - d[:, None, :]
    da -= box * np.rint(da / box)
    da2 = np.einsum('ijk,ijk->ij', da, da)
    candidates = np.where(da2 <= HB_DA_MAX_A**2)
    if not len(candidates[0]):
        return []
    di, ai = candidates
    hd = d[di] - h[di]
    hd -= box * np.rint(hd / box)
    ha = a[ai] - h[di]
    ha -= box * np.rint(ha / box)
    cosine = np.einsum('ij,ij->i', hd, ha) / (
        np.linalg.norm(hd, axis=1) * np.linalg.norm(ha, axis=1)
    )
    good = cosine <= np.cos(np.deg2rad(HB_DHA_MIN_DEG))
    return [
        (int(dh[di[k], 0]), int(dh[di[k], 1]), int(acceptors[ai[k]]),
         float(np.sqrt(da2[di[k], ai[k]])),
         float(np.rad2deg(np.arccos(np.clip(cosine[k], -1, 1)))))
        for k in np.flatnonzero(good)
    ]


def membrane_local(p31_xyz, protein_xy, box):
    delta = p31_xyz[:, :2] - protein_xy
    delta -= box[:2] * np.rint(delta / box[:2])
    radius = np.linalg.norm(delta, axis=1)
    mid = np.median(p31_xyz[:, 2])
    upper = p31_xyz[:, 2] > mid
    result = []
    for lo, hi in ((2.5, 4.0), (4.0, 5.5)):
        annulus = (radius >= lo * 10) & (radius < hi * 10)
        above = annulus & upper
        below = annulus & ~upper
        nup, nlow = int(above.sum()), int(below.sum())
        gap = float((p31_xyz[above, 2].mean() - p31_xyz[below, 2].mean()) / 10) if min(nup, nlow) >= 5 else None
        result.append((gap, nup, nlow))
    return result


def main():
    warnings.filterwarnings('ignore', category=UserWarning, module='MDAnalysis')
    uref = mda.Universe(str(RUNS[0][0] / (RUNS[0][1] + '.tpr')),
                         str(RUNS[0][0] / (RUNS[0][2] + '.xtc')))
    uref.trajectory[-1]
    reference_ca = uref.select_atoms('protein and name CA').positions.copy()
    reference_ligand = uref.select_atoms('resname UNL and not name H*').positions.copy()
    assert reference_ca.shape == (278, 3)
    pocket_ca_mask = np.min(np.linalg.norm(reference_ca[:, None, :] - reference_ligand[None, :, :], axis=2), axis=1) <= 15.0
    assert pocket_ca_mask.sum() >= 20

    poses = []
    local_poses = []
    pose_run = []
    frame_indices = []
    rmsf_by_run = []
    hbond_rows = []
    hbond_frame_rows = []
    membrane_rows = []
    ligand_bond_max = []
    atom_identity = None
    for run_no, (folder, tpr_prefix, xtc_prefix) in enumerate(RUNS, 1):
        print(f'Opening replicate {run_no}', flush=True)
        u = mda.Universe(str(folder / (tpr_prefix + '.tpr')),
                         str(folder / (xtc_prefix + '.xtc')))
        assert len(u.trajectory) == 10001
        ca = u.select_atoms('protein and name CA')
        protein = u.select_atoms('protein')
        ligand = u.select_atoms('resname UNL')
        lig_heavy = u.select_atoms('resname UNL and not name H*')
        p31 = u.select_atoms('resname PC and name P31')
        assert len(ca) == 278 and len(lig_heavy) == 33 and len(p31) == 373
        identity = [(a.resid, a.resname, a.name) for a in protein] + [(a.resid, a.resname, a.name) for a in ligand]
        if atom_identity is None:
            atom_identity = identity
        else:
            assert atom_identity == identity, f'Atom identity differs in replicate {run_no}'
        prot_donors = bonded_hydrogen_pairs(protein)
        lig_donors = bonded_hydrogen_pairs(ligand)
        prot_acceptors = acceptor_indices(protein)
        lig_acceptors = acceptor_indices(ligand)
        protein_resnames = {a.resid: a.resname for a in ca}
        assert len(lig_donors) > 0 and len(lig_acceptors) > 0
        ca_samples = []
        times = []
        run_poses = []
        sample_frames = range(WINDOW_START_PS // 10, 10001, SAMPLE_PS // 10)
        for ts in u.trajectory[sample_frames.start:sample_frames.stop:sample_frames.step]:
            frame = int(ts.frame)
            time = float(ts.time)
            assert abs(time - frame * 10) < 0.1
            # The ligand is covalently whole before its pose is compared.
            make_whole(ligand, inplace=True)
            if run_no == 1 and frame == 10000:
                rot, aa, bb = fit_row(ca.positions, reference_ca)
                assert np.sqrt(np.mean(np.sum(((ca.positions-aa)@rot+bb-reference_ca)**2, axis=1))) < 1e-3
            rot, moving_centroid, ref_centroid = fit_row(ca.positions, reference_ca)
            aligned_ca = (ca.positions - moving_centroid) @ rot + ref_centroid
            aligned_lig = (lig_heavy.positions - moving_centroid) @ rot + ref_centroid
            local_rot, local_moving, local_ref = fit_row(ca.positions[pocket_ca_mask], reference_ca[pocket_ca_mask])
            local_poses.append((lig_heavy.positions - local_moving) @ local_rot + local_ref)
            ca_samples.append(aligned_ca)
            run_poses.append(aligned_lig)
            poses.append(aligned_lig)
            pose_run.append(run_no)
            frame_indices.append(frame)
            times.append(time)
            box = ts.dimensions[:3].astype(float)
            # Full coordinates are needed only for the small donor/acceptor sets.
            positions = u.atoms.positions
            bonds = np.asarray([(a.index, b.index) for a, b in ligand.bonds], dtype=int)
            bv = positions[bonds[:, 0]] - positions[bonds[:, 1]]
            bv -= box * np.rint(bv / box)
            ligand_bond_max.append(float(np.linalg.norm(bv, axis=1).max()))
            events = hbond_pairs(positions, box, prot_donors, lig_acceptors)
            events += hbond_pairs(positions, box, lig_donors, prot_acceptors)
            residues_here = set()
            for donor, hydrogen, acceptor, dist, angle in events:
                protein_atom = u.atoms[donor if donor < ligand.indices[0] else acceptor]
                assert protein_atom.resid in protein_resnames
                residues_here.add(int(protein_atom.resid))
                hbond_rows.append((run_no, time / 1000, int(protein_atom.resid), protein_atom.resname,
                                   protein_atom.name, 'protein_donor' if donor < ligand.indices[0] else 'ligand_donor',
                                   u.atoms[donor].name, u.atoms[hydrogen].name, u.atoms[acceptor].name,
                                   round(dist, 4), round(angle, 2)))
            hbond_frame_rows.append((run_no, time / 1000, len(events), ';'.join(str(x) for x in sorted(residues_here))))
            local = membrane_local(p31.positions, ca.select_atoms('resid 50:260').positions[:, :2].mean(axis=0), box)
            membrane_rows.append((run_no, time / 1000, *local[0], *local[1]))
        assert len(times) == 201 and abs(times[0] - 80000) < 0.1 and abs(times[-1] - 100000) < 0.1
        ca_series = np.asarray(ca_samples, dtype=np.float32)
        avg_ca = ca_series.mean(axis=0)
        rmsf = np.sqrt(((ca_series-avg_ca)**2).sum(axis=2).mean(axis=0))
        rmsf_by_run.append(rmsf)
        print(f'Replicate {run_no}: {len(times)} late frames, {len(hbond_rows)} cumulative H-bond events', flush=True)

    poses = np.asarray(poses, dtype=np.float32)
    assert poses.shape == (603, 33, 3)
    distances = pdist(poses.reshape(603, -1).astype(np.float64), metric='euclidean') / np.sqrt(33)
    link = linkage(distances, method='average')
    local_poses = np.asarray(local_poses, dtype=np.float32)
    local_distances = pdist(local_poses.reshape(603, -1).astype(np.float64), metric='euclidean') / np.sqrt(33)
    local_link = linkage(local_distances, method='average')
    local_labels = fcluster(local_link, t=CLUSTER_CUTOFF_A, criterion='distance')
    labels = fcluster(link, t=CLUSTER_CUTOFF_A, criterion='distance')
    cluster_counts = Counter(labels)
    matrix = squareform(distances)
    np.save(OUT/'pose_pairwise_RMSD_A.npy', matrix.astype(np.float32))
    pairwise_medians = {}
    run_array = np.asarray(pose_run)
    for i in (1, 2, 3):
        for j in range(i, 4):
            sub = matrix[np.ix_(run_array == i, run_array == j)]
            if i == j:
                sub = sub[np.triu_indices_from(sub, k=1)]
            pairwise_medians[f'rep{i}_rep{j}'] = round(float(np.median(sub)), 3)
    clusters = []
    for label, size in cluster_counts.most_common():
        indices = np.flatnonzero(labels == label)
        medoid = int(indices[np.argmin(matrix[np.ix_(indices, indices)].mean(axis=1))])
        counts = {f'rep{i}': int(np.sum(np.asarray(pose_run)[indices] == i)) for i in (1, 2, 3)}
        clusters.append({'cluster': int(label), 'frames': int(size), 'fraction': round(size/603, 4),
                         'counts': counts, 'medoid_replicate': int(pose_run[medoid]),
                         'medoid_frame': int(frame_indices[medoid]),
                         'medoid_time_ns': frame_indices[medoid] / 100,
                         'within_cluster_mean_RMSD_A': round(float(matrix[np.ix_(indices, indices)].mean()), 3)})
    for cluster in clusters[:5]:
        run = cluster['medoid_replicate'] - 1
        folder, tpr_prefix, xtc_prefix = RUNS[run]
        u = mda.Universe(str(folder / (tpr_prefix + '.tpr')), str(folder / (xtc_prefix + '.xtc')))
        u.trajectory[cluster['medoid_frame']]
        make_whole(u.select_atoms('resname UNL'), inplace=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            u.select_atoms('protein or resname UNL').write(str(OUT / f'cluster_{cluster["cluster"]}_medoid_rep{run+1}_{cluster["medoid_time_ns"]:.1f}ns.pdb'))
    with (OUT/'pose_cluster_assignments.csv').open('w', newline='') as h:
        w = csv.writer(h); w.writerow(['replicate', 'time_ns', 'frame', 'global_CA_cluster_2A', 'pocket_CA_cluster_2A'])
        for i in range(603): w.writerow((pose_run[i], frame_indices[i]/100, frame_indices[i], int(labels[i]), int(local_labels[i])))
    with (OUT/'hbond_events.csv').open('w', newline='') as h:
        w = csv.writer(h); w.writerow(['replicate','time_ns','protein_resid','protein_resname','protein_atom','direction','donor','hydrogen','acceptor','DA_A','DHA_deg']); w.writerows(hbond_rows)
    with (OUT/'hbond_frames.csv').open('w', newline='') as h:
        w = csv.writer(h); w.writerow(['replicate','time_ns','count','protein_residues']); w.writerows(hbond_frame_rows)
    with (OUT/'local_membrane_P31.csv').open('w', newline='') as h:
        w = csv.writer(h); w.writerow(['replicate','time_ns','inner_2p5to4_nm_gap_nm','inner_upper_count','inner_lower_count','outer_4to5p5_nm_gap_nm','outer_upper_count','outer_lower_count']); w.writerows(membrane_rows)
    with (OUT/'protein_CA_RMSF_last20.csv').open('w', newline='') as h:
        w = csv.writer(h); w.writerow(['resid','resname','rep1_RMSF_A','rep2_RMSF_A','rep3_RMSF_A']);
        for i in range(278): w.writerow([i+1, protein_resnames[i+1], *[round(float(x[i]), 4) for x in rmsf_by_run]])
    hbond_occupancy = {}
    for run_no in (1, 2, 3):
        frames = [row for row in hbond_frame_rows if row[0] == run_no]
        hbond_occupancy[f'rep{run_no}'] = {
            'mean_bonds_per_frame': round(float(np.mean([r[2] for r in frames])), 3),
            'fraction_frames_any_hbond': round(float(np.mean([r[2] > 0 for r in frames])), 3),
            'key_residue_frame_occupancy': {
                f'{protein_resnames[resid]}{resid}': round(sum(str(resid) in r[3].split(';') for r in frames)/201, 3)
                for resid in KEY_RESIDUES
            },
        }
    membrane_summary = {}
    for run_no in (1, 2, 3):
        records = [r for r in membrane_rows if r[0] == run_no]
        membrane_summary[f'rep{run_no}'] = {}
        for name, gap_col, up_col, low_col in [('inner_2p5to4_nm',2,3,4),('outer_4to5p5_nm',5,6,7)]:
            vals = [r[gap_col] for r in records if r[gap_col] is not None]
            membrane_summary[f'rep{run_no}'][name] = {
                'valid_frames': len(vals), 'mean_gap_nm': round(float(np.mean(vals)), 4) if vals else None,
                'minimum_leaflet_count': min(min(r[up_col],r[low_col]) for r in records),
            }
    summary = {
        'source': 'three completed 100 ns GPR18–51a production runs, original Linux XTC/TPR',
        'window_ns': [80,100], 'interval_ps': SAMPLE_PS, 'frames_per_replicate': 201,
        'alignment': 'all 278 receptor C-alpha atoms to replicate 1 final frame',
        'pocket_fit_sensitivity': {
            'definition': 'receptor CA atoms within 15 A of ligand heavy atoms in replicate 1 final frame',
            'CA_count': int(pocket_ca_mask.sum()),
            'clusters_at_2A': int(len(set(local_labels))),
            'cluster_composition': [
                {'cluster': int(label), 'frames': int(np.sum(local_labels == label)),
                 'counts': {f'rep{i}': int(np.sum((local_labels == label) & (np.asarray(pose_run) == i))) for i in (1,2,3)}}
                for label in sorted(set(local_labels), key=lambda x: -np.sum(local_labels == x))
            ],
        },
        'pose_atoms': '33 ligand heavy atoms, same topology and atom order in each repeat',
        'cluster_method': 'average-linkage, receptor-aligned ligand positional RMSD, no ligand refit',
        'cluster_cutoff_A': CLUSTER_CUTOFF_A, 'clusters_at_1p5_2_2p5_3A': {
            str(c): len(set(fcluster(link,t=c,criterion='distance'))) for c in (1.5,2.0,2.5,3.0)
        }, 'pose_pairwise_median_RMSD_A': pairwise_medians, 'clusters': clusters,
        'hbond_definition': 'N/O/S donor with bonded H; O acceptor or N acceptor with charge <= -0.3 and no bonded H; donor–acceptor <= 3.5 A; D-H-A >= 150 degrees; minimum-image PBC',
        'hbond_occupancy': hbond_occupancy,
        'rmsf_definition': 'per-run 80–100 ns receptor C-alpha RMSF after receptor C-alpha fitting',
        'rmsf_key_residues_A': {f'{protein_resnames[i]}{i}': [round(float(x[i-1]),3) for x in rmsf_by_run] for i in KEY_RESIDUES},
        'local_membrane_definition': 'P31 upper-minus-lower mean z within XY annuli around protein residues 50–260 CA center; requires >=5 P31 per leaflet per frame',
        'local_membrane': membrane_summary,
        'ligand_max_bond_length_A': round(max(ligand_bond_max), 3),
        'limitations': ['Late-window clustering is cutoff-dependent and does not by itself prove kinetic or thermodynamic convergence.',
                        'Hydrogen-bond occupancy is geometric and sensitive to acceptor assignment and ligand protonation.',
                        'The selected neutral ligand topology has no formal ion pair; contact distances must not be called salt bridges.',
                        'P31 layer spacing is a headgroup metric, not hydrophobic membrane thickness.'],
    }
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k:summary[k] for k in ('clusters_at_1p5_2_2p5_3A','clusters','hbond_occupancy','rmsf_key_residues_A','local_membrane','ligand_max_bond_length_A')}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__': main()
