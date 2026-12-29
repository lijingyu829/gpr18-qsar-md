"""Compare the paper GPR18 homology model with the local AlphaFold receptor."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "分子对接和分子动力学" / "GPR18_51_MD" / "03_complex" / "paper_reference" / "jm3c02423_si_002.pdb"
ALPHAFOLD = ROOT / "分子对接和分子动力学" / "gpr18_alphafold.pdb"


def ca_atoms(path):
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            index = int(line[22:26])
            out[index] = (line[17:20].strip(), np.array([float(line[i:i+8]) for i in (30, 38, 46)]))
    return out


paper = ca_atoms(PAPER)
af = ca_atoms(ALPHAFOLD)
shared = sorted(set(paper) & set(af))
same = [i for i in shared if paper[i][0] == af[i][0]]
different = [(i, paper[i][0], af[i][0]) for i in shared if paper[i][0] != af[i][0]]
core_ranges = ((23, 48), (56, 84), (91, 124), (135, 158), (178, 194), (230, 256), (266, 290))
core = [i for i in same if any(a <= i <= b for a, b in core_ranges)]


def fit(indices):
    moving = np.array([paper[i][1] for i in indices])
    target = np.array([af[i][1] for i in indices])
    x, y = moving - moving.mean(axis=0), target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    residual = x @ rotation - y
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))


report = (f"Published homology model CA residues: {len(paper)}; AlphaFold CA residues: {len(af)}.\n"
          f"Same-number matched CA residues: {len(same)} / {len(shared)}; mismatches: {different[:15]}.\n"
          f"All matched CA fit RMSD: {fit(same):.2f} Å.\n"
          f"Approximate helix-core matched residues: {len(core)}; fit RMSD: {fit(core):.2f} Å.\n"
          "These fits only check residue numbering and rough structural similarity; they do not validate membrane orientation or docking.\n")
(Path(__file__).resolve().parent / "receptor_audit.txt").write_text(report)
print(report)
