"""Audit compound 51a against the published GPR18-51 model.

No pose is generated if the heavy-atom graphs differ.
"""

from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE_51 = ROOT / "分子对接和分子动力学" / "51.mol2"
SOURCE_51A = ROOT / "分子对接和分子动力学" / "Autodock" / "51a.sdf"
PAPER_PDB = ROOT / "分子对接和分子动力学" / "GPR18_51_MD" / "03_complex" / "paper_reference" / "jm3c02423_si_002.pdb"


def mol2_graph(path):
    section = ""
    atoms, edges = {}, set()
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line[9:]
            continue
        fields = line.split()
        if section == "ATOM" and len(fields) >= 6:
            atoms[int(fields[0])] = fields[5].split(".")[0].capitalize()
        elif section == "BOND" and len(fields) >= 4:
            edges.add(frozenset((int(fields[1]), int(fields[2]))))
    return atoms, edges


def sdf_graph(path):
    lines = path.read_text(errors="replace").splitlines()
    n_atoms = int(lines[3][:3])
    n_bonds = int(lines[3][3:6])
    atoms = {i + 1: lines[4 + i][31:34].strip().capitalize() for i in range(n_atoms)}
    edges = set()
    for line in lines[4 + n_atoms:4 + n_atoms + n_bonds]:
        edges.add(frozenset((int(line[:3]), int(line[3:6]))))
    return atoms, edges


def pdb_graph(path):
    lines = path.read_text(errors="replace").splitlines()
    atoms, edges = {}, set()
    for line in lines:
        if line.startswith("HETATM") and line[17:20] in {"UNK", "UNN"}:
            serial = int(line[6:11])
            atoms[serial] = line[76:78].strip().capitalize()
        elif line.startswith("CONECT"):
            fields = [int(line[i:i + 5]) for i in range(6, len(line), 5) if line[i:i + 5].strip()]
            if fields:
                edges.update(frozenset((fields[0], j)) for j in fields[1:])
    heavy = {i: e for i, e in atoms.items() if e != "H"}
    heavy_edges = {e for e in edges if e <= heavy.keys()}
    return heavy, heavy_edges, lines


def graph_map(a_atoms, a_edges, b_atoms, b_edges):
    if len(a_atoms) != len(b_atoms) or len(a_edges) != len(b_edges):
        raise ValueError("Graph size differs")
    a_adj = {i: set() for i in a_atoms}
    b_adj = {i: set() for i in b_atoms}
    for i, j in map(tuple, a_edges):
        a_adj[i].add(j)
        a_adj[j].add(i)
    for i, j in map(tuple, b_edges):
        b_adj[i].add(j)
        b_adj[j].add(i)

    def sig(i, atoms, adj):
        return atoms[i], len(adj[i]), tuple(sorted(Counter(atoms[j] for j in adj[i]).items()))

    candidates = {i: [j for j in b_atoms if sig(i, a_atoms, a_adj) == sig(j, b_atoms, b_adj)] for i in a_atoms}
    mapping, used = {}, set()

    def search():
        if len(mapping) == len(a_atoms):
            return True
        i = min((i for i in a_atoms if i not in mapping), key=lambda i: sum(j not in used for j in candidates[i]))
        for j in candidates[i]:
            if j in used or any((k in a_adj[i]) != (mapping[k] in b_adj[j]) for k in mapping):
                continue
            mapping[i] = j
            used.add(j)
            if search():
                return True
            used.remove(j)
            del mapping[i]
        return False

    if not search():
        a_sig = Counter(sig(i, a_atoms, a_adj) for i in a_atoms)
        b_sig = Counter(sig(i, b_atoms, b_adj) for i in b_atoms)
        raise ValueError(f"Heavy-atom graphs are not isomorphic; unmatched source signatures: {a_sig - b_sig}; unmatched target signatures: {b_sig - a_sig}")
    return mapping


parent, parent_edges = mol2_graph(SOURCE_51)
analog, analog_edges = sdf_graph(SOURCE_51A)
paper, paper_edges, _ = pdb_graph(PAPER_PDB)
analog_3d, analog_3d_edges, _ = pdb_graph(ROOT / "分子对接和分子动力学" / "Autodock" / "51a.pdb")
assert Counter(parent.values()) == Counter(paper.values()), "Published PDB ligand composition does not match compound 51"
assert Counter(analog.values()) == Counter(analog_3d.values()), "51a SDF and 3D PDB compositions differ"
graph_map(parent, parent_edges, paper, paper_edges)
graph_map(analog, analog_edges, analog_3d, analog_3d_edges)
normalized = {i: ("Cl" if e == "F" else e) for i, e in analog.items()}
try:
    graph_map(parent, parent_edges, normalized, analog_edges)
except ValueError as exc:
    relationship = "different heavy-atom connectivity; do not mutate the published 51 pose into 51a"
    details = str(exc)
else:
    relationship = "same heavy-atom connectivity after Cl-to-F element normalization"
    details = ""

report = (f"Compound 51 source: {dict(sorted(Counter(parent.values()).items()))}\n"
          f"Published PDB: {dict(sorted(Counter(paper.values()).items()))}; graph matches source\n"
          f"51a SDF / 3D PDB: {dict(sorted(Counter(analog.values()).items()))}; graphs match\n"
          f"51a vs 51: {relationship}\n{details}\n")
(OUT / "structure_audit.txt").write_text(report)
print(report)
