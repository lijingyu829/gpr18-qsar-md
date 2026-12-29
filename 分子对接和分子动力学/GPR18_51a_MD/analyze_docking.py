"""Summarize the three top-ranked exploratory GPR18-51a docking poses."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DOCK = ROOT / "01_docking"


def read_pose(path):
    atoms = []
    inside = False
    for line in path.read_text().splitlines():
        if line.startswith("MODEL"):
            if inside:
                break
            inside = True
        elif line.startswith("ENDMDL") and inside:
            break
        elif inside and line.startswith(("ATOM", "HETATM")):
            typ = line.split()[-1].upper()
            if typ not in {"H", "HD"}:
                atoms.append((line[12:16].strip(), tuple(float(line[i:i+8]) for i in (30, 38, 46))))
    return [a for a, _ in atoms], np.array([xyz for _, xyz in atoms])


protein = []
for line in (DOCK / "GPR18_paper_homology_receptor.pdb").read_text().splitlines():
    if line.startswith("ATOM") and line[76:78].strip().upper() not in {"H", "D"}:
        protein.append(((line[17:20].strip(), line[22:26].strip()),
                        tuple(float(line[i:i+8]) for i in (30, 38, 46))))
protein_xyz = np.array([xyz for _, xyz in protein])

poses = {}
lines = ["# GPR18–51a 三次探索性对接复核", "", "受体：化合物 51 原论文公开的 GPR18 同源模型；配体：本项目 51a 中性 SDF，RDKit 三维优化。", "Vina 分数用于筛选候选姿势，不是结合自由能。接触定义为配体与蛋白重原子最近距离小于 4.5 Å。", ""]
for seed in (10001, 10002, 10003):
    path = DOCK / f"51a_seed_{seed}.pdbqt"
    names, xyz = read_pose(path)
    if len(xyz) != 33:
        raise ValueError(f"Seed {seed} has {len(xyz)} heavy atoms, expected 33")
    poses[seed] = (names, xyz)
    score_line = next(line for line in path.read_text().splitlines() if line.startswith("REMARK VINA RESULT"))
    score = float(score_line.split()[3])
    dist = np.linalg.norm(protein_xyz[:, None, :] - xyz[None, :, :], axis=2).min(axis=1)
    residues = {}
    for (residue, _), distance in zip(protein, dist):
        residues[residue] = min(residues.get(residue, float("inf")), distance)
    contacts = [f"{res}{num} ({distance:.1f} Å)" for (res, num), distance in sorted(residues.items(), key=lambda item: item[1]) if distance < 4.5]
    lines += [f"## Seed {seed}", "", f"最佳姿势 Vina 分数：{score:.3f} kcal/mol；最近蛋白–配体重原子距离：{min(dist):.2f} Å。", "", "近邻残基：" + "、".join(contacts[:20]), ""]

lines += ["## 三次最佳姿势的差异", ""]
for i, j in ((10001, 10002), (10001, 10003), (10002, 10003)):
    names_i, xyz_i = poses[i]
    names_j, xyz_j = poses[j]
    if names_i != names_j:
        raise ValueError("Docked ligand atom order differs across seeds")
    rmsd = float(np.sqrt(np.mean(np.sum((xyz_i - xyz_j) ** 2, axis=1))))
    lines.append(f"{i} 与 {j}：同一受体坐标系中的配体重原子 RMSD = {rmsd:.2f} Å。")
lines += ["", "**解释限制：**即使最佳分数接近，也需核查姿势聚类、受体序列与膜取向、配体质子化/互变异构和力场参数；尚未完成 GPR18–51a 分子动力学。", ""]
report = ROOT / "对接初筛复核.md"
report.write_text("\n".join(lines))
print(report.read_text())
