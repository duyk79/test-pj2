"""Tuần 8: chuyển SMILES thành đồ thị phân tử với đặc trưng đỉnh (nguyên tử) và cạnh (liên kết) cho GNN.

  python -m src.mol_graph        # tạo data/processed/mol_graphs.pkl (cần data/processed/drugs.csv từ build_dataset)
Mỗi đồ thị: dict(x=[n_atom, 33], edge_index=[2, n_edge], edge_attr=[n_edge, 7], frag_id=[n_atom] (mảnh BRICS)); thứ tự khớp cột idx của drugs.csv.
"""
import pickle
import numpy as np
import pandas as pd
from src.common import PROC_DIR

ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
HYBRID = ["SP", "SP2", "SP3"]
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]


def one_hot(v, choices):
    """One-hot với một ô cuối cho giá trị 'khác'."""
    return [float(v == c) for c in choices] + [float(v not in choices)]


def atom_features(a):
    f = []
    f += one_hot(a.GetSymbol(), ATOM_TYPES)                 # loại nguyên tử (10)
    f += one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5])         # số liên kết (7)
    f += one_hot(a.GetFormalCharge(), [-1, 0, 1])           # điện tích hình thức (4)
    f += one_hot(a.GetTotalNumHs(), [0, 1, 2, 3])           # số nguyên tử H gắn kèm (5)
    f += one_hot(str(a.GetHybridization()), HYBRID)         # kiểu lai hóa (4)
    f += [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() / 100.0]   # thơm, trong vòng, khối lượng (3)
    return f


def bond_features(b):
    f = one_hot(str(b.GetBondType()), BOND_TYPES)           # loại liên kết (5)
    f += [float(b.GetIsConjugated()), float(b.IsInRing())]  # liên hợp, trong vòng (2)
    return f


def brics_fragment_ids(mol):
    """Phân rã phân tử thành các mảnh bằng BRICS (cách CMCL-DDI dùng để tạo các 'pharmacophore subgraph').
    Trả về mảng độ dài n_atom: frag_id[i] = chỉ số mảnh chứa nguyên tử i."""
    from rdkit import Chem
    from rdkit.Chem import BRICS
    bond_idx = []
    for (i, j), _ in BRICS.FindBRICSBonds(mol):
        b = mol.GetBondBetweenAtoms(i, j)
        if b is not None:
            bond_idx.append(b.GetIdx())
    ids = np.zeros(mol.GetNumAtoms(), dtype=np.int64)
    if not bond_idx:
        return ids                                   # không có liên kết BRICS nào: cả phân tử là 1 mảnh
    frag_mol = Chem.FragmentOnBonds(mol, bond_idx, addDummies=False)   # giữ nguyên chỉ số nguyên tử
    for k, atoms in enumerate(Chem.GetMolFrags(frag_mol)):
        for a in atoms:
            ids[a] = k
    return ids


def mol_to_graph(mol, with_frags=False):
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, attr = [], [], []
    for b in mol.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_features(b)
        src += [i, j]; dst += [j, i]; attr += [f, f]        # đồ thị vô hướng: mỗi liên kết thành 2 cạnh có hướng
    n_bond_feat = 7
    g = {"x": x,
         "edge_index": np.array([src, dst], dtype=np.int64).reshape(2, -1),
         "edge_attr": np.array(attr, dtype=np.float32).reshape(-1, n_bond_feat)}
    if with_frags:
        g["frag_id"] = brics_fragment_ids(mol)       # mảnh BRICS của từng nguyên tử
    return g


def build_graph_cache():
    from rdkit import Chem
    drugs = pd.read_csv(PROC_DIR / "drugs.csv").sort_values("idx")
    graphs = [mol_to_graph(Chem.MolFromSmiles(s), with_frags=True) for s in drugs["smiles"]]
    with open(PROC_DIR / "mol_graphs.pkl", "wb") as f:
        pickle.dump(graphs, f)
    n = [g["x"].shape[0] for g in graphs]
    nf = [int(g["frag_id"].max()) + 1 for g in graphs]
    print(f"Số mảnh BRICS mỗi thuốc: trung vị {int(np.median(nf))}, lớn nhất {max(nf)}")
    print(f"Đã lưu {len(graphs)} đồ thị; số nguyên tử: trung vị {int(np.median(n))}, lớn nhất {max(n)}; "
          f"chiều đặc trưng đỉnh {graphs[0]['x'].shape[1]}, cạnh {graphs[0]['edge_attr'].shape[1]}")


if __name__ == "__main__":
    build_graph_cache()
