"""Tuần 4: trích xuất đặc trưng phân tử từ SMILES bằng RDKit."""
import numpy as np


def _rdkit():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import MACCSkeys, Descriptors, rdMolDescriptors, rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        return Chem, MACCSkeys, Descriptors, rdMolDescriptors, rdFingerprintGenerator
    except ImportError as e:
        raise ImportError("Cần cài RDKit: pip install rdkit") from e


def make_rdkit_featurizer(nbits=2048, radius=2):
    """Trả về hàm smiles -> dict(morgan, maccs, desc) hoặc None nếu SMILES lỗi."""
    Chem, MACCSkeys, Descriptors, rdMD, rdFPG = _rdkit()
    gen = rdFPG.GetMorganGenerator(radius=radius, fpSize=nbits)

    def featurize(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return None
        morgan = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        maccs = np.zeros(167, dtype=np.uint8)
        for b in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            maccs[b] = 1
        desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), rdMD.CalcTPSA(mol),
                         rdMD.CalcNumHBD(mol), rdMD.CalcNumHBA(mol), rdMD.CalcNumRotatableBonds(mol),
                         rdMD.CalcNumRings(mol), mol.GetNumHeavyAtoms()], dtype=np.float32)
        return {"morgan": morgan, "maccs": maccs, "desc": desc}
    return featurize


def featurize_drugs(smiles_list, featurizer):
    """Trả về (features dict name->array[n_ok,d], ok_mask)."""
    rows, ok = [], []
    for s in smiles_list:
        f = featurizer(s)
        ok.append(f is not None)
        if f is not None:
            rows.append(f)
    feats = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
    return feats, np.array(ok)
