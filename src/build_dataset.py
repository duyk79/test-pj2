"""Tuần 4: Data pipeline - mã hóa nhãn, trích đặc trưng thuốc, chia tập, lưu ra data/processed.

Chạy:  python -m src.build_dataset            (cần RDKit)
Đầu ra: data/processed/pairs.csv, drug_features.npz, drugs.csv, classes.json
"""
import json
import numpy as np
import pandas as pd
from src.common import load_raw, make_pair_key, ensure_dirs, PROC_DIR
from src.features import featurize_drugs, make_rdkit_featurizer
from src.splits import random_split, cold_drug_split


def build_dataset(featurizer, seed=42, proc_dir=PROC_DIR, raw=None):
    ensure_dirs()
    raw = load_raw() if raw is None else raw
    raw = raw.dropna(subset=["drug1_id", "drug2_id", "label"]).copy()
    raw["drug1_id"], raw["drug2_id"] = raw["drug1_id"].astype(str), raw["drug2_id"].astype(str)

    # bảng thuốc duy nhất (id -> SMILES)
    drugs = pd.concat([raw[["drug1_id", "drug1_smiles"]].set_axis(["drug_id", "smiles"], axis=1),
                       raw[["drug2_id", "drug2_smiles"]].set_axis(["drug_id", "smiles"], axis=1)])
    drugs = drugs.dropna(subset=["smiles"]).drop_duplicates("drug_id").reset_index(drop=True)

    feats, ok = featurize_drugs(drugs["smiles"].tolist(), featurizer)
    bad = drugs.loc[~ok, "drug_id"].tolist()
    drugs = drugs[ok].reset_index(drop=True)
    drugs["idx"] = np.arange(len(drugs))
    id2idx = dict(zip(drugs.drug_id, drugs.idx))
    print(f"Thuốc hợp lệ: {len(drugs)} | SMILES lỗi/thiếu bị loại: {len(bad)}")

    pairs = pd.DataFrame({"d1_idx": raw.drug1_id.map(id2idx), "d2_idx": raw.drug2_id.map(id2idx),
                          "label_raw": raw.label.values})
    pairs["pair_key"] = make_pair_key(raw.drug1_id, raw.drug2_id).values
    pairs = pairs.dropna(subset=["d1_idx", "d2_idx"]).astype({"d1_idx": int, "d2_idx": int}).reset_index(drop=True)
    pairs = pairs.drop_duplicates(["d1_idx", "d2_idx", "label_raw"]).reset_index(drop=True)

    classes = sorted(pairs.label_raw.unique().tolist())
    pairs["label"] = pairs.label_raw.map({c: i for i, c in enumerate(classes)})
    pairs["split_random"] = random_split(pairs, seed=seed).values
    pairs["split_cold"] = cold_drug_split(pairs, seed=seed).values

    proc_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(proc_dir / "pairs.csv", index=False)
    drugs.to_csv(proc_dir / "drugs.csv", index=False)
    np.savez_compressed(proc_dir / "drug_features.npz", **feats)
    (proc_dir / "classes.json").write_text(json.dumps({"classes_raw": classes, "invalid_drugs": bad}))
    for col in ("split_random", "split_cold"):
        print(col, pairs[col].value_counts().to_dict())
    return pairs, drugs, feats


if __name__ == "__main__":
    build_dataset(make_rdkit_featurizer(nbits=2048, radius=2))
