"""Đọc dữ liệu đã xử lý và dựng ma trận đặc trưng cho cặp thuốc."""
import numpy as np
import pandas as pd
from src.common import PROC_DIR


def load_processed(proc_dir=PROC_DIR):
    pairs = pd.read_csv(proc_dir / "pairs.csv")
    z = np.load(proc_dir / "drug_features.npz")
    return pairs, {k: z[k] for k in z.files}


def drug_matrix(feats, names=("morgan", "maccs"), dtype=np.uint8):
    """Ghép các loại đặc trưng của mỗi thuốc -> (n_drugs, d). 'desc' được z-score."""
    parts = []
    for n in names:
        a = feats[n].astype(np.float32)
        if n == "desc":
            a = (a - a.mean(0)) / (a.std(0) + 1e-6)
        parts.append(a)
    D = np.hstack(parts)
    return D.astype(dtype) if all(n != "desc" for n in names) else D.astype(np.float32)


def pair_matrix(D, d1, d2):
    """Có thứ tự: [f(A), f(B)] - giữ thông tin hướng vì nhãn DrugBank phụ thuộc vai trò A/B."""
    return np.hstack([D[np.asarray(d1)], D[np.asarray(d2)]])


def get_split(pairs, split_col):
    return {s: pairs[pairs[split_col] == s] for s in ("train", "val", "test")}
