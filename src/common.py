"""Đường dẫn và hàm đọc dữ liệu dùng chung cho toàn dự án."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "drugbank_ddi.csv"
LABEL_MAP_JSON = ROOT / "data" / "raw" / "label_map.json"
PROC_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
REQUIRED_COLS = ["drug1_id", "drug1_smiles", "drug2_id", "drug2_smiles", "label"]


def ensure_dirs():
    for d in (RAW_CSV.parent, PROC_DIR, REPORT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Đọc CSV thô (5 cột chuẩn hóa: drug1_id, drug1_smiles, drug2_id, drug2_smiles, label)."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV thiếu cột: {missing}. Chạy `python -m src.download_data` trước.")
    return df


def make_pair_key(id1, id2) -> pd.Series:
    """Khóa cặp KHÔNG phân biệt thứ tự: (A,B) và (B,A) cho cùng một khóa."""
    a = pd.Series(id1).astype(str).values
    b = pd.Series(id2).astype(str).values
    lo = np.where(a <= b, a, b)
    hi = np.where(a <= b, b, a)
    return pd.Series(np.char.add(np.char.add(lo.astype(str), "||"), hi.astype(str)))
