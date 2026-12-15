"""Tuần 2 - Tải bộ DrugBank DDI qua Therapeutics Data Commons (TDC).

Chạy đầy đủ:        python -m src.download_data
Chỉ tải bảng nhãn:  python -m src.download_data --labels-only

"""
import argparse
import json
from pathlib import Path
from src.common import RAW_CSV, LABEL_MAP_JSON, ensure_dirs


def _label_map_from_tab():
    """Phương án dự phòng: file drugbank.tab của TDC có sẵn cột 'Map' (mô tả) đi kèm cột 'Y' (mã nhãn)."""
    import pandas as pd
    from src.common import ROOT
    candidates = [RAW_CSV.parent / "drugbank.tab", ROOT / "data" / "drugbank.tab", Path.cwd() / "data" / "drugbank.tab"]
    f = next((c for c in candidates if c.exists()), None)
    if f is None:
        raise FileNotFoundError("Không thấy drugbank.tab ở: " + ", ".join(str(c) for c in candidates))
    df = pd.read_csv(f, sep="\t")
    if "Map" not in df.columns or "Y" not in df.columns:
        raise ValueError(f"{f} không có cột Y/Map. Các cột hiện có: {list(df.columns)}")
    m = df[["Y", "Map"]].dropna().drop_duplicates("Y")
    print(f"Đọc bảng nhãn từ cột Map của {f}")
    return {str(int(float(y))): str(v) for y, v in zip(m["Y"], m["Map"])}


def download_label_map():
    """Bảng nhãn: mã số -> câu mô tả loại tương tác (dạng '#Drug1 may increase ... of #Drug2').
    Thử hàm tdc.utils.get_label_map (chỉ đúng thư mục chứa dữ liệu); lỗi thì đọc thẳng cột Map."""
    try:
        from tdc.utils import get_label_map
        raw = dict(get_label_map(name="DrugBank", task="DDI", path=str(RAW_CSV.parent)))
        lm = {str(int(float(k))): str(v) for k, v in raw.items()}
    except Exception as e:  # noqa
        print("get_label_map lỗi:", repr(e), "\n-> thử đọc cột Map trong drugbank.tab")
        lm = _label_map_from_tab()
    LABEL_MAP_JSON.write_text(json.dumps(lm, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã lưu bảng nhãn ({len(lm)} loại) -> {LABEL_MAP_JSON}")
    for k in list(lm)[:3]:
        print(f"  nhãn {k}: {lm[k]}")
    return lm


def download_pairs():
    from tdc.multi_pred import DDI
    data = DDI(name="DrugBank", path=str(RAW_CSV.parent))
    df = data.get_data().rename(columns={
        "Drug1_ID": "drug1_id", "Drug1": "drug1_smiles",
        "Drug2_ID": "drug2_id", "Drug2": "drug2_smiles", "Y": "label"})
    df = df[["drug1_id", "drug1_smiles", "drug2_id", "drug2_smiles", "label"]]
    df.to_csv(RAW_CSV, index=False)
    print(f"Đã lưu {len(df):,} dòng -> {RAW_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-only", action="store_true", help="chỉ tải label_map.json")
    args = ap.parse_args()
    ensure_dirs()
    if not args.labels_only:
        download_pairs()
    download_label_map()   # nếu lỗi, in đầy đủ traceback để biết nguyên nhân


if __name__ == "__main__":
    main()
