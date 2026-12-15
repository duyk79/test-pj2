"""Tuần 2: Báo cáo cấu trúc dữ liệu (Markdown) từ CSV thô.  python -m src.data_report"""
import json
import numpy as np
from src.common import load_raw, make_pair_key, REPORT_DIR, LABEL_MAP_JSON, ensure_dirs


def main():
    ensure_dirs()
    df = load_raw()
    ids = np.unique(np.concatenate([df.drug1_id.astype(str), df.drug2_id.astype(str)]))
    D, N, K = len(ids), len(df), df.label.nunique()
    key = make_pair_key(df.drug1_id, df.drug2_id)
    uniq_unordered = key.nunique()
    density = uniq_unordered / (D * (D - 1) / 2)
    vc = df.label.value_counts()
    lm = {}
    if LABEL_MAP_JSON.exists():
        lm = json.loads(LABEL_MAP_JSON.read_text(encoding="utf-8"))

    L = []
    L += ["# Báo cáo cấu trúc dữ liệu (Tuần 2)\n",
          "## 1. Nguồn dữ liệu\n",
          "- Bộ **DrugBank DDI** (Ryu et al., PNAS 2018 - DeepDDI), tải qua Therapeutics Data Commons (`tdc.multi_pred.DDI`).",
          "- Bài toán: phân loại **loại tương tác** của một cặp thuốc cho trước (đa lớp).\n",
          "## 2. Cấu trúc bảng\n",
          "| Cột | Kiểu | Ý nghĩa | Thiếu |", "|---|---|---|---|"]
    meaning = {"drug1_id": "Mã thuốc A (DrugBank ID)", "drug1_smiles": "SMILES thuốc A", "drug2_id": "Mã thuốc B",
               "drug2_smiles": "SMILES thuốc B", "label": "Mã loại tương tác"}
    for c in meaning:
        L.append(f"| {c} | {df[c].dtype} | {meaning[c]} | {int(df[c].isna().sum())} |")
    L += ["", "## 3. Thống kê tổng quan\n",
          f"- Số dòng (cặp có hướng): **{N:,}**",
          f"- Số thuốc khác nhau: **{D:,}**",
          f"- Số cặp không phân biệt thứ tự: **{uniq_unordered:,}**",
          f"- Số loại tương tác (nhãn): **{K}**",
          f"- Mật độ mạng DDI: **{density:.2%}** số cặp khả dĩ",
          f"- Lớp lớn nhất: nhãn {vc.index[0]} ({vc.iloc[0]:,} mẫu); lớp nhỏ nhất: nhãn {vc.index[-1]} ({vc.iloc[-1]:,} mẫu); "
          f"tỷ lệ mất cân bằng ≈ **{vc.iloc[0] / vc.iloc[-1]:.0f}:1**\n",
          "## 4. Mẫu dữ liệu\n", df.head(5).to_markdown(index=False), "",
          "## 5. Mô tả một số loại tương tác (10 lớp đông nhất)\n",
          "| Nhãn | Số mẫu | Mô tả |", "|---|---|---|"]
    for lab in vc.index[:10]:
        L.append(f"| {lab} | {vc[lab]:,} | {lm.get(str(lab), '(chưa có mô tả)')} |")
    if not lm:
        L.append("\n> Chưa có `data/raw/label_map.json`. Chạy `python -m src.download_data --labels-only` rồi chạy lại báo cáo này.")
    L += ["", "## 6. Nhận xét ban đầu (tự điền sau khi đọc số liệu)\n",
          "- Dữ liệu có hướng hay không? (xem EDA tuần 3: số cặp có cả hai chiều A→B và B→A)",
          "- Mọi cặp đều có nhãn dương => không có mẫu âm tự nhiên (liên quan Negative Sampling, tuần 4).",
          "- Mất cân bằng nhãn nặng => cần Macro-F1, Weighted CE (tuần 7).",
          "",
          "## Phụ lục: toàn bộ các loại tương tác\n",
          "Trong mô tả, `#Drug1` là thuốc A (cột drug1) và `#Drug2` là thuốc B (cột drug2): "
          "đổi chỗ hai thuốc thì ý nghĩa thay đổi, nên thứ tự cặp thuốc có ý nghĩa.\n",
          "| Nhãn | Số mẫu | Mô tả |", "|---|---|---|"]
    for lab in sorted(vc.index):
        L.append(f"| {lab} | {vc[lab]:,} | {lm.get(str(lab), '')} |")
    out = REPORT_DIR / "W2_bao_cao_cau_truc_du_lieu.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("Đã ghi", out)


if __name__ == "__main__":
    main()
