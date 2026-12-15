"""Bảng ablation của mô hình giai đoạn 3 (FRAG...): xếp theo Val Macro-F1 và đặt cạnh các mô hình tham chiếu.

  python -m src.ablation_report
Đọc reports/baseline_results.csv, ghi reports/W9_bang_ablation.md. Cấu hình tốt nhất của nhóm FRAG được chọn theo Val Macro-F1
trong từng cách chia; các cột test chỉ để báo cáo.
"""
import pandas as pd
from src.common import REPORT_DIR

REFS = ["GNN+FP@L3H64", "GNN+FP@L4H128", "SiameseMLP@H512D0.5"]


def build_table(res: pd.DataFrame) -> pd.DataFrame:
    frag = res.model.str.startswith("FRAG") & res.model.str.contains("@")   # bỏ các lần chạy thử không có --tag (đo thời gian, kiểm tra mã)
    df = res[res.split.isin(["random", "cold"]) & (frag | res.model.isin(REFS))].copy()
    df["Nhóm"] = df.model.str.startswith("FRAG").map({True: "mô hình giai đoạn 3", False: "tham chiếu"})
    df["Mô hình"] = df.model.str.split("@").str[0]
    df["Cấu hình"] = df.model.str.split("@").str[1].fillna("")
    df["Cách chia"] = df.split.map({"random": "Ngẫu nhiên", "cold": "Thuốc mới"})
    df["Chọn"] = ""
    for _, g in df[df.Nhóm == "mô hình giai đoạn 3"].groupby("split"):
        df.loc[g.best_val_macro_f1.idxmax(), "Chọn"] = "<- chọn theo Val Macro-F1"
    df = df.sort_values(["split", "Nhóm", "best_val_macro_f1"], ascending=[True, False, False])
    out = df[["Cách chia", "Nhóm", "Mô hình", "Cấu hình", "best_val_macro_f1", "accuracy", "macro_f1", "macro_aupr", "seconds", "Chọn"]].copy()
    out.columns = ["Cách chia", "Nhóm", "Mô hình", "Cấu hình", "Val Macro-F1", "Accuracy (test)", "Macro-F1 (test)", "Macro AUPR (test)", "Giây", "Chọn"]
    for c in ["Val Macro-F1", "Accuracy (test)", "Macro-F1 (test)", "Macro AUPR (test)"]:
        out[c] = out[c].map(lambda v: f"{v:.3f}")
    out["Giây"] = out["Giây"].round(0).astype(int)
    return out


def main():
    res = pd.read_csv(REPORT_DIR / "baseline_results.csv")
    t = build_table(res)
    md = ("# Ablation mô hình giai đoạn 3\n\n" + t.to_markdown(index=False, disable_numparse=True) +
          "\n\nFRAG = mã hóa theo mảnh BRICS + self-attention; X = thêm cross-attention giữa mảnh của hai thuốc; +FP = nối fingerprint; "
          "+CL = thêm hàm mất mát tương phản. Cấu hình D0.2 / D0.5 là dropout.\n")
    (REPORT_DIR / "W9_bang_ablation.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
