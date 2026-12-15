"""Bảng tinh chỉnh GNN: gom các lần chạy có --tag, chọn cấu hình tốt nhất theo Val Macro-F1 (riêng từng cách chia).

  python -m src.tune_report
Đọc reports/baseline_results.csv (các dòng model bắt đầu bằng GNN và có dấu @), ghi reports/W8_bang_tinh_chinh_gnn.md
"""
import pandas as pd
from src.common import REPORT_DIR


def build_table(res: pd.DataFrame, prefix: str = "GNN") -> pd.DataFrame:
    df = res[res.model.str.startswith(prefix) & res.model.str.contains("@") & res.split.isin(["random", "cold"])].copy()
    df["Cấu hình"] = df.model.str.split("@").str[1]
    df["Mô hình"] = df.model.str.split("@").str[0]
    df["Cách chia"] = df.split.map({"random": "Ngẫu nhiên", "cold": "Thuốc mới"})
    df["Chọn"] = ""
    for _, g in df.groupby(["split", "Mô hình"]):          # chọn riêng cho từng cách chia và từng loại mô hình (GNN, GNN+FP)
        df.loc[g.best_val_macro_f1.idxmax(), "Chọn"] = "<- chọn theo Val Macro-F1"
    df = df.sort_values(["split", "Mô hình", "best_val_macro_f1"], ascending=[True, True, False])
    out = df[["Mô hình", "Cách chia", "Cấu hình", "best_val_macro_f1", "accuracy", "macro_f1", "macro_aupr", "seconds", "Chọn"]].copy()
    out.columns = ["Mô hình", "Cách chia", "Cấu hình", "Val Macro-F1", "Accuracy (test)", "Macro-F1 (test)", "Macro AUPR (test)", "Giây", "Chọn"]
    for c in ["Val Macro-F1", "Accuracy (test)", "Macro-F1 (test)", "Macro AUPR (test)"]:
        out[c] = out[c].map(lambda v: f"{v:.3f}")
    out["Giây"] = out["Giây"].round(0).astype(int)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="GNN", help="GNN hoặc SiameseMLP: lấy các dòng có tên mô hình bắt đầu bằng chuỗi này và có đuôi @cấu_hình")
    a = ap.parse_args()
    res = pd.read_csv(REPORT_DIR / "baseline_results.csv")
    t = build_table(res, a.prefix)
    md = (f"# Tinh chỉnh {a.prefix}\n\n" + t.to_markdown(index=False, disable_numparse=True) +
          "\n\nCấu hình được chọn theo Val Macro-F1 trong từng cách chia; các cột test chỉ để báo cáo, không dùng để chọn.\n")
    fname = "W8_bang_tinh_chinh_gnn.md" if a.prefix == "GNN" else f"W8_bang_tinh_chinh_{a.prefix.lower()}.md"
    (REPORT_DIR / fname).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
