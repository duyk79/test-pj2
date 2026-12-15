"""Gom kết quả cross-validation thành bảng trung bình ± độ lệch chuẩn.

  python -m src.cv_summary
Đọc reports/cv_results.csv, ghi reports/cv_bang_tong_hop.md và reports/cv_tong_hop.csv
"""
import pandas as pd
from src.common import REPORT_DIR

METRICS = ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_aupr"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    parts = df["split"].str.extract(r"^(?P<mode>[a-z]+)_cv(?P<fold>\d+)$")
    df["mode"], df["fold"] = parts["mode"], parts["fold"]
    df = df.dropna(subset=["mode"])
    g = df.groupby(["model", "mode", "features"])
    out = g[METRICS].mean().add_suffix("_mean")
    out = out.join(g[METRICS].std(ddof=1).add_suffix("_std"))
    out["n_folds"] = g["fold"].nunique()
    out["seconds_total"] = g["seconds"].sum()
    return out.reset_index()


def main():
    df = pd.read_csv(REPORT_DIR / "cv_results.csv")
    s = summarize(df)
    s.to_csv(REPORT_DIR / "cv_tong_hop.csv", index=False)
    show = s[["model", "mode", "n_folds"]].copy()
    show["mode"] = show["mode"].map({"random": "Ngẫu nhiên", "cold": "Thuốc mới"}).fillna(show["mode"])
    for m in METRICS:
        show[m] = [f"{a:.3f} ± {b:.3f}" if pd.notna(b) else f"{a:.3f}" for a, b in zip(s[m + "_mean"], s[m + "_std"])]
    show["thoi_gian_tong(phut)"] = (s["seconds_total"] / 60).round(1)
    show = show.sort_values(["mode", "model"])
    md = ("# Kết quả cross-validation (trung bình ± độ lệch chuẩn giữa các fold)\n\n"
          + show.to_markdown(index=False) + "\n")
    (REPORT_DIR / "cv_bang_tong_hop.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
