"""Tuần 6: gom kết quả baseline thành bảng Markdown."""
import pandas as pd
from src.common import REPORT_DIR


def main():
    df = pd.read_csv(REPORT_DIR / "baseline_results.csv")
    cols = ["model", "split", "features", "accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_aupr", "n_train", "seconds"]
    df = df[cols].sort_values(["split", "model"])
    for c in cols[3:8]:
        df[c] = df[c].round(4)
    md = "# Bảng đối chuẩn hiệu năng baseline\n\n" + df.to_markdown(index=False) + "\n"
    (REPORT_DIR / "W6_bang_doi_chuan.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
