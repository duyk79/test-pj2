"""Tuần 7: bảng so sánh các hàm mất mát (CE, WCE, CB, Focal) của Siamese MLP.

  python -m src.loss_report
Đọc reports/baseline_results.csv + reports/per_class_SiameseMLP*_{random,cold}.csv + data/processed/pairs.csv
Ghi reports/W7_so_sanh_loss.md. Loại tương tác được chia theo số mẫu TRAIN: nhiều (>=1000), vừa (100-999), hiếm (<100).
"""
import pandas as pd
from src.common import REPORT_DIR, PROC_DIR

GROUPS = [("nhiều mẫu (>=1000)", 1000, 10**9), ("vừa (100-999)", 100, 1000), ("hiếm (<100)", 0, 100)]


def group_f1(per_class: pd.DataFrame, counts: pd.Series):
    out = []
    for _, lo, hi in GROUPS:
        ids = [str(c) for c in counts.index if lo <= counts[c] < hi]
        ids = [i for i in ids if i in per_class.index]
        out.append(per_class.loc[ids, "f1-score"].mean() if ids else float("nan"))
    return out


def main():
    res = pd.read_csv(REPORT_DIR / "baseline_results.csv")
    res = res[res.model.str.startswith("SiameseMLP") & res.split.isin(["random", "cold"])]
    pairs = pd.read_csv(PROC_DIR / "pairs.csv")
    n_classes = int(pairs.label.max()) + 1
    rows = []
    for _, r in res.iterrows():
        f = REPORT_DIR / f"per_class_{r.model}_{r.split}.csv"
        counts = pairs[pairs[f"split_{r.split}"] == "train"].label.value_counts().reindex(range(n_classes), fill_value=0)
        pc = pd.read_csv(f, index_col=0) if f.exists() else None
        if pc is not None:
            pc.index = pc.index.astype(str)          # read_csv đọc chỉ số lớp thành số nguyên
        g = group_f1(pc, counts) if pc is not None else [float("nan")] * 3
        rows.append({"Hàm mất mát": r.model.replace("SiameseMLP", "CE" if r.model == "SiameseMLP" else "").lstrip("-") or "CE",
                     "Cách chia": {"random": "Ngẫu nhiên", "cold": "Thuốc mới"}[r.split],
                     "Accuracy": r.accuracy, "Macro-F1": r.macro_f1, "Macro AUPR": r.macro_aupr,
                     "Val Macro-F1": r.get("best_val_macro_f1", float("nan")),
                     "F1 nhóm nhiều": g[0], "F1 nhóm vừa": g[1], "F1 nhóm hiếm": g[2]})
    df = pd.DataFrame(rows).sort_values(["Cách chia", "Hàm mất mát"])
    for c in df.columns[2:]:
        df[c] = df[c].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    n_by_group = {}
    for sp in ("random", "cold"):
        cnt = pairs[pairs[f"split_{sp}"] == "train"].label.value_counts().reindex(range(n_classes), fill_value=0)
        n_by_group[sp] = [int(((cnt >= lo) & (cnt < hi)).sum()) for _, lo, hi in GROUPS]
    note = "\n".join(f"- Chia {k}: số loại ở nhóm nhiều / vừa / hiếm = {v[0]} / {v[1]} / {v[2]}" for k, v in n_by_group.items())
    md = ("# So sánh hàm mất mát (Siamese MLP)\n\n" + df.to_markdown(index=False, disable_numparse=True) +
          "\n\nChọn tham số theo cột Val Macro-F1 (validation), không chọn theo kết quả test.\n\n" + note + "\n")
    (REPORT_DIR / "W7_so_sanh_loss.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
