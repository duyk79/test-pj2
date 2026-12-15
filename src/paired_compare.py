"""So sánh cặp theo từng fold giữa hai mô hình trong cross-validation (cùng fold, cùng tập test).

  python -m src.paired_compare --a GNN+FP --b SiameseMLP
Đọc reports/cv_results.csv. Tên mô hình: ghi đủ (SiameseMLP@H512D0.5) hoặc chỉ phần trước dấu @ (GNN+FP) khi mỗi cách chia dùng một cấu hình khác nhau, ghi reports/cv_so_sanh_cap.md.
Chỉ báo cáo hiệu (A trừ B) trung bình, độ lệch chuẩn của hiệu và số fold A cao hơn B; không tính p-value vì các tập test
của các fold có chồng lấn nên không độc lập.
"""
import argparse
import pandas as pd
from src.common import REPORT_DIR

METRICS = ["accuracy", "macro_f1", "macro_aupr"]


def _select(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Khớp đúng tên mô hình nếu có (ví dụ SiameseMLP hoặc SiameseMLP@H512D0.5); nếu không thì khớp theo phần trước dấu @."""
    exact = df[df.model == name]
    return exact if len(exact) else df[df.base == name]


def paired_table(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    df = df.copy()
    parts = df["split"].str.extract(r"^(?P<mode>[a-z]+)_cv(?P<fold>\d+)$")
    df["mode"], df["fold"] = parts["mode"], parts["fold"]
    df["base"] = df["model"].str.split("@").str[0]
    rows = []
    for mode, label in (("random", "Ngẫu nhiên"), ("cold", "Thuốc mới")):
        A = _select(df, a)
        A = A[A["mode"] == mode].set_index("fold")
        B = _select(df, b)
        B = B[B["mode"] == mode].set_index("fold")
        if A.index.has_duplicates or B.index.has_duplicates:
            raise ValueError(f"Tên mô hình mơ hồ (trùng fold). Hãy ghi đủ tên có @, ví dụ SiameseMLP@H512D0.5. "
                             f"Đang có: {sorted(set(A.model) | set(B.model))}")
        common = A.index.intersection(B.index)
        if len(common) == 0:
            continue
        for m in METRICS:
            d = A.loc[common, m] - B.loc[common, m]
            rows.append({"Cách chia": label, "Chỉ số": m, "Số fold": len(common),
                         f"{a} trừ {b} (trung bình)": f"{d.mean():+.4f}",
                         "Độ lệch chuẩn của hiệu": f"{d.std(ddof=1):.4f}" if len(d) > 1 else "-",
                         f"Số fold {a} cao hơn": int((d > 0).sum())})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    args = p.parse_args()
    df = pd.read_csv(REPORT_DIR / "cv_results.csv")
    t = paired_table(df, args.a, args.b)
    md = f"# So sánh cặp theo fold: {args.a} so với {args.b}\n\n" + t.to_markdown(index=False, disable_numparse=True) + "\n"
    (REPORT_DIR / "cv_so_sanh_cap.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
