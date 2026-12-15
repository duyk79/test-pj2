"""Các chiến lược chia tập train/val/test cho bài toán DDI.

- random_split: chia ngẫu nhiên, phân tầng theo nhãn, GOM (A,B) và (B,A) vào cùng một tập
  để tránh rò rỉ dữ liệu giữa train và test.
- cold_drug_split: kịch bản "thuốc mới": thuốc ở val/test không xuất hiện trong train.
"""
import numpy as np
import pandas as pd


def random_split(df, seed=42, val_frac=0.1, test_frac=0.2, group_unordered=True) -> pd.Series:
    """df cần có cột 'label' và 'pair_key'. Trả về Series 'train'/'val'/'test'."""
    rng = np.random.default_rng(seed)
    gk = df["pair_key"].astype(str) if group_unordered else pd.Series(df.index.astype(str), index=df.index)
    g = pd.DataFrame({"gk": gk.values, "label": df["label"].values}).drop_duplicates("gk")
    assign = {}
    for _, sub in g.groupby("label"):
        keys = sub["gk"].to_numpy(dtype=object).copy()
        rng.shuffle(keys)
        n = len(keys)
        if n >= 3:  # lớp rất hiếm (<3) -> cho hết vào train
            n_test = max(1, int(round(n * test_frac)))
            n_val = max(1, int(round(n * val_frac)))
            while n_test + n_val > n - 1:
                if n_test >= n_val and n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
        else:
            n_test = n_val = 0
        for k in keys[:n_test]:
            assign[k] = "test"
        for k in keys[n_test:n_test + n_val]:
            assign[k] = "val"
        for k in keys[n_test + n_val:]:
            assign[k] = "train"
    return pd.Series(gk.map(assign).values, index=df.index, name="split")


def cold_drug_split(df, seed=42, test_drug_frac=0.15, val_drug_frac=0.10) -> pd.Series:
    """df cần cột d1_idx, d2_idx. Cặp chứa >=1 thuốc 'test' -> test; còn lại chứa thuốc 'val' -> val;
    phần còn lại -> train (train không chứa thuốc nào của val/test)."""
    rng = np.random.default_rng(seed)
    drugs = np.unique(np.concatenate([df["d1_idx"].values, df["d2_idx"].values]))
    rng.shuffle(drugs)
    n_t, n_v = int(len(drugs) * test_drug_frac), int(len(drugs) * val_drug_frac)
    t_set, v_set = set(drugs[:n_t]), set(drugs[n_t:n_t + n_v])
    in_t = df["d1_idx"].isin(t_set) | df["d2_idx"].isin(t_set)
    in_v = df["d1_idx"].isin(v_set) | df["d2_idx"].isin(v_set)
    out = np.where(in_t, "test", np.where(in_v, "val", "train"))
    return pd.Series(out, index=df.index, name="split")


# ----------------------------------------------------------------------------
# Cross-validation (k-fold). Tất cả tính trực tiếp từ pairs.csv với seed cố định,
# nên mọi mô hình dùng đúng cùng các fold mà không cần chạy lại build_dataset.
# ----------------------------------------------------------------------------
def random_kfold(df, k=5, seed=42) -> pd.Series:
    """Gán mỗi cặp vào một fold 0..k-1: phân tầng theo loại tương tác, (A,B) và (B,A) cùng fold."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"gk": df["pair_key"].astype(str).values, "label": df["label"].values}).drop_duplicates("gk")
    assign, offset = {}, 0
    for _, sub in g.groupby("label"):
        keys = sub["gk"].to_numpy(dtype=object).copy()
        rng.shuffle(keys)
        for i, key in enumerate(keys):
            assign[key] = (i + offset) % k
        offset = (offset + len(keys)) % k   # xoay vị trí bắt đầu để fold không lệch khi lớp nhỏ
    return pd.Series(df["pair_key"].astype(str).map(assign).values, index=df.index, name="fold")


def fold_split(df, mode, fold, k=5, seed=42, val_pair_frac=0.125, val_drug_frac=0.0625) -> pd.Series:
    """Trả về Series 'train'/'val'/'test' cho vòng `fold` của k-fold.

    mode='random': fold test = 1/k số cặp; validation = 1/8 của phần còn lại (phân tầng) -> khoảng 70/10/20 khi k=5.
    mode='cold'  : chia THUỐC thành k nhóm; nhóm `fold` là thuốc test (cặp có >=1 thuốc test -> test);
                   6,25% số thuốc còn lại là thuốc val (cặp có >=1 thuốc val -> val); phần còn lại là train.
    df cần các cột d1_idx, d2_idx, label, pair_key.
    """
    if mode == "random":
        f = random_kfold(df, k, seed)
        out = pd.Series("train", index=df.index, name="split")
        out[f == fold] = "test"
        pool = df[f != fold]
        v = random_split(pool, seed=seed + 1 + fold, val_frac=val_pair_frac, test_frac=0.0)
        out.loc[v.index[v == "val"]] = "val"
        return out
    if mode == "cold":
        rng = np.random.default_rng(seed)
        drugs = rng.permutation(np.unique(np.concatenate([df["d1_idx"].values, df["d2_idx"].values])))
        group = {int(d): i % k for i, d in enumerate(drugs)}
        g1, g2 = df["d1_idx"].map(group), df["d2_idx"].map(group)
        in_test = (g1 == fold) | (g2 == fold)
        rest = np.array([d for d in drugs if group[int(d)] != fold])
        rng2 = np.random.default_rng(seed + 1 + fold)
        val_drugs = set(rng2.choice(rest, size=int(round(len(rest) * val_drug_frac)), replace=False).tolist())
        in_val = ~in_test & (df["d1_idx"].isin(val_drugs) | df["d2_idx"].isin(val_drugs))
        return pd.Series(np.where(in_test, "test", np.where(in_val, "val", "train")), index=df.index, name="split")
    raise ValueError(mode)