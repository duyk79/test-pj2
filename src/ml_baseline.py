"""Tuần 5-6: baseline Machine Learning (Random Forest, XGBoost) trên đặc trưng cặp thuốc.

Chạy ví dụ:
  python -m src.ml_baseline --split random --models rf,xgb
  python -m src.ml_baseline --split cold   --models rf,xgb
Nếu máy yếu: thêm --max_train 50000 --rf_trees 50
"""
import argparse, time
import numpy as np
from src.data_pipeline import load_processed, drug_matrix, pair_matrix, get_split
from src.metrics import evaluate, per_class_report, expand_proba, append_result
from src.common import REPORT_DIR
from src.splits import fold_split


def run(args):
    pairs, feats = load_processed()
    names = tuple(args.features.split(","))
    D = drug_matrix(feats, names)
    K = int(pairs.label.max()) + 1
    if args.fold >= 0:   # cross-validation: tính fold từ seed, không cần cột có sẵn
        pairs["split_cv"] = fold_split(pairs, args.split, args.fold, args.k, args.seed).values
        sp = get_split(pairs, "split_cv")
        split_label, out_csv = f"{args.split}_cv{args.fold}", REPORT_DIR / "cv_results.csv"
    else:
        sp = get_split(pairs, f"split_{args.split}")
        split_label, out_csv = args.split, REPORT_DIR / "baseline_results.csv"
    tr = sp["train"]
    if args.max_train and len(tr) > args.max_train:
        tr = tr.sample(args.max_train, random_state=args.seed)
    va, te = sp["val"], sp["test"]
    Xtr, ytr = pair_matrix(D, tr.d1_idx, tr.d2_idx), tr.label.values
    Xva, yva = pair_matrix(D, va.d1_idx, va.d2_idx), va.label.values
    Xte, yte = pair_matrix(D, te.d1_idx, te.d2_idx), te.label.values
    gb = Xtr.shape[0] * Xtr.shape[1] * 4 / 1e9
    print(f"Ước tính RAM riêng cho ma trận train dạng float32 (scikit-learn tự đổi sang float32): ~{gb:.1f} GB")
    present = np.unique(ytr)
    remap = {c: i for i, c in enumerate(present)}
    ytr_r = np.array([remap[c] for c in ytr])
    print(f"train={len(Xtr):,} val={len(Xva):,} test={len(Xte):,} dim={Xtr.shape[1]} K={K} (có trong train: {len(present)})")

    for m in args.models.split(","):
        t0 = time.time()
        if m == "rf":
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(n_estimators=args.rf_trees, n_jobs=args.n_jobs, random_state=args.seed,
                                         min_samples_leaf=args.rf_min_leaf)
            clf.fit(Xtr, ytr_r)
        elif m == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError:
                print("Chưa cài xgboost -> bỏ qua"); continue
            clf = XGBClassifier(objective="multi:softprob", tree_method="hist", n_estimators=args.xgb_rounds,
                                learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.5,
                                n_jobs=args.n_jobs, random_state=args.seed, early_stopping_rounds=15, eval_metric="mlogloss",
                                device="cuda" if args.gpu else "cpu")
            print("XGBoost chạy trên:", "GPU (cuda)" if args.gpu else "CPU")
            vm = np.isin(yva, present)  # eval set chỉ giữ lớp đã thấy trong train
            clf.fit(Xtr, ytr_r, eval_set=[(Xva[vm], np.array([remap[c] for c in yva[vm]]))], verbose=False)
        else:
            raise ValueError(m)
        proba = expand_proba(clf.predict_proba(Xte), present, K)
        res = evaluate(yte, proba, K)
        res.update(model={"rf": "RandomForest", "xgb": "XGBoost"}[m], split=split_label,
                   features="+".join(names), n_train=len(Xtr), seconds=round(time.time() - t0, 1))
        append_result(res, out_csv)
        per_class_report(yte, proba, K).to_csv(REPORT_DIR / f"per_class_{res['model']}_{split_label}.csv")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "cold"], default="random")
    p.add_argument("--models", default="rf,xgb")
    p.add_argument("--features", default="morgan,maccs")
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--rf_trees", type=int, default=100)
    p.add_argument("--rf_min_leaf", type=int, default=3, help="tăng lên (5, 10) để cây nhỏ hơn, đỡ tốn RAM")
    p.add_argument("--n_jobs", type=int, default=-1, help="số luồng CPU (-1 = tất cả)")
    p.add_argument("--xgb_rounds", type=int, default=300)
    p.add_argument("--gpu", action="store_true", help="XGBoost dùng GPU (cần xgboost>=2.0 bản có CUDA)")
    p.add_argument("--fold", type=int, default=-1, help="chỉ số fold 0..k-1 để chạy cross-validation; -1 = chia train/val/test cố định")
    p.add_argument("--k", type=int, default=5, help="số fold của cross-validation")
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
