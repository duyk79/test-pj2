"""Chỉ số đánh giá cho phân loại đa lớp mất cân bằng."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, classification_report)
from src.common import REPORT_DIR


def evaluate(y_true, y_prob, n_classes):
    """ROC-AUC/AUPR: trung bình macro one-vs-rest trên các lớp có cả mẫu dương và âm."""
    y_true = np.asarray(y_true)
    y_pred = y_prob.argmax(1)
    aucs, aps = [], []
    for c in range(n_classes):
        pos = (y_true == c)
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, y_prob[:, c]))
            aps.append(average_precision_score(pos, y_prob[:, c]))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_aupr": float(np.mean(aps)) if aps else float("nan"),
    }


def per_class_report(y_true, y_prob, n_classes):
    rep = classification_report(y_true, y_prob.argmax(1), labels=list(range(n_classes)),
                                output_dict=True, zero_division=0)
    return pd.DataFrame({k: v for k, v in rep.items() if k.isdigit()}).T


def expand_proba(proba, present_classes, n_classes):
    """Đưa xác suất (chỉ gồm các lớp có trong train) về đủ n_classes cột."""
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    full[:, np.asarray(present_classes, dtype=int)] = proba
    return full


def append_result(row: dict, path=REPORT_DIR / "baseline_results.csv"):
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.model == row["model"]) & (old.split == row["split"]) & (old.features == row["features"]))]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
