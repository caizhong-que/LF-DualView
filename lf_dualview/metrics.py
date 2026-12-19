import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

def best_f1_threshold(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return 0.5, {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    qs = np.unique(np.quantile(y_score, np.linspace(0.01, 0.99, 99)))
    best_t = 0.5
    best = {"f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in qs:
        pred = (y_score >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best_t = float(t)
            best = {"f1": float(f1), "precision": float(p), "recall": float(r)}
    return best_t, best

def recall_at_fpr(y_true, y_score, target_fpr):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    order = np.argsort(-y_score)
    y_true = y_true[order]
    pos = max(1, int((y_true == 1).sum()))
    neg = max(1, int((y_true == 0).sum()))
    tp = 0
    fp = 0
    best = 0.0
    for y in y_true:
        if y:
            tp += 1
        else:
            fp += 1
        if fp / neg <= target_fpr:
            best = max(best, tp / pos)
    return float(best)

def binary_metrics(y_true, y_score, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pred = (y_score >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    out = {
        "threshold": float(threshold),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "recall_at_1_fpr": recall_at_fpr(y_true, y_score, 0.01),
        "recall_at_0_1_fpr": recall_at_fpr(y_true, y_score, 0.001),
    }
    out["auc_roc"] = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    out["auc_pr"] = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    return out
