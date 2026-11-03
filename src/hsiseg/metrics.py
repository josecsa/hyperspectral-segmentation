"""Standard hyperspectral classification metrics plus mIoU, from a confusion matrix."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class. Classes are 0..n_classes-1."""
    idx = y_true.astype(np.int64) * n_classes + y_pred.astype(np.int64)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def scores(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    total = cm.sum()
    diag = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    present = support > 0

    oa = diag.sum() / total if total else 0.0
    per_class_acc = np.divide(diag, support, out=np.zeros_like(diag), where=support > 0)
    aa = per_class_acc[present].mean() if present.any() else 0.0
    expected = (support * predicted).sum() / total**2 if total else 0.0
    kappa = (oa - expected) / (1 - expected) if expected < 1 else 0.0
    union = support + predicted - diag
    iou = np.divide(diag, union, out=np.zeros_like(diag), where=union > 0)
    miou = iou[present].mean() if present.any() else 0.0
    return {
        "oa": float(oa),
        "aa": float(aa),
        "kappa": float(kappa),
        "miou": float(miou),
        "per_class_acc": per_class_acc.tolist(),
        "per_class_iou": iou.tolist(),
    }
