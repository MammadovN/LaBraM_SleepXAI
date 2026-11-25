"""Classification metrics and a plain-text report for 5-class sleep staging."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)

from ..constants import NUM_CLASSES, STAGE_NAMES


def classification_metrics(y_true, y_pred):
    labels = list(range(NUM_CLASSES))
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        **{f"f1_{name}": float(f) for name, f in zip(STAGE_NAMES, per_class_f1)},
    }


def format_report(y_true, y_pred, title="Test"):
    m = classification_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    lines = [
        "=" * 72, f"{title}: {len(y_true)} epochs", "=" * 72,
        classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)), target_names=STAGE_NAMES,
                              digits=4, zero_division=0),
        f"Accuracy           : {m['accuracy']:.4f}",
        f"Balanced accuracy  : {m['balanced_accuracy']:.4f}",
        f"Macro F1           : {m['macro_f1']:.4f}",
        f"Cohen's kappa      : {m['kappa']:.4f}",
        "",
        "Confusion matrix (rows = true, cols = predicted): " + " ".join(f"{s:>6}" for s in STAGE_NAMES),
    ]
    lines += [f"  {STAGE_NAMES[i]:>5} " + " ".join(f"{v:>6d}" for v in row) for i, row in enumerate(cm)]
    return "\n".join(lines), m, cm


def expected_calibration_error(probs, y_true, n_bins=10):
    """ECE over max-softmax confidence. Returns (ece, list of per-bin dicts)."""
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            continue
        acc, c = correct[mask].mean(), conf[mask].mean()
        ece += mask.mean() * abs(acc - c)
        bins.append({"bin": f"({lo:.1f}, {hi:.1f}]", "n": int(mask.sum()), "confidence": c, "accuracy": acc})
    return ece, bins
