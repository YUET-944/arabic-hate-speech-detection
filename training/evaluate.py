"""Evaluation utilities for OSACT5 Transformer experiments."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_trainer_metrics(eval_pred) -> dict:
    """Metric callback for Hugging Face Trainer (used for early stopping & checkpoint selection)."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def full_evaluation(y_true, y_pred) -> dict:
    """Compute complete classification metrics and confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    pos = rep.get("1", {"precision": 0.0, "recall": 0.0, "f1-score": 0.0})
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "pos_precision": round(float(pos["precision"]), 4),
        "pos_recall": round(float(pos["recall"]), 4),
        "pos_f1": round(float(pos["f1-score"]), 4),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": rep,
    }


def save_confusion_matrix_plot(cm, labels, title: str, out_path: str) -> None:
    """Save a 2x2 confusion matrix figure."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(arr, cmap="Blues")
    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j, i, str(arr[i, j]),
                ha="center", va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=11,
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
