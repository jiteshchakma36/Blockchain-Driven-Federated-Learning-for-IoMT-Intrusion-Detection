"""Shared helpers: reproducibility, I/O, evaluation metrics (Eq. 15-18 of the paper) and plots."""
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

import config


# ----------------------------------------------------------------------------
def set_seed(seed: int = config.SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate_model(model, X, y, class_names, batch_size=2048):
    """Full evaluation: accuracy, macro/weighted P/R/F1, per-class report, confusion matrix,
    per-class false-positive rate, macro ROC-AUC (OvR) and inference latency."""
    n_classes = len(class_names)
    t0 = time.time()
    proba = model.predict(X, batch_size=batch_size, verbose=0)
    infer_time = time.time() - t0
    y_pred = np.argmax(proba, axis=1)
    labels = list(range(n_classes))

    acc = accuracy_score(y, y_pred)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y, y_pred, average="macro", zero_division=0, labels=labels)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y, y_pred, average="weighted", zero_division=0, labels=labels)

    cm = confusion_matrix(y, y_pred, labels=labels)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) > 0)

    report = classification_report(y, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.iloc[:n_classes].copy()
    per_class["false_positive_rate"] = fpr

    try:
        p = proba / proba.sum(axis=1, keepdims=True)
        auc = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=labels)
    except Exception:
        auc = float("nan")

    return {
        "accuracy": acc,
        "precision_macro": p_m, "recall_macro": r_m, "f1_macro": f_m,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f_w,
        "macro_false_positive_rate": float(fpr.mean()),
        "roc_auc_macro_ovr": auc,
        "inference_ms_per_sample": 1000.0 * infer_time / len(X),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def save_eval_artifacts(res: dict, out_dir, class_names, title=""):
    """Writes metrics.json, per_class_metrics.csv, confusion_matrix.csv/png."""
    out_dir = ensure_dir(out_dir)
    cm = res["confusion_matrix"]
    res["per_class"].to_csv(out_dir / "per_class_metrics.csv")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png", title)
    scalar = {k: v for k, v in res.items() if k not in ("confusion_matrix", "per_class")}
    save_json(scalar, out_dir / "metrics.json")
    return scalar


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_confusion_matrix(cm, class_names, path, title=""):
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * n + 3), max(5, 0.5 * n + 2.5)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    if n <= 20:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title or "Normalised confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_training_history(hist: dict, path, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key in ("accuracy", "val_accuracy", "test_accuracy"):
        if key in hist:
            axes[0].plot(range(1, len(hist[key]) + 1), hist[key], label=key)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend(); axes[0].grid(alpha=.3)
    for key in ("loss", "val_loss"):
        if key in hist:
            axes[1].plot(range(1, len(hist[key]) + 1), hist[key], label=key)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_fl_rounds(df: pd.DataFrame, path, title=""):
    """Round vs. accuracy (global / best client / worst client) - cf. Fig. 5 and Table 3 of the paper."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["round"], df["global_accuracy"], marker="o", label="Global model")
    ax.plot(df["round"], df["best_client_accuracy"], "--", label="Best client")
    ax.plot(df["round"], df["worst_client_accuracy"], ":", label="Worst client")
    ax.set_xlabel("FL round"); ax.set_ylabel("Accuracy (held-out test)")
    ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
