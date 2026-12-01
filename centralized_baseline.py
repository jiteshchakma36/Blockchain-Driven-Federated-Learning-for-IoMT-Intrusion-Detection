"""
Centralized CNN / BiLSTM baselines (Semester VII, item 3 + baseline for item 5).

Captures: accuracy, precision, recall, F1, confusion matrix, per-class FPR, ROC-AUC, training time.

Usage:
  python centralized_baseline.py --dataset edge_iiotset --model both --epochs 20
  python centralized_baseline.py --dataset synthetic --model cnn --epochs 3
"""
import argparse
import gc
import time

import numpy as np
import pandas as pd
from tensorflow import keras

import config
from data_preprocessing import load_processed
from models import build_model
from utils import (ensure_dir, evaluate_model, plot_training_history, save_eval_artifacts,
                   save_json, set_seed)


class TestAccuracy(keras.callbacks.Callback):
    """Logs held-out test accuracy each epoch (for the centralized-vs-federated curve only;
    NOT used for early stopping / model selection)."""

    def __init__(self, X, y):
        super().__init__(); self.X, self.y = X, y; self.values = []

    def on_epoch_end(self, epoch, logs=None):
        _, acc = self.model.evaluate(self.X, self.y, batch_size=2048, verbose=0)
        self.values.append(float(acc))


def run(dataset, model_name, epochs, batch_size, lr, seed, patience):
    set_seed(seed)
    d = load_processed(dataset)
    out_dir = ensure_dir(config.RESULTS_DIR / dataset / f"centralized_{model_name}")
    model = build_model(model_name, d["n_features"], d["n_classes"], lr)
    model.summary()

    test_cb = TestAccuracy(d["X_test"], d["y_test"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
           test_cb]
    t0 = time.time()
    h = model.fit(d["X_train"], d["y_train"], epochs=epochs, batch_size=batch_size,
                  validation_split=0.1, callbacks=cbs, verbose=2)
    train_time = time.time() - t0

    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    hist["test_accuracy"] = test_cb.values
    save_json(hist, out_dir / "history.json")
    plot_training_history(hist, out_dir / "training_curves.png", f"Centralized {model_name.upper()} - {dataset}")

    res = evaluate_model(model, d["X_test"], d["y_test"], d["class_names"])
    scalar = save_eval_artifacts(res, out_dir, d["class_names"], f"Centralized {model_name.upper()} - {dataset}")
    scalar.update({"training_time_s": train_time, "epochs_run": len(hist["loss"]),
                   "n_params": int(model.count_params()), "model": model_name, "dataset": dataset,
                   "mode": "centralized"})
    save_json(scalar, out_dir / "metrics.json")

    ensure_dir(config.MODELS_DIR)
    model.save_weights(config.MODELS_DIR / f"{dataset}_centralized_{model_name}.weights.h5")

    print(f"\n=== Centralized {model_name.upper()} on {dataset} ===")
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "macro_false_positive_rate",
              "roc_auc_macro_ovr", "training_time_s"):
        print(f"{k:28s}: {scalar[k]:.4f}")
    print(res["per_class"][["precision", "recall", "f1-score", "false_positive_rate", "support"]].round(3))
    del model
    keras.backend.clear_session(); gc.collect()
    return scalar


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="edge_iiotset")
    ap.add_argument("--model", choices=["cnn", "bilstm", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=config.CENTRALIZED_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    for m in (["cnn", "bilstm"] if a.model == "both" else [a.model]):
        run(a.dataset, m, a.epochs, a.batch_size, a.lr, a.seed, a.patience)
