"""
Basic Federated Learning prototype (Semester VII, item 4).

* simulated clients, IID and non-IID (Dirichlet label-skew) partitions
* FedAvg aggregation (Eq. 1 of the paper):  w_{t+1} = sum_i (D_i / D) * w_i^{t+1}
* per-round: global accuracy/loss/F1, best & worst client accuracy (cf. Table 3), round time,
  communication volume (bytes up/down) and a SHA-256 hash of every client update
  (the hash is the hook the Semester-VIII smart-contract audit layer will store on-chain)
* AGGREGATORS registry -> Semester VIII only has to add e.g. "kl_adaptive" next to "fedavg"

Usage:
  python federated_learning.py --dataset edge_iiotset --model cnn --clients 10 --partition both --rounds 50
  python federated_learning.py --dataset synthetic --model cnn --clients 5 --rounds 5 --local-epochs 1
"""
import argparse
import gc
import hashlib
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

import config
from data_preprocessing import load_processed
from models import build_model
from utils import (ensure_dir, evaluate_model, plot_fl_rounds, save_eval_artifacts, save_json, set_seed)


# ----------------------------------------------------------------------------
# Data partitioning
# ----------------------------------------------------------------------------
def partition_iid(y, n_clients, seed):
    idx = np.random.RandomState(seed).permutation(len(y))
    return [p.astype(np.int64) for p in np.array_split(idx, n_clients)]


def partition_dirichlet(y, n_clients, alpha, seed, min_size=20, max_tries=100):
    """Label-distribution skew: for every class, split its samples across clients with
    proportions ~ Dirichlet(alpha). Smaller alpha -> more heterogeneous clients."""
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(alpha * np.ones(n_clients))
            # do not give more to clients that already hold more than the average share
            props = np.array([p * (len(part) < len(y) / n_clients) for p, part in zip(props, parts)])
            props = props / props.sum() if props.sum() > 0 else np.ones(n_clients) / n_clients
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for part, chunk in zip(parts, np.split(idx_c, cuts)):
                part.extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    return [np.array(p, dtype=np.int64) for p in parts]


def partition_summary(parts, y, n_classes):
    rows = []
    for i, p in enumerate(parts):
        counts = np.bincount(y[p], minlength=n_classes)
        rows.append({"client": i, "n_samples": len(p), **{f"class_{c}": int(n) for c, n in enumerate(counts)}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def fedavg(client_weights, client_sizes, **_):
    """Weighted average by local dataset size D_i / D  (Eq. 1)."""
    total = float(sum(client_sizes))
    coeffs = [n / total for n in client_sizes]
    return [sum(c * w[layer] for c, w in zip(coeffs, client_weights))
            for layer in range(len(client_weights[0]))]


AGGREGATORS = {"fedavg": fedavg}      # Semester VIII: add "kl_adaptive" (Eq. 2-6) here



def reset_optimizer(model, lr):
    """Zero the optimizer state (Adam moments) between clients WITHOUT re-compiling.
    Re-compiling for every client re-traces the graph and leaks memory (caused the OOM crash)."""
    opt = model.optimizer
    variables = opt.variables() if callable(opt.variables) else opt.variables
    for v in variables:
        v.assign(tf.zeros_like(v))
    try:
        opt.learning_rate.assign(lr)          # restore the learning rate that was just zeroed
    except Exception:
        try:
            opt.learning_rate = lr
        except Exception:
            pass


def weights_nbytes(weights):
    return int(sum(w.nbytes for w in weights))


def weights_hash(weights):
    h = hashlib.sha256()
    for w in weights:
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# FL simulation
# ----------------------------------------------------------------------------
def run_federated(dataset, model_name, n_clients, partition, rounds, local_epochs, batch_size, lr,
                  alpha, client_fraction, eval_every, eval_samples, aggregator, seed):
    keras.backend.clear_session(); gc.collect()           # start every run with a clean memory state
    set_seed(seed)
    d = load_processed(dataset)
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]

    tag = f"federated_{model_name}_{partition}_K{n_clients}"
    out_dir = ensure_dir(config.RESULTS_DIR / dataset / tag)

    parts = (partition_iid(ytr, n_clients, seed) if partition == "iid"
             else partition_dirichlet(ytr, n_clients, alpha, seed))
    partition_summary(parts, ytr, d["n_classes"]).to_csv(out_dir / "client_data_distribution.csv", index=False)
    sizes = [len(p) for p in parts]
    print(f"\n##### {tag} | clients={n_clients} sizes min/mean/max = {min(sizes)}/{int(np.mean(sizes))}/{max(sizes)}")

    # small fixed subset of the test set used to score every local model each round
    rng = np.random.RandomState(seed)
    sub = rng.choice(len(yte), size=min(eval_samples, len(yte)), replace=False)
    Xsub, ysub = Xte[sub], yte[sub]

    model = build_model(model_name, d["n_features"], d["n_classes"], lr)
    global_w = model.get_weights()
    model_bytes = weights_nbytes(global_w)
    agg = AGGREGATORS[aggregator]

    log, t_start = [], time.time()
    for r in range(1, rounds + 1):
        t0 = time.time()
        k = max(1, int(round(client_fraction * n_clients)))
        selected = rng.choice(n_clients, size=k, replace=False)

        local_ws, local_sizes, local_accs, hashes = [], [], [], []
        for cid in selected:
            model.set_weights(global_w)                       # 1. download global model
            reset_optimizer(model, lr)                            #    fresh optimizer state per client
            idx = parts[cid]
            model.fit(Xtr[idx], ytr[idx], epochs=local_epochs, batch_size=batch_size,
                      verbose=0, shuffle=True)                # 2. local training
            w = model.get_weights()
            local_ws.append(w); local_sizes.append(len(idx))
            hashes.append(weights_hash(w))                    # audit hook for Sem VIII
            local_accs.append(float(model.evaluate(Xsub, ysub, batch_size=2048, verbose=0)[1]))

        global_w = agg(local_ws, local_sizes)                 # 3. aggregation
        model.set_weights(global_w)

        entry = {"round": r, "clients_selected": [int(c) for c in selected],
                 "best_client_accuracy": max(local_accs), "worst_client_accuracy": min(local_accs),
                 "mean_client_accuracy": float(np.mean(local_accs)),
                 "comm_bytes_down": model_bytes * k, "comm_bytes_up": model_bytes * k,
                 "update_hashes": hashes, "global_hash": weights_hash(global_w)}
        if r == 1 or r % eval_every == 0 or r == rounds:
            loss, acc = model.evaluate(Xte, yte, batch_size=2048, verbose=0)
            entry.update({"global_loss": float(loss), "global_accuracy": float(acc)})
        entry["round_time_s"] = time.time() - t0
        del local_ws; gc.collect()                            # free this round's client copies
        log.append(entry)
        print(f"[{tag}] round {r:3d}/{rounds} | global acc "
              f"{entry.get('global_accuracy', float('nan')):.4f} | best/worst client "
              f"{entry['best_client_accuracy']:.3f}/{entry['worst_client_accuracy']:.3f} | {entry['round_time_s']:.1f}s")

    total_time = time.time() - t_start
    save_json(log, out_dir / "round_log.json")
    df = pd.DataFrame(log).drop(columns=["clients_selected", "update_hashes"])
    df.to_csv(out_dir / "round_history.csv", index=False)
    plot_fl_rounds(df.dropna(subset=["global_accuracy"]), out_dir / "rounds_vs_accuracy.png",
                   f"{model_name.upper()} | {partition.upper()} | K={n_clients} | {dataset}")

    res = evaluate_model(model, Xte, yte, d["class_names"])
    scalar = save_eval_artifacts(res, out_dir, d["class_names"], f"FL {model_name.upper()} {partition} K={n_clients}")
    scalar.update({"mode": "federated", "model": model_name, "dataset": dataset, "partition": partition,
                   "n_clients": n_clients, "rounds": rounds, "local_epochs": local_epochs,
                   "aggregator": aggregator, "total_training_time_s": total_time,
                   "mean_round_time_s": float(df["round_time_s"].mean()),
                   "total_comm_MB": float((df["comm_bytes_up"].sum() + df["comm_bytes_down"].sum()) / 1e6),
                   "model_size_MB": model_bytes / 1e6})
    save_json(scalar, out_dir / "metrics.json")

    ensure_dir(config.MODELS_DIR)
    model.save_weights(config.MODELS_DIR / f"{dataset}_{tag}.weights.h5")
    print(f"=== {tag}: acc={scalar['accuracy']:.4f} f1_macro={scalar['f1_macro']:.4f} "
          f"comm={scalar['total_comm_MB']:.1f} MB time={total_time:.0f}s ===")
    del model
    keras.backend.clear_session(); gc.collect()           # release memory before the next run
    return scalar


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="edge_iiotset")
    ap.add_argument("--model", choices=["cnn", "bilstm", "both"], default="cnn")
    ap.add_argument("--clients", type=int, nargs="+", default=config.FL_CLIENTS, help="e.g. 10 15 20")
    ap.add_argument("--partition", choices=["iid", "noniid", "both"], default="both")
    ap.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--alpha", type=float, default=config.DIRICHLET_ALPHA)
    ap.add_argument("--client-fraction", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-samples", type=int, default=5000)
    ap.add_argument("--aggregator", choices=list(AGGREGATORS), default="fedavg")
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()

    for m in (["cnn", "bilstm"] if a.model == "both" else [a.model]):
        for k in a.clients:
            for p in (["iid", "noniid"] if a.partition == "both" else [a.partition]):
                run_federated(a.dataset, m, k, p, a.rounds, a.local_epochs, a.batch_size, a.lr, a.alpha,
                              a.client_fraction, a.eval_every, a.eval_samples, a.aggregator, a.seed)