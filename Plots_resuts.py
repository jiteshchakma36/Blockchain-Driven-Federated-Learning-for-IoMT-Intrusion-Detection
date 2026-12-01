"""
Creates report-ready graphs and bar charts from everything saved under results/<dataset>/.

Run AFTER centralized_baseline.py / federated_learning.py:
    python plot_results.py --dataset edge_iiotset

Output folder: results/<dataset>/plots/
  01_metrics_bar.png            accuracy / precision / recall / F1 : centralized vs federated (bar)
  02_per_class_f1_bar.png       F1-score of every attack class, every run (bar)
  03_per_class_fpr_bar.png      false-positive rate of every class, every run (bar)
  04_time_and_comm_bar.png      training time and communication cost (bar)
  05_fl_best_worst_global_bar.png  best / worst / global accuracy, round 1 vs final round (bar, Table-3 style)
  06_iid_vs_noniid_bar.png      final global accuracy IID vs non-IID (bar)
  07_class_distribution_bar.png train/test samples per class (bar, log scale)
  08_client_distribution_<run>.png  samples per class on each client (stacked bar)
  09_rounds_accuracy_all.png    global accuracy vs FL round, all FL runs (line)
  10_rounds_time_line.png       time per FL round (line)
Confusion matrices / training curves are already saved inside each run folder.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
SAVED = []


# ----------------------------------------------------------------------------
def load_runs(root):
    rows = []
    for mp in sorted(root.glob("*/metrics.json")):
        m = json.load(open(mp))
        m["run_dir"] = mp.parent
        m["run"] = mp.parent.name
        rows.append(m)
    return pd.DataFrame(rows)


def short(row):
    m = str(row["model"]).upper()
    if row["mode"] == "centralized":
        return f"Central\n{m}"
    return f"FL {m}\n{str(row['partition']).upper()} K={int(row['n_clients'])}"


def save(fig, out, name):
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    SAVED.append(path)


def grouped_bar(ax, cats, series, ylabel, ylim=None, fmt="%.3f", rot=0):
    n = len(series)
    w = 0.8 / max(n, 1)
    x = np.arange(len(cats))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=name)
        if n * len(cats) <= 40:
            ax.bar_label(bars, fmt=fmt, fontsize=6, padding=1, rotation=90 if n * len(cats) > 18 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=rot, ha="right" if rot else "center", fontsize=8)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8)


# ----------------------------------------------------------------------------
def plot_metrics_bar(df, out):
    cats = [short(r) for _, r in df.iterrows()]
    series = {"Accuracy": df["accuracy"], "Precision (macro)": df["precision_macro"],
              "Recall (macro)": df["recall_macro"], "F1 (macro)": df["f1_macro"]}
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(cats) + 2), 5))
    grouped_bar(ax, cats, {k: v.values for k, v in series.items()}, "Score", (0, 1.12))
    ax.set_title("Detection performance: centralized vs federated")
    save(fig, out, "01_metrics_bar.png")


def plot_per_class(df, out, column, fname, ylabel, title, ylim=None):
    series, cats = {}, None
    for _, r in df.iterrows():
        p = r["run_dir"] / "per_class_metrics.csv"
        if not p.exists():
            continue
        pc = pd.read_csv(p, index_col=0)
        cats = list(pc.index)
        series[short(r).replace("\n", " ")] = pc[column].values
    if not series:
        return
    fig, ax = plt.subplots(figsize=(max(9, 0.9 * len(cats) + 3), 5.5))
    grouped_bar(ax, cats, series, ylabel, ylim, rot=60)
    ax.set_title(title)
    save(fig, out, fname)


def plot_time_comm(df, out):
    cats = [short(r) for _, r in df.iterrows()]
    t = [r["training_time_s"] if r["mode"] == "centralized" else r.get("total_training_time_s", np.nan)
         for _, r in df.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(max(9, 1.4 * len(cats) + 3), 4.8))
    bars = axes[0].bar(range(len(cats)), t, color="tab:blue")
    axes[0].bar_label(bars, fmt="%.0f", fontsize=7)
    axes[0].set_xticks(range(len(cats))); axes[0].set_xticklabels(cats, fontsize=8)
    axes[0].set_ylabel("Total training time (s)"); axes[0].set_title("Training time")

    fl = df[df["mode"] == "federated"]
    if len(fl):
        comm = fl["total_comm_MB"].values
        bars = axes[1].bar(range(len(fl)), comm, color="tab:orange")
        axes[1].bar_label(bars, fmt="%.0f", fontsize=7)
        axes[1].set_xticks(range(len(fl))); axes[1].set_xticklabels([short(r) for _, r in fl.iterrows()], fontsize=8)
        axes[1].set_ylabel("Communication (MB, up + down)"); axes[1].set_title("Federated communication cost")
    else:
        axes[1].axis("off")
    save(fig, out, "04_time_and_comm_bar.png")


def plot_best_worst_global(df, out):
    fl = df[df["mode"] == "federated"]
    cats, ser = [], {k: [] for k in ["Best R1", "Worst R1", "Global R1", "Best final", "Worst final", "Global final"]}
    for _, r in fl.iterrows():
        p = r["run_dir"] / "round_history.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        first = h.iloc[0]
        last = h.dropna(subset=["global_accuracy"]).iloc[-1]
        cats.append(short(r))
        ser["Best R1"].append(first["best_client_accuracy"]); ser["Worst R1"].append(first["worst_client_accuracy"])
        ser["Global R1"].append(first["global_accuracy"])
        ser["Best final"].append(last["best_client_accuracy"]); ser["Worst final"].append(last["worst_client_accuracy"])
        ser["Global final"].append(last["global_accuracy"])
    if not cats:
        return
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(cats) + 3), 5.5))
    grouped_bar(ax, cats, ser, "Accuracy", (0, 1.15), fmt="%.2f")
    ax.set_title("Best / worst client and global accuracy: first vs final FL round")
    save(fig, out, "05_fl_best_worst_global_bar.png")


def plot_iid_noniid(df, out):
    fl = df[df["mode"] == "federated"]
    if fl.empty or fl["partition"].nunique() < 2:
        return
    piv = fl.pivot_table(index=["model", "n_clients"], columns="partition", values="accuracy")
    cats = [f"{m.upper()}\nK={int(k)}" for m, k in piv.index]
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(cats) + 3), 5))
    grouped_bar(ax, cats, {p.upper(): piv[p].values for p in piv.columns}, "Final global accuracy", (0, 1.1))
    ax.set_title("IID vs non-IID data distribution")
    save(fig, out, "06_iid_vs_noniid_bar.png")


def plot_class_distribution(dataset, out):
    p = config.PROCESSED_DIR / f"{dataset}_meta.json"
    if not p.exists():
        return
    meta = json.load(open(p))
    names = meta["class_names"]
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(names) + 3), 5))
    grouped_bar(ax, names, {"Train (after SMOTE)": meta["train_class_counts"], "Test": meta["test_class_counts"]},
                "Samples (log scale)", fmt="%d", rot=60)
    ax.set_yscale("log"); ax.set_title("Class distribution")
    save(fig, out, "07_class_distribution_bar.png")


def plot_client_distribution(df, dataset, out):
    meta_p = config.PROCESSED_DIR / f"{dataset}_meta.json"
    names = json.load(open(meta_p))["class_names"] if meta_p.exists() else None
    for _, r in df[df["mode"] == "federated"].iterrows():
        p = r["run_dir"] / "client_data_distribution.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        cols = [c for c in d.columns if c.startswith("class_")]
        cmap = plt.cm.tab20(np.linspace(0, 1, len(cols)))
        fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(d) + 3), 5))
        bottom = np.zeros(len(d))
        for i, c in enumerate(cols):
            lab = names[int(c.split("_")[1])] if names else c
            ax.bar(d["client"], d[c], bottom=bottom, color=cmap[i], label=lab)
            bottom += d[c].values
        ax.set_xlabel("Client"); ax.set_ylabel("Training samples")
        ax.set_title(f"Client data distribution - {r['run']}")
        ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
        save(fig, out, f"08_client_distribution_{r['run']}.png")


def plot_rounds(df, out):
    fl = df[df["mode"] == "federated"]
    if fl.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    for _, r in fl.iterrows():
        p = r["run_dir"] / "round_history.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        lab = short(r).replace("\n", " ")
        g = h.dropna(subset=["global_accuracy"])
        ax.plot(g["round"], g["global_accuracy"], marker="o", ms=3,
                ls="-" if r["partition"] == "iid" else "--", label=lab)
        ax2.plot(h["round"], h["round_time_s"], label=lab)
    ax.set_xlabel("FL round"); ax.set_ylabel("Global test accuracy"); ax.set_ylim(0, 1.02)
    ax.set_title("Global accuracy vs communication round"); ax.legend(fontsize=7)
    ax2.set_xlabel("FL round"); ax2.set_ylabel("Seconds per round"); ax2.set_title("Time per round"); ax2.legend(fontsize=7)
    save(fig, out, "09_rounds_accuracy_all.png")
    save(fig2, out, "10_rounds_time_line.png")


# ----------------------------------------------------------------------------
def main(dataset):
    root = config.RESULTS_DIR / dataset
    df = load_runs(root)
    if df.empty:
        raise SystemExit(f"No results in {root}. Run centralized_baseline.py / federated_learning.py first.")
    df = df.sort_values(["mode", "model", "partition", "n_clients"], na_position="first").reset_index(drop=True)
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)

    plot_metrics_bar(df, out)
    plot_per_class(df, out, "f1-score", "02_per_class_f1_bar.png", "F1-score", "Per-class F1-score", (0, 1.1))
    plot_per_class(df, out, "false_positive_rate", "03_per_class_fpr_bar.png", "False-positive rate",
                   "Per-class false-positive rate")
    plot_time_comm(df, out)
    plot_best_worst_global(df, out)
    plot_iid_noniid(df, out)
    plot_class_distribution(dataset, out)
    plot_client_distribution(df, dataset, out)
    plot_rounds(df, out)

    print(f"\nSaved {len(SAVED)} figures to {out}:")
    for p in SAVED:
        print("  -", p.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="edge_iiotset")
    main(ap.parse_args().dataset)