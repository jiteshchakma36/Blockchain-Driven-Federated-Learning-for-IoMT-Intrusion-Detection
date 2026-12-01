"""
Initial performance evaluation (Semester VII, item 5): collects every metrics.json under
results/<dataset>/ into one comparison table and draws centralized-vs-federated accuracy curves
(cf. Table 3 / Fig. 5 of the paper).

Usage:  python compare_results.py --dataset edge_iiotset
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from utils import load_json


def collect(dataset):
    root = config.RESULTS_DIR / dataset
    rows = []
    for mpath in sorted(root.glob("*/metrics.json")):
        m = load_json(mpath)
        m["run"] = mpath.parent.name
        rows.append(m)
    return pd.DataFrame(rows), root


def main(dataset):
    df, root = collect(dataset)
    if df.empty:
        raise SystemExit(f"No results found in {root}. Run centralized_baseline.py / federated_learning.py first.")
    cols = ["run", "mode", "model", "partition", "n_clients", "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "macro_false_positive_rate", "roc_auc_macro_ovr", "training_time_s",
            "total_training_time_s", "mean_round_time_s", "total_comm_MB"]
    table = df[[c for c in cols if c in df.columns]].round(4)
    table.to_csv(root / "comparison_table.csv", index=False)
    print(table.to_string(index=False))

    # centralized vs federated accuracy curves, one figure per model
    for model_name in sorted(df["model"].dropna().unique()):
        fig, ax = plt.subplots(figsize=(8, 5))
        cen = root / f"centralized_{model_name}" / "history.json"
        if cen.exists():
            h = load_json(cen)
            ax.plot(range(1, len(h["test_accuracy"]) + 1), h["test_accuracy"], "k-o", lw=2,
                    label="Centralized (per epoch)")
        for run_dir in sorted(root.glob(f"federated_{model_name}_*")):
            hist = run_dir / "round_history.csv"
            if hist.exists():
                h = pd.read_csv(hist).dropna(subset=["global_accuracy"])
                ls = "-" if "_iid_" in run_dir.name else "--"
                ax.plot(h["round"], h["global_accuracy"], ls, label=run_dir.name.replace(f"federated_{model_name}_", "FL "))
        ax.set_xlabel("FL round / centralized epoch"); ax.set_ylabel("Test accuracy")
        ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_title(f"{model_name.upper()} - centralized vs federated ({dataset})")
        fig.tight_layout(); fig.savefig(root / f"compare_{model_name}.png", dpi=150); plt.close(fig)
    print(f"\nSaved: {root/'comparison_table.csv'} and compare_*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="edge_iiotset")
    main(ap.parse_args().dataset)
