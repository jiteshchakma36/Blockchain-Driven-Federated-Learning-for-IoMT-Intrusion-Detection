"""
One-command driver for the whole Semester-VII pipeline.

  python run_all.py --dataset synthetic --quick          # 2-minute smoke test, no download needed
  python run_all.py --dataset edge_iiotset --max-samples 300000
  python run_all.py --dataset edge_iiotset --paper       # paper settings: K=10,15,20, 50 rounds, 20 local epochs (slow!)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent      # always run from the project folder, whatever the editor's cwd is


def sh(cmd):
    # turn script names into absolute paths and run with cwd = project folder
    cmd = [str(HERE / c) if c.endswith('.py') and c != sys.executable else c for c in cmd]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(HERE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic", choices=["edge_iiotset", "ton_iot", "synthetic"])
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    ap.add_argument("--paper", action="store_true", help="paper settings (very slow)")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--models", nargs="+", default=["cnn", "bilstm"], choices=["cnn", "bilstm"],
                    help="e.g. --models cnn  (saves time / memory)")
    a = ap.parse_args()
    py, ds = sys.executable, a.dataset

    if a.quick:
        cen, fl = ["--epochs", "2"], ["--clients", "5", "--rounds", "3", "--local-epochs", "1"]
    elif a.paper:
        cen, fl = ["--epochs", "20"], ["--clients", "10", "15", "20", "--rounds", "50", "--local-epochs", "20"]
    else:
        cen, fl = ["--epochs", "10"], ["--clients", "10", "--rounds", "20", "--local-epochs", "2"]

    if not a.skip_preprocess:
        pre = [py, "data_preprocessing.py", "--dataset", ds]
        if a.max_samples:
            pre += ["--max-samples", str(a.max_samples)]
        sh(pre)
    for m in a.models:      # separate process per model -> memory is fully released in between
        sh([py, "centralized_baseline.py", "--dataset", ds, "--model", m] + cen)
    for m in a.models:
        sh([py, "federated_learning.py", "--dataset", ds, "--model", m, "--partition", "both"] + fl)
    sh([py, "compare_results.py", "--dataset", ds])