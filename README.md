# BFLIDS - Semester VII (Blockchain-Driven Federated Learning for IoMT Intrusion Detection)

Covers the Semester-VII timeline of the project: dataset collection, data preprocessing,
CNN / BiLSTM models, basic federated learning, initial performance evaluation.
Reference: Begum et al., "BFLIDS", Sensors 2024, 24, 4591.

## Setup
    python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Datasets (item 1: dataset collection)
| Dataset | File | Put it in |
|---|---|---|
| Edge-IIoTset (primary) | `ML-EdgeIIoT-dataset.csv` (Kaggle: mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `data/edge_iiotset/` |
| TON-IoT (secondary)    | `NF-ToN-IoT.csv` (NetFlow version) | `data/ton_iot/` |
No download? Use `--dataset synthetic` to test everything.

## Run
    python run_all.py --dataset synthetic --quick                    # smoke test
    python run_all.py --dataset edge_iiotset --max-samples 300000    # laptop-friendly
    python run_all.py --dataset edge_iiotset --paper                 # K=10/15/20, 50 rounds, 20 local epochs (needs GPU/hours)

Or step by step:
    python data_preprocessing.py --dataset edge_iiotset
    python centralized_baseline.py --dataset edge_iiotset --model both --epochs 20
    python federated_learning.py --dataset edge_iiotset --model both --clients 10 15 20 --partition both --rounds 50 --local-epochs 2
    python compare_results.py --dataset edge_iiotset

## Files
| File | Purpose |
|---|---|
| `config.py` | paths, dataset column rules, hyper-parameters |
| `data_preprocessing.py` | clean -> split -> encode/scale (train-fit only) -> SMOTE (train only) |
| `models.py` | Adaptive-Max-Pool CNN, Attention+Residual BiLSTM |
| `centralized_baseline.py` | centralized training + full metrics |
| `federated_learning.py` | client simulation, IID/non-IID, FedAvg, per-round logs, comm cost, update hashes |
| `compare_results.py` | comparison table + centralized-vs-FL curves |
| `utils.py` | metrics (acc/P/R/F1/FPR/AUC), confusion matrix, plots |

## Outputs (`results/<dataset>/<run>/`)
`metrics.json`, `per_class_metrics.csv`, `confusion_matrix.{csv,png}`, `history.json` / `round_history.csv`,
`round_log.json`, `client_data_distribution.csv`, `rounds_vs_accuracy.png`; plus `comparison_table.csv`, `compare_*.png`.

## Notes / limitations
* SMOTE interpolates ordinal-encoded categorical columns (not SMOTE-NC); fine for a baseline, mention it in the report.
* Local models are scored on a fixed 5,000-row slice of the global test set each round (best/worst client, Table 3 style);
  the global model is scored on the full test set.
* `update_hashes` / `global_hash` in `round_log.json` and the `AGGREGATORS` registry are the hooks for Semester VIII
  (smart-contract audit records, KL-adaptive aggregation, poisoning attacks, blockchain-vs-no-blockchain latency).
