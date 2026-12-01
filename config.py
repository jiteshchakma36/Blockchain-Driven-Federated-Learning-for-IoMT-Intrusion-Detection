"""
Global configuration for the BFLIDS Semester-VII project
(Blockchain-Driven Federated Learning for IoMT Intrusion Detection).

Semester VII scope: dataset collection, preprocessing, CNN/BiLSTM models,
basic federated learning (FedAvg), initial performance evaluation.
"""
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # hides the harmless oneDNN info message
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = ROOT / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "saved_models"

SEED = 42

# ----------------------------------------------------------------------------
# Dataset definitions
# ----------------------------------------------------------------------------
# Edge-IIoTset (Ferrag et al., 2022) -> Kaggle: mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
#   use the file "ML-EdgeIIoT-dataset.csv" (Edge-IIoTset/Selected dataset for ML and DL/)
#   15 classes in `Attack_type`  (Normal + 14 attacks); `Attack_label` is the binary label.
#
# TON-IoT (Moustafa) in NetFlow form (Sarhan et al., ref [55] of the paper) -> "NF-ToN-IoT.csv"
#   multi-class label in `Attack`, binary label in `Label`.
DATASETS = {
    "edge_iiotset": {
        "csv": DATA_DIR / "edge_iiotset" / "ML-EdgeIIoT-dataset.csv",
        "label_col": "Attack_type",
        "extra_label_cols": ["Attack_label"],   # removed from features (label leakage)
        # identifiers / free-text / raw-payload columns + flow features dropped in the paper (Sec. 4.2)
        "drop_cols": [
            "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
            "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
            "http.request.uri.query", "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport",
            "udp.port", "mqtt.msg",
            # extra flow features named in the paper
            "tcp.len", "tcp.flags.ack", "tcp.flags", "tcp.connection.rst",
            "tcp.connection.fin", "tcp.checksum", "tcp.ack_raw", "tcp.ack",
        ],
    },
    "ton_iot": {
        "csv": DATA_DIR / "ton_iot" / "NF-ToN-IoT.csv",
        "label_col": "Attack",
        "extra_label_cols": ["Label"],
        "drop_cols": ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"],
    },
}

# ----------------------------------------------------------------------------
# Preprocessing defaults
# ----------------------------------------------------------------------------
TEST_SIZE = 0.20            # 80/20 split used in the paper
MIN_CLASS_SAMPLES = 10      # classes with fewer samples are dropped (cannot be stratified/oversampled)
SMOTE_TARGET = 10_000       # minority classes are oversampled (train only) up to this many samples
CLIP_VALUE = 10.0           # standardised features are clipped to [-CLIP, CLIP]

# ----------------------------------------------------------------------------
# Training defaults  (paper: 20 local epochs, 50 FL rounds, K in {10, 15, 20})
# ----------------------------------------------------------------------------
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
CENTRALIZED_EPOCHS = 20
FL_ROUNDS = 50
FL_LOCAL_EPOCHS = 2         # use 20 to match the paper exactly (very slow on a laptop)
FL_CLIENTS = [10]           # e.g. [10, 15, 20]
DIRICHLET_ALPHA = 0.5       # non-IID severity (smaller = more skewed)
