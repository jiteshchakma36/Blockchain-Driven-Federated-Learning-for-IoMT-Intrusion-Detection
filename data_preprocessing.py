"""
Dataset collection + preprocessing (Semester VII, items 1-2).

Pipeline (leakage-safe: every fitted step uses the TRAIN split only):
  1. load CSV (Edge-IIoTset / NF-ToN-IoT)           [optional stratified subsample for laptops]
  2. drop identifier / payload / flow columns, +/-inf -> NaN, drop NaN rows, drop duplicates
  3. detect numeric vs categorical columns
  4. stratified 80/20 train/test split ("hold out test set")
  5. ordinal-encode categoricals, remove constant features, standardise, clip   (fit on train)
  6. SMOTE oversampling of minority classes             (train only)
  7. save  processed/<dataset>.npz  +  preprocessors.joblib  +  meta.json

Usage:
  python data_preprocessing.py --dataset edge_iiotset
  python data_preprocessing.py --dataset edge_iiotset --max-samples 300000
  python data_preprocessing.py --dataset ton_iot
  python data_preprocessing.py --dataset synthetic          # no download needed (pipeline smoke test)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

import config
from utils import ensure_dir, save_json, load_json, set_seed


# ----------------------------------------------------------------------------
# 1. loading
# ----------------------------------------------------------------------------
KEYWORDS = {"edge_iiotset": ["edge", "iiot"], "ton_iot": ["ton"]}


def find_csv(dataset, csv_path=None):
    """Use --csv if given; else the default path; else any matching CSV found under data/."""
    if csv_path:
        return Path(csv_path)
    default = config.DATASETS[dataset]["csv"]
    default.parent.mkdir(parents=True, exist_ok=True)          # create data/<dataset>/ for the user
    if default.exists():
        return default
    in_folder = sorted(default.parent.glob("*.csv"))
    anywhere = [p for p in sorted(config.DATA_DIR.rglob("*.csv"))
                if any(k in p.name.lower() for k in KEYWORDS[dataset])]
    cands = in_folder or anywhere
    if cands:
        cands.sort(key=lambda p: ("ml" not in p.name.lower(), p.name))   # prefer ML-EdgeIIoT-dataset.csv
        print(f"[load] expected file not found, using: {cands[0]}")
        return cands[0]
    found = sorted(str(p) for p in config.DATA_DIR.rglob("*"))
    raise FileNotFoundError(
        f"\nNo dataset CSV found for '{dataset}'.\n"
        f"Put the file here:  {default}\n"
        f"(the folder {default.parent} now exists)\n"
        f"Files currently inside {config.DATA_DIR}: {found if found else 'NONE'}\n"
        "Tips: unzip the Kaggle download first; use the file ML-EdgeIIoT-dataset.csv "
        "(folder 'Selected dataset for ML and DL'); or pass the path with --csv \"D:\\path\\file.csv\".\n"
        "To test without any download run:  python run_all.py --dataset synthetic --quick")


def load_raw(dataset, csv_path=None, max_samples=None, seed=config.SEED):
    cfg = config.DATASETS[dataset]
    path = find_csv(dataset, csv_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    print(f"[load] {path.name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    if max_samples and len(df) > max_samples:
        frac = max_samples / len(df)
        df = df.groupby(cfg["label_col"], group_keys=False, sort=False).sample(frac=frac, random_state=seed)
        print(f"[load] stratified subsample -> {len(df):,} rows")
    return df


# ----------------------------------------------------------------------------
# 2. cleaning
# ----------------------------------------------------------------------------
def clean(df, cfg):
    n0 = len(df)
    drop = [c for c in cfg["drop_cols"] if c in df.columns]
    df = df.drop(columns=drop)
    df = df.replace([np.inf, -np.inf], np.nan)          # "INF" values
    df = df.dropna()                                    # "NaN" values
    df = df.drop_duplicates()
    df = df.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)   # shuffle
    print(f"[clean] dropped {len(drop)} columns; rows {n0:,} -> {len(df):,} (NaN/INF/duplicates removed)")
    return df


# ----------------------------------------------------------------------------
# 3. column typing
# ----------------------------------------------------------------------------
def split_feature_types(X: pd.DataFrame):
    num_cols, cat_cols = [], []
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(int); num_cols.append(c)
        elif pd.api.types.is_numeric_dtype(X[c]):
            num_cols.append(c)
        else:
            coerced = pd.to_numeric(X[c], errors="coerce")
            if coerced.notna().mean() > 0.95:           # numeric stored as text
                X[c] = coerced.fillna(0); num_cols.append(c)
            else:
                X[c] = X[c].astype(str); cat_cols.append(c)
    print(f"[types] {len(num_cols)} numeric, {len(cat_cols)} categorical features")
    return X, num_cols, cat_cols


# ----------------------------------------------------------------------------
# 5. encoding / scaling (fit on train only)
# ----------------------------------------------------------------------------
def fit_transform_features(Xtr, Xte, num_cols, cat_cols):
    tr_parts, te_parts, names = [], [], []
    enc = None
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr_parts.append(enc.fit_transform(Xtr[cat_cols]))
        te_parts.append(enc.transform(Xte[cat_cols]))
        names += cat_cols
    if num_cols:
        tr_parts.append(Xtr[num_cols].to_numpy(dtype=float))
        te_parts.append(Xte[num_cols].to_numpy(dtype=float))
        names += num_cols
    Atr, Ate = np.hstack(tr_parts), np.hstack(te_parts)

    vt = VarianceThreshold(0.0).fit(Atr)                # remove constant features
    mask = vt.get_support()
    Atr, Ate = Atr[:, mask], Ate[:, mask]
    names = [n for n, m in zip(names, mask) if m]

    scaler = StandardScaler().fit(Atr)
    Atr = np.clip(scaler.transform(Atr), -config.CLIP_VALUE, config.CLIP_VALUE).astype(np.float32)
    Ate = np.clip(scaler.transform(Ate), -config.CLIP_VALUE, config.CLIP_VALUE).astype(np.float32)
    print(f"[features] final feature count: {Atr.shape[1]}")
    return Atr, Ate, names, {"ordinal_encoder": enc, "variance_mask": mask, "scaler": scaler,
                              "cat_cols": cat_cols, "num_cols": num_cols}


# ----------------------------------------------------------------------------
# 6. class imbalance (train only)
# ----------------------------------------------------------------------------
def apply_smote(X, y, target, seed=config.SEED):
    from imblearn.over_sampling import SMOTE
    counts = np.bincount(y)
    strategy = {c: target for c, n in enumerate(counts) if 2 <= n < target}
    if not strategy:
        return X, y
    k = max(1, min(5, min(counts[c] for c in strategy) - 1))
    Xr, yr = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed).fit_resample(X, y)
    print(f"[smote] oversampled {len(strategy)} minority classes to {target:,}: {len(y):,} -> {len(yr):,} train rows")
    return Xr.astype(np.float32), yr


# ----------------------------------------------------------------------------
def save_processed(name, Xtr, ytr, Xte, yte, class_names, feature_names, extra=None, prep=None):
    out = ensure_dir(config.PROCESSED_DIR)
    np.savez_compressed(out / f"{name}.npz", X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte)
    if prep is not None:
        joblib.dump(prep, out / f"{name}_preprocessors.joblib")
    meta = {"dataset": name, "class_names": list(class_names), "feature_names": list(feature_names),
            "n_features": int(Xtr.shape[1]), "n_classes": len(class_names),
            "n_train": int(len(ytr)), "n_test": int(len(yte)),
            "train_class_counts": np.bincount(ytr, minlength=len(class_names)).tolist(),
            "test_class_counts": np.bincount(yte, minlength=len(class_names)).tolist()}
    if extra:
        meta.update(extra)
    save_json(meta, out / f"{name}_meta.json")
    print(f"[save] {out}/{name}.npz   train={len(ytr):,} test={len(yte):,} "
          f"features={Xtr.shape[1]} classes={len(class_names)}")
    return meta


def preprocess(dataset, csv_path=None, max_samples=None, use_smote=True,
               smote_target=config.SMOTE_TARGET, seed=config.SEED):
    cfg = config.DATASETS[dataset]
    df = clean(load_raw(dataset, csv_path, max_samples, seed), cfg)

    label_col = cfg["label_col"]
    y_raw = df[label_col].astype(str)
    X = df.drop(columns=[label_col] + [c for c in cfg["extra_label_cols"] if c in df.columns])

    # drop classes that are too small to stratify / oversample
    vc = y_raw.value_counts()
    keep = vc[vc >= config.MIN_CLASS_SAMPLES].index
    if len(keep) < len(vc):
        print(f"[labels] dropping rare classes: {sorted(set(vc.index) - set(keep))}")
    m = y_raw.isin(keep)
    X, y_raw = X[m].reset_index(drop=True), y_raw[m].reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)
    print("[labels] class distribution:\n" + y_raw.value_counts().to_string())

    X, num_cols, cat_cols = split_feature_types(X)

    Xtr_df, Xte_df, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE,
                                                stratify=y, random_state=seed)
    Xtr, Xte, feat_names, prep = fit_transform_features(Xtr_df, Xte_df, num_cols, cat_cols)
    prep["label_encoder"] = le

    if use_smote:
        Xtr, ytr = apply_smote(Xtr, ytr, smote_target, seed)
    # shuffle train after SMOTE appended synthetic rows at the end
    perm = np.random.RandomState(seed).permutation(len(ytr))
    Xtr, ytr = Xtr[perm], ytr[perm]

    return save_processed(dataset, Xtr, ytr, Xte, yte, class_names, feat_names,
                          extra={"smote": use_smote, "max_samples": max_samples}, prep=prep)


def make_synthetic(n_samples=60_000, n_features=40, n_classes=10, seed=config.SEED):
    """Synthetic imbalanced multi-class data for testing the full pipeline without downloads."""
    weights = np.linspace(3, 1, n_classes); weights /= weights.sum()
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=24,
                               n_redundant=6, n_classes=n_classes, n_clusters_per_class=1,
                               weights=weights, class_sep=1.6, random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    Xtr = np.clip(sc.transform(Xtr), -10, 10).astype(np.float32)
    Xte = np.clip(sc.transform(Xte), -10, 10).astype(np.float32)
    return save_processed("synthetic", Xtr, ytr.astype(np.int64), Xte, yte.astype(np.int64),
                          [f"class_{i}" for i in range(n_classes)],
                          [f"f{i}" for i in range(n_features)], prep={"scaler": sc})


def load_processed(dataset):
    """Returns dict(X_train, y_train, X_test, y_test, class_names, feature_names, n_features, n_classes)."""
    p = config.PROCESSED_DIR / f"{dataset}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run: python data_preprocessing.py --dataset {dataset}")
    d = np.load(p)
    meta = load_json(config.PROCESSED_DIR / f"{dataset}_meta.json")
    return {"X_train": d["X_train"].astype(np.float32), "y_train": d["y_train"].astype(np.int64),
            "X_test": d["X_test"].astype(np.float32), "y_test": d["y_test"].astype(np.int64),
            "class_names": meta["class_names"], "feature_names": meta["feature_names"],
            "n_features": meta["n_features"], "n_classes": meta["n_classes"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["edge_iiotset", "ton_iot", "synthetic"], default="edge_iiotset")
    ap.add_argument("--csv", default=None, help="override CSV path")
    ap.add_argument("--max-samples", type=int, default=None, help="stratified subsample size (for laptops)")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--smote-target", type=int, default=config.SMOTE_TARGET)
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    set_seed(a.seed)
    if a.dataset == "synthetic":
        make_synthetic()
    else:
        preprocess(a.dataset, a.csv, a.max_samples, not a.no_smote, a.smote_target, a.seed)
