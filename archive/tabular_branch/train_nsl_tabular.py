"""Huấn luyện mô hình Hybrid IDS trên dữ liệu bảng NSL-KDD (KDDTrain+).
Mục tiêu: tối đa hóa accuracy trên KDDTest+ và KDDTest-21, giảm overfitting.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.bundle import save_bundle, normal_baseline
from ids_core.drift import build_profile, score_profile as make_score_profile
from ids_core.data import read_records, add_targets, features_only
from ids_core.features import log1p_nonneg

NSL_TRAIN = ROOT / "dataset" / "train" / "KDDTrain+.txt"
OUT_PATH = C.MODEL_DIR / "system_traffic_ids_nsl.joblib"
METRIC_PATH = C.METRIC_DIR / "nsl_tabular_metrics.json"
SEED = C.SEED
CLASSES_5 = ["normal", "DoS", "Probe", "R2L", "U2R"]
N_ITER = 300
MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 20
LR = 0.03
L2_REG = 0.1


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def load_nsl_train() -> pd.DataFrame:
    print(f"[*] Đọc dữ liệu bảng NSL-KDD train: {NSL_TRAIN.name}")
    df = add_targets(read_records(NSL_TRAIN))
    print(f"    -> {len(df):,} records | {df['category'].value_counts().to_dict()}")
    return df


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    heavy = Pipeline([
        ("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("heavy", heavy, num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def train_model(df: pd.DataFrame):
    features = list(C.FEATURES)
    cat_cols = list(C.CATEGORICAL)
    num_cols = [c for c in features if c not in cat_cols]

    X = df[features]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"[*] Huấn luyện: {len(X_train):,} | Kiểm tra trong: {len(X_test):,}")

    preprocessor = build_preprocessor(num_cols, cat_cols)
    model = Pipeline([
        ("pre", preprocessor),
        ("clf", HistGradientBoostingClassifier(
            max_iter=N_ITER,
            max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            learning_rate=LR,
            l2_regularization=L2_REG,
            random_state=SEED,
            class_weight="balanced",
        )),
    ])

    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"[*] Huấn luyện xong trong {time.time() - t0:.1f}s")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100.0
    macro = f1_score(y_test, y_pred, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
    weighted = f1_score(y_test, y_pred, labels=CLASSES_5, average="weighted", zero_division=0) * 100.0
    print(f"  [Direct predict] Accuracy: {acc:.2f}% | Macro F1: {macro:.2f}% | Weighted F1: {weighted:.2f}%")

    normal_idx = list(model.named_steps["clf"].classes_).index("normal")
    classes = list(model.named_steps["clf"].classes_)
    proba = model.predict_proba(X_test)
    attack_scores = 1.0 - proba[:, normal_idx]
    attack_idx = [i for i in range(len(classes)) if i != normal_idx]
    best_attack = np.array(classes)[attack_idx][proba[:, attack_idx].argmax(axis=1)]
    y_test_bin = (y_test != "normal").astype(int)
    normal_mask = y_test_bin == 0
    n_normal = int(normal_mask.sum())

    def metrics_at(thr: float):
        alert = attack_scores >= thr
        cat = np.where(alert, best_attack, "normal")
        acc5 = accuracy_score(y_test, cat) * 100.0
        macro = f1_score(y_test, cat, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
        yp_bin = np.where(alert, "Attack", "Normal")
        fpr = float(((normal_mask) & (yp_bin == "Attack")).sum()) / max(n_normal, 1) * 100.0
        return acc5, macro, fpr

    candidate_thrs = [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05,
                      0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9]
    results_thr = [(t,) + metrics_at(t) for t in candidate_thrs]
    qualified = [r for r in results_thr if r[1] >= 75.0]
    if qualified:
        chosen = min(qualified, key=lambda r: r[3])
    else:
        chosen = max(results_thr, key=lambda r: r[1])
    chosen_thr = float(chosen[0])
    chosen_acc5, chosen_macro, chosen_fpr = chosen[1], chosen[2], chosen[3]
    print(f"  [Threshold scan] Chọn ngưỡng = {chosen_thr:.4f} | acc5={chosen_acc5:.2f}% | macro={chosen_macro:.2f}% | FPR={chosen_fpr:.2f}%")

    train_normal = X_train.loc[y_train == "normal"]
    input_profile = build_profile(train_normal[features], num_cols, cat_cols)
    score_profile = make_score_profile(attack_scores)
    baseline = normal_baseline(train_normal)

    metrics = {
        "classes": CLASSES_5,
        "chosen_threshold": float(chosen_thr),
        "holdout_accuracy_direct": round(float(acc), 4),
        "holdout_macro_f1_direct": round(float(macro), 4),
        "holdout_weighted_f1_direct": round(float(weighted), 4),
        "holdout_accuracy_thresholded": round(float(chosen_acc5), 4),
        "holdout_fpr_at_chosen": round(float(chosen_fpr), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "source_files": ["KDDTrain+.txt (NSL-KDD tabular only, sạch)"],
        "label_distribution": {k: int(v) for k, v in df["category"].value_counts().items()},
    }

    bundle = {
        "model": model,
        "threshold": float(chosen_thr),
        "policy": "fpr_budget_1pct",
        "classes": CLASSES_5,
        "features": features,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "input_profile": input_profile,
        "score_profile": score_profile,
        "normal_baseline": baseline,
        "metrics": metrics,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "NSL-KDD KDDTrain+ tabular only",
    }
    joblib.dump(bundle, OUT_PATH, compress=3)
    METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRIC_PATH.write_text(json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Bundle: {OUT_PATH}")
    print(f"[OK] Metrics: {METRIC_PATH}")
    return bundle, model


def evaluate_on(bundle: dict, model, data_path: Path, name: str) -> dict:
    print(f"\n{'=' * 85}")
    print(f"ĐÁNH GIÁ TRÊN: {name} ({data_path.name})")
    print(f"{'=' * 85}")
    df = add_targets(read_records(data_path))
    y_true_5 = df["category"].to_numpy()

    y_pred_direct = model.predict(features_only(df))
    acc_direct = accuracy_score(y_true_5, y_pred_direct) * 100.0
    macro_direct = f1_score(y_true_5, y_pred_direct, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
    weighted_direct = f1_score(y_true_5, y_pred_direct, labels=CLASSES_5, average="weighted", zero_division=0) * 100.0
    print(f"  [Direct predict] 5-class accuracy : {acc_direct:.2f}% | Macro F1: {macro_direct:.2f}% | Weighted F1: {weighted_direct:.2f}%")
    print(classification_report(y_true_5, y_pred_direct, labels=CLASSES_5, zero_division=0))

    return {
        "dataset": name,
        "samples": int(len(df)),
        "acc_5class": round(float(acc_direct), 2),
        "macro_f1": round(float(macro_direct), 2),
        "weighted_f1": round(float(weighted_direct), 2),
    }


def main() -> None:
    C.ensure_dirs()
    t0 = time.time()

    df = load_nsl_train()
    bundle, model = train_model(df)

    results = []
    for key, label in (("test", "KDDTest+"), ("test21", "KDDTest-21")):
        path = ROOT / "dataset" / "test" / ({"test": "KDDTest+.txt", "test21": "KDDTest-21.txt"}[key])
        if path.exists():
            results.append(evaluate_on(bundle, model, path, label))
        else:
            print(f"[!] Không tìm thấy {path}")

    print(f"\n{'=' * 85}")
    print("TỔNG KẾT TỔNG QUÁT HÓA")
    print(f"{'=' * 85}")
    for r in results:
        flag = "✅" if r["acc_5class"] >= 90 else "❌"
        print(f"  {flag} {r['dataset']:<14}: 5-class acc = {r['acc_5class']:>6.2f}% | "
              f"macro F1 = {r['macro_f1']:>6.2f}%")

    print(f"\nTổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
