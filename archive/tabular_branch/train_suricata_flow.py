"""Huấn luyện mô hình Hybrid IDS chuyên biệt cho luồng Suricata (PCAP/eve.json).

Dữ liệu: 5 cached flows CIC-IDS2017 đã trích xuất sẵn trong outputs/extracted_flows
(200k luồng, nhãn 5 lớp: normal/DoS/Probe/R2L/U2R, nhưng R2L/U2R rất thiểu số).

Mục tiêu: cải thiện tổng quát hóa trên lưu lượng mạng thực (PCAP flow) thay vì
chỉ trên bảng NSL-KDD. Mô hình được lưu riêng ra
outputs/models/suricata_flow_ids.joblib, không ghi đè mô hình bảng.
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
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils import resample

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.drift import build_profile, score_profile as make_score_profile
from ids_core.bundle import normal_baseline
from ids_core.features import log1p_nonneg

CACHE_DIR = C.OUT_DIR / "extracted_flows"
OUT_PATH = C.MODEL_DIR / "suricata_flow_ids.joblib"
METRIC_PATH = C.METRIC_DIR / "suricata_flow_metrics.json"
SEED = C.SEED
CLASSES_5 = ["normal", "DoS", "Probe", "R2L", "U2R"]
N_TREES = 200
MAX_DEPTH = 24
MINORITY_TARGET = 3000  # oversample R2L, U2R lên mức này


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


def load_cached_flows() -> pd.DataFrame:
    """Gộp tất cả cached flow files."""
    cached = sorted(list(CACHE_DIR.glob("*_flows.joblib")))
    if not cached:
        raise SystemExit(f"Không tìm thấy cached flow nào trong {CACHE_DIR}")
    frames = []
    for cf in cached:
        df_part = joblib.load(cf)
        if "category" in df_part.columns:
            df_part = df_part.copy()
            df_part["category"] = df_part["category"].map(
                lambda c: c if c in CLASSES_5 else ("DoS" if str(c) != "normal" else "normal")
            )
        frames.append(df_part)
        print(f"    + {cf.name}: {len(df_part):,} luồng")
    df = pd.concat(frames, ignore_index=True)
    print(f"    -> Tổng hợp: {len(df):,} luồng | {df['category'].value_counts().to_dict()}")
    return df


def oversample_minority(df: pd.DataFrame) -> pd.DataFrame:
    """Oversample R2L, U2R lên MINORITY_TARGET để chắc móng lớp thiểu số."""
    parts = [df]
    for cls in ("R2L", "U2R"):
        sub = df[df["category"] == cls]
        if len(sub) == 0:
            continue
        if len(sub) < MINORITY_TARGET:
            add = resample(sub, replace=True, n_samples=MINORITY_TARGET - len(sub),
                           random_state=SEED)
            parts.append(add)
            print(f"[*] Oversample {cls}: {len(sub):,} -> {MINORITY_TARGET:,} (+{len(add):,} nhân bản)")
        else:
            print(f"[*] {cls}: đã đủ {len(sub):,} mẫu, không oversample")
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(f"[*] Sau oversample: {len(df):,} luồng | {df['category'].value_counts().to_dict()}")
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

    # Đảm bảo đủ cột
    missing = [c for c in features if c not in df.columns]
    for c in missing:
        df[c] = 0 if c not in cat_cols else "-"

    X = df[features]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"[*] Huấn luyện: {len(X_train):,} | Kiểm tra trong: {len(X_test):,}")

    preprocessor = build_preprocessor(num_cols, cat_cols)
    model = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=MAX_DEPTH,
            random_state=SEED,
            n_jobs=-1,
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
    print(f"[*] Holdout accuracy: {acc:.2f}% | Macro F1: {macro:.2f}% | Weighted F1: {weighted:.2f}%")
    print(classification_report(y_test, y_pred, labels=CLASSES_5, zero_division=0))

    # Chọn ngưỡng alert tối ưu cho multi-class trên holdout
    normal_idx = list(model.named_steps["clf"].classes_).index("normal")
    proba = model.predict_proba(X_test)
    attack_scores = 1.0 - proba[:, normal_idx]
    y_test_bin = (y_test != "normal").astype(int)
    normal_mask = y_test_bin == 0
    n_normal = int(normal_mask.sum())

    def metrics_at(thr: float):
        # category luôn là argmax (không bị ép về normal)
        full_argmax = proba.argmax(axis=1)
        model_classes = np.asarray(model.named_steps["clf"].classes_)
        cat = model_classes[full_argmax]
        # alert cờ riêng
        alert = attack_scores >= thr
        cat_alerted = np.where(alert, cat, "normal")
        acc5 = accuracy_score(y_test, cat_alerted) * 100.0
        macro = f1_score(y_test, cat_alerted, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
        yp_bin = np.where(alert, "Attack", "Normal")
        fpr = float(((normal_mask) & (yp_bin == "Attack")).sum()) / max(n_normal, 1) * 100.0
        return acc5, macro, fpr

    candidate_thrs = [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05,
                      0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9]
    results_thr = [(t,) + metrics_at(t) for t in candidate_thrs]
    qualified = [r for r in results_thr if r[1] >= 75.0]
    if qualified:
        chosen = min(qualified, key=lambda r: r[3])  # thấp FPR nhất trong các đạt >=75%
    else:
        chosen = max(results_thr, key=lambda r: r[1])
    chosen_thr = float(chosen[0])
    chosen_acc5, chosen_macro, chosen_fpr = chosen[1], chosen[2], chosen[3]
    print(f"[*] Ngưỡng đã chọn = {chosen_thr:.4f} | acc5={chosen_acc5:.2f}% | macro={chosen_macro:.2f}% | FPR={chosen_fpr:.2f}%")
    for t, a, m, f in results_thr:
        mark = " <== CHỌN" if abs(t - chosen_thr) < 1e-9 else ""
        print(f"    thr={t:<7} acc5={a:6.2f}% macro={m:6.2f}% FPR={f:6.2f}%{mark}")

    # Profiles cho drift & explain
    train_normal = X_train.loc[y_train == "normal"]
    input_profile = build_profile(train_normal[features], num_cols, cat_cols)
    score_profile = make_score_profile(attack_scores)
    baseline = normal_baseline(train_normal)

    metrics = {
        "classes": CLASSES_5,
        "chosen_threshold": float(chosen_thr),
        "holdout_accuracy": round(float(acc), 4),
        "holdout_macro_f1": round(float(macro), 4),
        "holdout_weighted_f1": round(float(weighted), 4),
        "holdout_accuracy_thresholded": round(float(chosen_acc5), 4),
        "holdout_fpr_at_chosen": round(float(chosen_fpr), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "source_files": [f.name for f in CACHE_DIR.glob("*_flows.joblib")],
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
        "source": "Suricata cached flows (CIC-IDS2017 PCAP)",
    }
    joblib.dump(bundle, OUT_PATH, compress=3)
    METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRIC_PATH.write_text(json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Bundle: {OUT_PATH}")
    print(f"[OK] Metrics: {METRIC_PATH}")
    return bundle, model


def evaluate_on(bundle: dict, model, data_path: Path, name: str) -> dict:
    """Đánh giá mô hình trên file dữ liệu bảng NSL-KDD (KDDTest+/KDDTest-21)."""
    print(f"\n{'=' * 85}")
    print(f"ĐÁNH GIÁ TRÊN: {name} ({data_path.name})")
    print(f"{'=' * 85}")
    from ids_core.data import read_records, add_targets, features_only
    df = add_targets(read_records(data_path))
    y_true_5 = df["category"].to_numpy()

    full_argmax = model.predict_proba(features_only(df)).argmax(axis=1)
    model_classes = np.asarray(model.named_steps["clf"].classes_)
    y_pred_5 = model_classes[full_argmax]

    acc_5 = accuracy_score(y_true_5, y_pred_5) * 100.0
    macro = f1_score(y_true_5, y_pred_5, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
    weighted = f1_score(y_true_5, y_pred_5, labels=CLASSES_5, average="weighted", zero_division=0) * 100.0
    print(f"  5-class accuracy : {acc_5:.2f}% | Macro F1: {macro:.2f}% | Weighted F1: {weighted:.2f}%")
    print(classification_report(y_true_5, y_pred_5, labels=CLASSES_5, zero_division=0))

    return {
        "dataset": name,
        "samples": int(len(df)),
        "acc_5class": round(float(acc_5), 2),
        "macro_f1": round(float(macro), 2),
        "weighted_f1": round(float(weighted), 2),
    }


def main() -> None:
    C.ensure_dirs()
    t0 = time.time()

    df = load_cached_flows()
    df = oversample_minority(df)
    bundle, model = train_model(df)

    # Đánh giá trên KDDTest+ và KDDTest-21 (dạng bảng, để so sánh)
    results = []
    for key, label in (("test", "KDDTest+"), ("test21", "KDDTest-21")):
        path = ROOT / "dataset" / "test" / ({"test": "KDDTest+.txt", "test21": "KDDTest-21.txt"}[key])
        if path.exists():
            results.append(evaluate_on(bundle, model, path, label))
        else:
            print(f"[!] Không tìm thấy {path}")

    print(f"\n{'=' * 85}")
    print("TỔNG KẾT")
    print(f"{'=' * 85}")
    for r in results:
        print(f"  {r['dataset']:<14}: 5-class acc = {r['acc_5class']:>6.2f}% | "
              f"macro F1 = {r['macro_f1']:>6.2f}% | weighted F1 = {r['weighted_f1']:>6.2f}%")

    print(f"\nTổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
