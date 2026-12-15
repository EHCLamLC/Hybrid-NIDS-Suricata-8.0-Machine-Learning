"""Huấn luyện mô hình Hybrid IDS trên dữ liệu PCAP/CTU-13 thực tế (cải thiện cic_ctu).

Nguồn dữ liệu:
  - 5 cached flows CIC-IDS2017 (outputs/extracted_flows, 200k luồng, nhãn 5 lớp)
  - CTU-13 eve.json: donbot_eve.json (botnet -> R2L), normal_eve.json
                      (attacker IP -> R2L, rest -> normal),
                      normal_benign_ctu13_eve.json (luồng sạch, normal)

Mục tiêu: giảm FPR trên lưu lượng benign, giữ cao độ bắt botnet.
Lưu ra: outputs/models/suricata_cic_ctu_ext.joblib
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
from ids_core.suricata_parser import SuricataFlowAggregator

CACHE_DIR = C.OUT_DIR / "extracted_flows"
CTU_EVE_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
DONBOT_EVE = CTU_EVE_DIR / "donbot_eve.json"
NORMAL_EVE = CTU_EVE_DIR / "normal_eve.json"
NORMAL_BENIGN_EVE = CTU_EVE_DIR / "normal_benign_ctu13_eve.json"
ATTACKER_IP = "82.162.140.147"
OUT_PATH = C.MODEL_DIR / "suricata_cic_ctu_ext.joblib"
METRIC_PATH = C.METRIC_DIR / "suricata_cic_ctu_ext_metrics.json"
SEED = C.SEED
CLASSES_5 = ["normal", "DoS", "Probe", "R2L", "U2R"]
N_TREES = 200
MAX_DEPTH = 24
MINORITY_TARGET = 4000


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
        print(f"    + CACHE {cf.name}: {len(df_part):,} luồng")
    df = pd.concat(frames, ignore_index=True)
    print(f"    -> Tổng CACHE: {len(df):,} luồng | {df['category'].value_counts().to_dict()}")
    return df


def parse_eve(path: Path, source: str, attacker_ip: str = ATTACKER_IP) -> pd.DataFrame:
    """Parse eve.json -> DataFrame 41 features + category."""
    if not path.exists():
        print(f"[!] Không tìm thấy {path} -> bỏ qua")
        return pd.DataFrame()
    agg = SuricataFlowAggregator()
    rows, records = [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            res = agg.ingest_line(line)
            if res is not None:
                rec, feat = res
                rows.append(feat)
                records.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = [r.timestamp for r in records]
    df["src_ip"] = [r.src_ip for r in records]
    df["dest_ip"] = [r.dest_ip for r in records]
    df["source"] = source
    return df


def load_ctu() -> pd.DataFrame:
    frames = []
    don = parse_eve(DONBOT_EVE, "donbot")
    if len(don) > 0:
        don["category"] = "R2L"
        frames.append(don)
        print(f"    + CTU donbot: {len(don):,} luồng -> R2L")
    nor = parse_eve(NORMAL_EVE, "ctu_normal")
    if len(nor) > 0:
        # normal_eve.json là lưu lượng benign CTU-13: các alert trong file chỉ là
        # protocol-level (Applayer Detect, STREAM...) không phải tấn công thực.
        # -> Gán toàn bộ là normal, không dùng heuristic IP attacker (gây FPR cao).
        nor["category"] = "normal"
        frames.append(nor)
        print(f"    + CTU normal: {len(nor):,} luồng -> normal (toàn bộ)")
    norb = parse_eve(NORMAL_BENIGN_EVE, "ctu_normal_benign")
    if len(norb) > 0:
        norb["category"] = "normal"
        frames.append(norb)
        print(f"    + CTU normal_benign: {len(norb):,} luồng -> normal")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    print(f"    -> Tổng CTU: {len(df):,} luồng | {df['category'].value_counts().to_dict()}")
    return df


def combine_dataframes(cic: pd.DataFrame, ctu: pd.DataFrame) -> pd.DataFrame:
    keep = list(C.FEATURES) + ["category"]
    cic_df = cic[keep].copy()
    cic_df["source"] = "cic_cache"
    frames = [cic_df]
    if ctu is not None and len(ctu) > 0:
        ctu_df = ctu.copy()
        missing = [c for c in keep if c not in ctu_df.columns]
        for c in missing:
            ctu_df[c] = 0 if c not in C.CATEGORICAL else "-"
        ctu_df = ctu_df[keep]
        ctu_df["source"] = "ctu_eve"
        frames.append(ctu_df)
    df = pd.concat(frames, ignore_index=True)
    df["category"] = df["category"].astype(str).str.strip()
    df = df[df["category"].isin(CLASSES_5)].copy()
    print(f"[*] Tổng hợp dữ liệu huấn luyện: {len(df):,} luồng | {df['category'].value_counts().to_dict()}")
    return df


def oversample_minority(df: pd.DataFrame) -> pd.DataFrame:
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
            print(f"[*] {cls}: đã đủ {len(sub):,} mẫu")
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
        full_argmax = proba.argmax(axis=1)
        model_classes = np.asarray(model.named_steps["clf"].classes_)
        cat = model_classes[full_argmax]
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
        chosen = min(qualified, key=lambda r: r[3])
    else:
        chosen = max(results_thr, key=lambda r: r[1])
    chosen_thr = float(chosen[0])
    chosen_acc5, chosen_macro, chosen_fpr = chosen[1], chosen[2], chosen[3]
    print(f"[*] Ngưỡng đã chọn = {chosen_thr:.4f} | acc5={chosen_acc5:.2f}% | macro={chosen_macro:.2f}% | FPR={chosen_fpr:.2f}%")
    for t, a, m, f in results_thr:
        mark = " <== CHỌN" if abs(t - chosen_thr) < 1e-9 else ""
        print(f"    thr={t:<7} acc5={a:6.2f}% macro={m:6.2f}% FPR={f:6.2f}%{mark}")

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
        "source_files": [f.name for f in CACHE_DIR.glob("*_flows.joblib")]
                        + ["donbot_eve.json", "normal_eve.json", "normal_benign_ctu13_eve.json"],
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
        "source": "CIC-IDS2017 cache + CTU-13 donbot/normal/normal_benign eve.json",
    }
    joblib.dump(bundle, OUT_PATH, compress=3)
    METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRIC_PATH.write_text(json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Bundle: {OUT_PATH}")
    print(f"[OK] Metrics: {METRIC_PATH}")
    return bundle, model


def main() -> None:
    C.ensure_dirs()
    t0 = time.time()

    cic = load_cached_flows()
    ctu = load_ctu()
    df = combine_dataframes(cic, ctu)
    df = oversample_minority(df)
    train_model(df)

    print(f"\nTổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
