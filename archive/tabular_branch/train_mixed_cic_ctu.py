"""Train a mixed CIC-IDS2017 + CTU-13 model and save it as a separate bundle.

The original ``outputs/models/system_traffic_ids.joblib`` is left untouched.
CTU-13 flows are labelled as follows:
  * Donbot capture (2011-08-16): every flow is an attack, category R2L (botnet).
  * Normal capture (2011-08-17): flows from/to 82.162.140.147 are R2L (the RDP
    brute-force seen in the CTU-13 Scenario 10 log); everything else is normal.

Usage:
    python 1_training/train_mixed_cic_ctu.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.bundle import normal_baseline
from ids_core.drift import build_profile, score_profile as make_score_profile
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_EVE_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
DONBOT_EVE = CTU_EVE_DIR / "donbot_eve.json"
NORMAL_EVE = CTU_EVE_DIR / "normal_eve.json"
ATTACKER_IP = "82.162.140.147"
OUT_PATH = C.MODEL_DIR / "system_traffic_ids_cic_ctu.joblib"
METRIC_PATH = C.METRIC_DIR / "ctu13_mixed_metrics.json"
FPR_BUDGETS = (0.01, 0.05)
SEED = C.SEED


def jsonable(obj):
    """Convert numpy types from sklearn reports into plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def load_cic() -> pd.DataFrame:
    frames = [joblib.load(f) for f in sorted((C.OUT_DIR / "extracted_flows").glob("*_flows.joblib"))]
    if not frames:
        raise SystemExit("No CIC-IDS2017 flow cache found in outputs/extracted_flows")
    df = pd.concat(frames, ignore_index=True)
    # Đảm bảo đủ 41 cột NSL-KDD (cache cũ có thể thiếu các cột content-based)
    for c in C.FEATURES:
        if c not in df.columns:
            df[c] = 0 if c in [x for x in C.FEATURES if x not in C.CATEGORICAL] else "-"
    df["y"] = (df["category"] != "normal").astype(int)
    return df


def parse_eve(path: Path, source: str) -> pd.DataFrame:
    agg = SuricataFlowAggregator()
    rows, records = [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            res = agg.ingest_line(line)
            if res is not None:
                rec, feat = res
                rows.append(feat)
                records.append(rec)
    df = pd.DataFrame(rows)
    df["timestamp"] = [r.timestamp for r in records]
    df["src_ip"] = [r.src_ip for r in records]
    df["dest_ip"] = [r.dest_ip for r in records]
    df["dest_port"] = [r.dest_port for r in records]
    df["source"] = source
    return df


def load_ctu() -> pd.DataFrame:
    don = parse_eve(DONBOT_EVE, "Donbot")
    nor = parse_eve(NORMAL_EVE, "Normal")
    don["category"] = "R2L"
    nor["category"] = np.where(
        (nor["src_ip"] == ATTACKER_IP) | (nor["dest_ip"] == ATTACKER_IP), "R2L", "normal"
    )
    df = pd.concat([don, nor], ignore_index=True)
    df["y"] = (df["category"] != "normal").astype(int)
    df["group"] = np.select(
        [
            df["source"] == "Donbot",
            (df["source"] == "Normal") & (df["category"] != "normal"),
        ],
        ["donbot_attack", "normal_attack"],
        default="normal_benign",
    )
    return df


def time_split(df: pd.DataFrame, frac: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.sort_values("timestamp").reset_index(drop=True)
    cut = int(len(d) * frac)
    return d.iloc[:cut].copy(), d.iloc[cut:].copy()


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def make_model(num_cols: list[str], cat_cols: list[str], n_trees: int = 150) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(num_cols, cat_cols)),
            ("clf", RandomForestClassifier(
                n_estimators=n_trees, max_depth=20, random_state=SEED, n_jobs=-1
            )),
        ]
    )


def attack_scores(model: Pipeline, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    classes = list(model.named_steps["clf"].classes_)
    normal_idx = classes.index("normal")
    proba = model.predict_proba(df[features])
    return 1.0 - proba[:, normal_idx]


def thresholded_predict(
    model: Pipeline, df: pd.DataFrame, features: list[str], threshold: float
) -> np.ndarray:
    """Apply the binary alert threshold, then keep the most likely class."""
    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])
    proba = model.predict_proba(df[features])
    pred = classes[np.argmax(proba, axis=1)].copy()
    pred[(1.0 - proba[:, normal_idx]) < threshold] = "normal"
    return pred


def binary_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "threshold": float(threshold),
        "n": int(len(y)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "balanced_accuracy": float((recall + (1 - fpr)) / 2),
        "recall": float(recall),
        "fpr": float(fpr),
        "precision": float(precision),
        "f1": float(f1),
    }


def cross_validated_fpr(benign_scores: np.ndarray, threshold_fn, folds: int = 5) -> float:
    idx = np.random.RandomState(SEED).permutation(len(benign_scores))
    parts = np.array_split(idx, folds)
    rates = []
    for i in range(folds):
        cal = np.concatenate([parts[j] for j in range(folds) if j != i])
        test = parts[i]
        thr = threshold_fn(benign_scores[cal])
        rates.append(float((benign_scores[test] >= thr).mean()))
    return float(np.mean(rates))


def main() -> None:
    C.ensure_dirs()
    t0 = time.time()

    print("=" * 78)
    print(" HUẤN LUYỆN LẠI: CIC-IDS2017 + CTU-13 (Botnet-47 Donbot + Botnet-50 Normal)")
    print("=" * 78)

    cic = load_cic()
    ctu = load_ctu()
    print(f"  CIC-IDS2017: {len(cic):,} luồng | {cic['category'].value_counts().to_dict()}")
    print(f"  CTU-13     : {len(ctu):,} luồng | {ctu['category'].value_counts().to_dict()}")

    cic_train, cic_test = train_test_split(
        cic, test_size=0.25, random_state=SEED, stratify=cic["y"]
    )
    don_train, don_test = time_split(ctu.loc[ctu["source"] == "Donbot"], frac=0.70)
    nor_train, nor_test = time_split(ctu.loc[ctu["source"] == "Normal"], frac=0.70)
    ctu_train = pd.concat([don_train, nor_train], ignore_index=True)
    ctu_test = pd.concat([don_test, nor_test], ignore_index=True)
    print(f"  Train: CIC {len(cic_train):,} + CTU {len(ctu_train):,} = {len(cic_train) + len(ctu_train):,}")
    print(f"  Test : CIC {len(cic_test):,} + CTU {len(ctu_test):,} = {len(cic_test) + len(ctu_test):,}")
    print("  CTU test groups:", ctu_test.groupby("group").size().to_dict())

    features = list(C.FEATURES)
    missing = [c for c in features if c not in cic.columns or c not in ctu.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")
    cat_cols = list(C.CATEGORICAL)
    num_cols = [c for c in features if c not in cat_cols]

    train_df = pd.concat([cic_train, ctu_train], ignore_index=True)
    model = make_model(num_cols, cat_cols)
    t_train = time.time()
    model.fit(train_df[features], train_df["category"])
    print(f"  Huấn luyện xong trong {time.time() - t_train:.1f}s")

    ctu_train_benign = ctu_train.loc[ctu_train["category"] == "normal"]
    all_benign = ctu.loc[ctu["category"] == "normal"]
    test_benign = ctu_test.loc[ctu_test["category"] == "normal"]
    train_benign_scores = attack_scores(model, ctu_train_benign, features)
    all_benign_scores = attack_scores(model, all_benign, features)
    test_benign_scores = attack_scores(model, test_benign, features)

    thresholds = {}
    for budget in FPR_BUDGETS:
        q = 1.0 - budget
        thresholds[f"fpr_{int(budget * 100)}pct"] = float(np.quantile(all_benign_scores, q))
    thresholds["train_only_1pct"] = float(np.quantile(train_benign_scores, 0.99))
    benign_max = float(np.max(all_benign_scores))
    thresholds["zero_fpr_margin"] = float(np.ceil((benign_max + 0.005) * 100.0) / 100.0)

    print("\n  Ngưỡng đề xuất (calibrate trên benign của chính capture normal):")
    for name, thr in thresholds.items():
        print(f"    {name:<20} = {thr:.4f}")

    ctu_test_scores = attack_scores(model, ctu_test, features)
    cic_test_scores = attack_scores(model, cic_test, features)
    ctu_y = ctu_test["y"].to_numpy()
    cic_y = cic_test["y"].to_numpy()

    print("\n  ĐÁNH GIÁ TRÊN 30% CTU-13 GIỮ LẠI:")
    print(f"    {'ngưỡng':<20} {'acc':>7} {'bal_acc':>8} {'recall':>7} {'fpr':>7} {'prec':>7} {'f1':>7} {'auc':>7}")
    report = {}
    budget_by_name = {f"fpr_{int(b * 100)}pct": b for b in FPR_BUDGETS}
    for name, thr in thresholds.items():
        m = binary_metrics(ctu_y, ctu_test_scores, thr)
        m["auc"] = float(roc_auc_score(ctu_y, ctu_test_scores))
        m["test_fpr_benign"] = float((test_benign_scores >= thr).mean())
        m["cv_fpr_all_benign"] = (
            cross_validated_fpr(
                all_benign_scores,
                lambda cal, b=budget_by_name[name]: np.quantile(cal, 1.0 - b),
            )
            if name in budget_by_name else None
        )
        report[name] = m
        print(f"    {name:<20} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
              f"{m['recall']:>7.4f} {m['fpr']:>7.4f} {m['precision']:>7.4f} {m['f1']:>7.4f} {m['auc']:>7.4f}")

    chosen_name = "zero_fpr_margin"
    chosen_thr = thresholds[chosen_name]
    print(f"\n  CHI TIẾT THEO NHÓM (ngưỡng {chosen_name} = {chosen_thr:.4f}):")
    for group, d in ctu_test.groupby("group"):
        s = attack_scores(model, d, features)
        y = d["y"].to_numpy()
        if group == "normal_benign":
            print(f"    {group:<16} n={len(d):>5,} | FPR={(s >= chosen_thr).mean():.4f}")
        else:
            print(f"    {group:<16} n={len(d):>5,} | recall={(s >= chosen_thr).mean():.4f}")

    print("\n  CIC-IDS2017 HOLDOUT (25%) TẠI CÙNG NGƯỠNG:")
    for name, thr in thresholds.items():
        m = binary_metrics(cic_y, cic_test_scores, thr)
        report[f"cic_holdout_{name}"] = m
        print(f"    {name:<20} acc={m['accuracy']:.4f} recall={m['recall']:.4f} "
              f"fpr={m['fpr']:.4f} f1={m['f1']:.4f}")

    classes = list(model.named_steps["clf"].classes_)
    cic_pred = thresholded_predict(model, cic_test, features, chosen_thr)
    ctu_pred = thresholded_predict(model, ctu_test, features, chosen_thr)
    cic_cls = classification_report(
        cic_test["category"], cic_pred, labels=classes, output_dict=True, zero_division=0
    )
    ctu_cls = classification_report(
        ctu_test["category"], ctu_pred, labels=classes, output_dict=True, zero_division=0
    )
    cic_cm = confusion_matrix(cic_test["category"], cic_pred, labels=classes).astype(int).tolist()
    ctu_cm = confusion_matrix(ctu_test["category"], ctu_pred, labels=classes).astype(int).tolist()

    print(f"\n  CIC-IDS2017 HOLDOUT — PER-CLASS TẠI NGƯỠNG {chosen_thr:.4f}:")
    print(f"    {'class':<8} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>9}")
    for cls in classes:
        r = cic_cls[cls]
        print(f"    {cls:<8} {r['precision']:>10.4f} {r['recall']:>8.4f} "
              f"{r['f1-score']:>8.4f} {int(r['support']):>9,}")
    macro = cic_cls["macro avg"]
    print(f"    {'macro':<8} {macro['precision']:>10.4f} {macro['recall']:>8.4f} "
          f"{macro['f1-score']:>8.4f} {int(macro['support']):>9,}")

    print(f"\n  CTU-13 TEST — PER-CLASS TẠI NGƯỠNG {chosen_thr:.4f} (chỉ có R2L + normal):")
    for cls in classes:
        r = ctu_cls[cls]
        print(f"    {cls:<8} precision={r['precision']:.4f} recall={r['recall']:.4f} "
              f"f1={r['f1-score']:.4f} support={int(r['support']):,}")

    ref_df = pd.concat(
        [
            cic_train.loc[cic_train["category"] == "normal"].sample(
                n=min(20000, int((cic_train["category"] == "normal").sum())), random_state=SEED
            ),
            ctu_train.loc[ctu_train["category"] == "normal"],
        ],
        ignore_index=True,
    )
    ref_scores = attack_scores(model, ref_df, features)

    bundle = {
        "model": model,
        "threshold": float(chosen_thr),
        "policy": "ctu13_zero_fpr_margin",
        "classes": classes,
        "features": features,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "input_profile": build_profile(ref_df[features], num_cols, cat_cols),
        "score_profile": make_score_profile(ref_scores),
        "normal_baseline": normal_baseline(ref_df),
        "metrics": {
            "classes": classes,
            "chosen_threshold": float(chosen_thr),
            "thresholds": thresholds,
            "fpr_budgets": list(FPR_BUDGETS),
            "source_files": [
                "CIC-IDS2017 cached flows",
                "CTU-13 Botnet-47 donbot-20110816.pcap",
                "CTU-13 Botnet-50 normal-capture-20110817.pcap",
            ],
            "ctu_test": report,
            "train_rows": int(len(train_df)),
            "ctu_test_groups": {k: int(v) for k, v in ctu_test.groupby("group").size().items()},
            "label_distribution": {
                "cic_train": {k: int(v) for k, v in cic_train["category"].value_counts().items()},
                "cic_test": {k: int(v) for k, v in cic_test["category"].value_counts().items()},
                "ctu_train": {k: int(v) for k, v in ctu_train["category"].value_counts().items()},
                "ctu_test": {k: int(v) for k, v in ctu_test["category"].value_counts().items()},
            },
            "cic_holdout_classification": cic_cls,
            "cic_holdout_confusion": cic_cm,
            "ctu_test_classification": ctu_cls,
            "ctu_test_confusion": ctu_cm,
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "CIC-IDS2017 + CTU-13 Botnet-47/50",
        "versions": {
            "python": sys.version.split()[0],
            "sklearn": __import__("sklearn").__version__,
        },
    }
    joblib.dump(bundle, OUT_PATH, compress=3)
    with open(METRIC_PATH, "w", encoding="utf-8") as f:
        json.dump(jsonable(bundle["metrics"]), f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Đã lưu bundle mới: {OUT_PATH}")
    print(f"[OK] Đã lưu metrics  : {METRIC_PATH}")
    print(f"     Tổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
