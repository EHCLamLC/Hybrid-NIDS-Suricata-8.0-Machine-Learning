"""Huấn luyện mô hình IDS trên luồng mạng trích từ PCAP (Suricata -> 41 đặc trưng).

Đây là script huấn luyện DUY NHẤT của dự án. Nó dùng chung bộ chuẩn bị dữ liệu ở
``ids_core/dataset.py`` để bảo đảm không rò rỉ dữ liệu:

  * khử trùng lặp vector đặc trưng trước khi chia tập
  * chia train/test theo nhóm đặc trưng (không vector nào nằm cả hai bên)
  * oversample R2L/U2R CHỈ trên tập train
  * chọn siêu tham số trên một tập validation tách riêng từ train
  * tập test chỉ dùng một lần, ở cuối, để báo cáo

Chạy:
    python 1_training/train_flow_ids.py            # đầy đủ (~2-4 phút)
    python 1_training/train_flow_ids.py --fast     # ít cây hơn, để thử nhanh
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.bundle import normal_baseline
from ids_core.dataset import build_dataset, fingerprint, group_split
from ids_core.drift import build_profile, score_profile as make_score_profile
from ids_core.features import build_preprocessor
from ids_core.metrics import choose_threshold

OUT_PATH = C.MODEL_DIR / "system_traffic_ids.joblib"
METRIC_PATH = C.METRIC_DIR / "flow_ids_metrics.json"
CLASSES_5 = list(C.CLASSES)
FPR_BUDGET = 0.01

# Candidate configurations for the validation-based search. Kept small on purpose:
# the goal is a robust model, not a long leaderboard.
GRID = [
    dict(n_estimators=300, max_depth=None, min_samples_leaf=1),
    dict(n_estimators=300, max_depth=24, min_samples_leaf=1),
    dict(n_estimators=300, max_depth=24, min_samples_leaf=3),
    dict(n_estimators=300, max_depth=16, min_samples_leaf=2),
]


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


def make_model(params: dict) -> Pipeline:
    return Pipeline([
        ("pre", build_preprocessor()),
        ("clf", RandomForestClassifier(
            random_state=C.SEED,
            n_jobs=-1,
            class_weight="balanced",
            **params,
        )),
    ])


def select_config(fit_df, val_df, verbose: bool = True) -> dict:
    """Pick the configuration with the best macro F1 on a validation split."""
    best = None
    rows = []
    for params in GRID:
        t0 = time.time()
        model = make_model(params)
        model.fit(fit_df[C.FEATURES], fit_df["category"])
        pred = model.predict(val_df[C.FEATURES])
        acc = accuracy_score(val_df["category"], pred)
        macro = f1_score(val_df["category"], pred, labels=CLASSES_5,
                         average="macro", zero_division=0)
        rows.append({"params": params, "val_accuracy": acc, "val_macro_f1": macro})
        if verbose:
            print(f"    depth={str(params['max_depth']):>4} leaf={params['min_samples_leaf']} "
                  f"trees={params['n_estimators']:<4} -> acc={acc:.4f} macroF1={macro:.4f} "
                  f"({time.time() - t0:.0f}s)")
        if best is None or macro > best["val_macro_f1"]:
            best = {"params": params, "val_accuracy": acc, "val_macro_f1": macro}
    return best


def evaluate(model, df, threshold: float) -> dict:
    """Full report on a held-out frame: direct argmax plus the thresholded alert view."""
    X = df[C.FEATURES]
    y = df["category"]
    proba = model.predict_proba(X)
    classes = np.asarray(model.named_steps["clf"].classes_)

    direct = classes[proba.argmax(axis=1)]
    normal_idx = int(np.where(classes == "normal")[0][0])
    score = 1.0 - proba[:, normal_idx]
    alerted = np.where(score >= threshold, direct, "normal")

    acc = accuracy_score(y, direct)
    macro = f1_score(y, direct, labels=CLASSES_5, average="macro", zero_division=0)
    weighted = f1_score(y, direct, labels=CLASSES_5, average="weighted", zero_division=0)

    normal_mask = (y == "normal").to_numpy()
    fpr = float(((normal_mask) & (score >= threshold)).sum()) / max(int(normal_mask.sum()), 1)
    attack_mask = ~normal_mask
    recall = float(((attack_mask) & (score >= threshold)).sum()) / max(int(attack_mask.sum()), 1)

    per_class = {}
    for cls in CLASSES_5:
        m = (y == cls).to_numpy()
        if m.sum():
            per_class[cls] = {
                "support": int(m.sum()),
                "recall": float((direct[m] == cls).mean()),
            }

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro),
        "weighted_f1": float(weighted),
        "threshold": float(threshold),
        "thresholded_accuracy": float(accuracy_score(y, alerted)),
        "alert_recall": float(recall),
        "alert_fpr": float(fpr),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, direct, labels=CLASSES_5).tolist(),
        "n": int(len(y)),
    }


def main() -> None:
    fast = "--fast" in sys.argv
    C.ensure_dirs()
    t_start = time.time()

    print("=" * 80)
    print(" HUẤN LUYỆN IDS TỪ LUỒNG PCAP — QUY TRÌNH KHÔNG RÒ RỈ DỮ LIỆU")
    print("=" * 80)

    train_df, test_df = build_dataset(verbose=True)
    if fast:
        train_df = train_df.sample(n=min(len(train_df), 60_000), random_state=C.SEED)
        print(f"[*] --fast: giới hạn train còn {len(train_df):,} dòng")

    # Validation split carved out of train only; the test set is untouched until the end.
    fit_df, val_df = group_split(train_df, test_frac=0.2, verbose=False)
    print(f"[*] Fit={len(fit_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    print("\n[*] Chọn siêu tham số trên tập validation:")
    best = select_config(fit_df, val_df)
    print(f"[*] Cấu hình tốt nhất: {best['params']} "
          f"(val acc={best['val_accuracy']:.4f}, macroF1={best['val_macro_f1']:.4f})")

    print("\n[*] Huấn luyện lại trên toàn bộ tập train...")
    t0 = time.time()
    model = make_model(best["params"])
    model.fit(train_df[C.FEATURES], train_df["category"])
    print(f"[*] Xong trong {time.time() - t0:.1f}s")

    # Threshold picked on validation, never on test.
    val_proba = model.predict_proba(val_df[C.FEATURES])
    val_classes = np.asarray(model.named_steps["clf"].classes_)
    val_normal = int(np.where(val_classes == "normal")[0][0])
    val_score = 1.0 - val_proba[:, val_normal]
    val_binary = (val_df["category"] != "normal").astype(int).to_numpy()
    threshold = choose_threshold(val_binary, val_score, policy="fpr_budget", fpr_budget=FPR_BUDGET)
    print(f"[*] Ngưỡng cảnh báo (FPR<={FPR_BUDGET:.0%} trên val): {threshold:.4f}")

    print("\n[*] Đánh giá trên tập test (chưa từng dùng để chọn gì):")
    report = evaluate(model, test_df, threshold)
    print(f"    Accuracy      : {report['accuracy']:.4f}")
    print(f"    Macro F1      : {report['macro_f1']:.4f}")
    print(f"    Weighted F1   : {report['weighted_f1']:.4f}")
    print(f"    Alert recall  : {report['alert_recall']:.4f} (thr={threshold:.4f})")
    print(f"    Alert FPR     : {report['alert_fpr']:.4f}")
    print()
    print(classification_report(test_df["category"], model.predict(test_df[C.FEATURES]),
                                labels=CLASSES_5, zero_division=0))

    # Reference statistics for the live monitor (explain + drift detection).
    train_normal = train_df.loc[train_df["category"] == "normal"]
    input_profile = build_profile(train_normal[C.FEATURES], C.NUMERIC, C.CATEGORICAL)
    score_profile = make_score_profile(val_score)
    baseline = normal_baseline(train_normal)

    metrics = {
        "classes": CLASSES_5,
        "chosen_threshold": round(float(threshold), 6),
        "policy": f"fpr_budget_{int(FPR_BUDGET * 100)}pct",
        "holdout": report,
        "selected_params": best["params"],
        "grid": best.get("grid"),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "dataset_fingerprint": fingerprint(train_df),
        "label_distribution": {k: int(v) for k, v in train_df["category"].value_counts().items()},
        "excluded_captures": ["darpa1999_week2_wednesday_inside_R2L (mislabelled, see ids_core/dataset.py)"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    bundle = {
        "model": model,
        "threshold": float(threshold),
        "policy": metrics["policy"],
        "classes": CLASSES_5,
        "features": list(C.FEATURES),
        "numeric_features": list(C.NUMERIC),
        "categorical_features": list(C.CATEGORICAL),
        "input_profile": input_profile,
        "score_profile": score_profile,
        "normal_baseline": baseline,
        "metrics": metrics,
        "created": metrics["created"],
        "source": "Suricata flow caches (CIC-IDS2017 + CTU-13 + R2L/U2R PCAPs)",
    }

    joblib.dump(bundle, OUT_PATH, compress=3)
    METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRIC_PATH.write_text(json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Bundle : {OUT_PATH} ({OUT_PATH.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"[OK] Metrics: {METRIC_PATH}")
    print(f"Tổng thời gian: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
