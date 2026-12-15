"""Đánh giá ensemble (soft voting) hai mô hình IDS trên KDDTest+ / KDDTest-21.

Mô hình 1: bảng NSL-KDD (system_traffic_ids_nsl.joblib)
Mô hình 2: luồng Suricata/CIC (suricata_cic_ctu_ext.joblib)

Cách dùng:
    python tools/ensemble_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.data import read_records, add_targets, features_only

CLASSES_5 = ["normal", "DoS", "Probe", "R2L", "U2R"]

NSL_MODEL = C.MODEL_DIR / "system_traffic_ids_nsl.joblib"
FLOW_MODEL = C.MODEL_DIR / "suricata_cic_ctu_ext.joblib"


def load_bundle(path: Path):
    if not path.exists():
        raise SystemExit(f"Không tìm thấy bundle: {path}")
    b = joblib.load(path)
    model = b["model"]
    classes = np.asarray(model.named_steps["clf"].classes_)
    return b, model, classes


def align_proba(proba: np.ndarray, classes: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Đưa proba về thứ tự lớp target (5 lớp NSL-KDD)."""
    out = np.zeros((proba.shape[0], len(target)))
    for j, cls in enumerate(target):
        idx = np.where(classes == cls)[0]
        if len(idx) > 0:
            out[:, j] = proba[:, idx[0]]
    return out


def evaluate(name: str, path: Path, models: list[tuple[str, object, np.ndarray]]) -> None:
    print(f"\n{'=' * 85}")
    print(f"ĐÁNH GIÁ ENSEMBLE TRÊN: {name} ({path.name})")
    print(f"{'=' * 85}")

    df = add_targets(read_records(path))
    y_true = df["category"].to_numpy()
    X = features_only(df)

    # Lấy xác suất từ từng mô hình, căn theo thứ tự CLASSES_5
    probas = []
    for label, model, classes in models:
        p = model.predict_proba(X)
        p_aligned = align_proba(p, classes, np.array(CLASSES_5))
        probas.append(p_aligned)
        # Đơn lẻ từng mô hình cho tham khảo
        pred_single = np.array(CLASSES_5)[p_aligned.argmax(axis=1)]
        from sklearn.metrics import accuracy_score
        print(f"  [{label}] accuracy đơn lẻ: {accuracy_score(y_true, pred_single) * 100:.2f}%")

    # Soft voting: trung bình xác suất
    avg_proba = np.mean(probas, axis=0)
    y_pred = np.array(CLASSES_5)[avg_proba.argmax(axis=1)]

    from sklearn.metrics import (accuracy_score, classification_report, f1_score)
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro = f1_score(y_true, y_pred, labels=CLASSES_5, average="macro", zero_division=0) * 100.0
    weighted = f1_score(y_true, y_pred, labels=CLASSES_5, average="weighted", zero_division=0) * 100.0
    print(f"\n  [ENSEMBLE soft-voting] 5-class accuracy : {acc:.2f}%")
    print(f"  [ENSEMBLE soft-voting] Macro F1         : {macro:.2f}% | Weighted F1: {weighted:.2f}%")
    print(classification_report(y_true, y_pred, labels=CLASSES_5, zero_division=0))


def main() -> None:
    C.ensure_dirs()

    m1, model1, classes1 = load_bundle(NSL_MODEL)
    m2, model2, classes2 = load_bundle(FLOW_MODEL)
    models = [
        ("NSL-tabular", model1, classes1),
        ("Suricata-CIC-flow", model2, classes2),
    ]

    for key, label in (("test", "KDDTest+"), ("test21", "KDDTest-21")):
        path = ROOT / "dataset" / "test" / ({"test": "KDDTest+.txt", "test21": "KDDTest-21.txt"}[key])
        if path.exists():
            evaluate(label, path, models)
        else:
            print(f"[!] Không tìm thấy {path}")


if __name__ == "__main__":
    main()
