"""Thí nghiệm quyết định: 9 đặc trưng transferable có cứu được tổng quát hóa?

CẢNH BÁO VỀ CÁCH ĐO:
Tập CTU gộp có 1.026 benign và 9.172 attack. Một mô hình luôn đoán "attack" đã đạt
89,9% accuracy mà không bắt được gì. Vì vậy báo cáo accuracy thô là tự lừa mình.
Script này đo:
  - benign_acc   : tỷ lệ luồng sạch nhận đúng là normal  (càng cao càng tốt)
  - attack_recall: tỷ lệ luồng tấn công bị gắn cờ         (càng cao càng tốt)
  - balanced_acc : trung bình hai số trên                 (chỉ số thật)
  - mcc          : hệ số Matthews, không bị lừa bởi mất cân bằng
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.features import log1p_nonneg
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"

TRANSFER9 = [
    "srv_serror_rate", "dst_host_srv_serror_rate", "serror_rate", "dst_host_serror_rate",
    "flag", "logged_in", "protocol_type", "srv_rerror_rate", "dst_host_srv_rerror_rate",
]

FEATURE_SETS = {
    "FULL41": list(C.FEATURES),
    "TRANSFER9": TRANSFER9,
    "TRANSFER9_SVC": TRANSFER9 + ["service"],
}


def build_preprocessor(feats: list[str]) -> ColumnTransformer:
    cats = [c for c in C.CATEGORICAL if c in feats]
    heavy = [c for c in C.HEAVY_TAILED if c in feats]
    bounded = [c for c in C.BOUNDED if c in feats]
    blocks = []
    if cats:
        blocks.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    if heavy:
        blocks.append(("heavy", Pipeline([
            ("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), heavy))
    if bounded:
        blocks.append(("bounded", "passthrough", bounded))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def load_eve(path: Path) -> pd.DataFrame:
    agg = SuricataFlowAggregator()
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                rows.append(res[1])
    return pd.DataFrame(rows)


def run(name: str, feats: list[str], train_df, test_df, ctu_benign, ctu_attack) -> dict:
    model = Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=24, min_samples_leaf=3,
            random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])
    model.fit(train_df[feats], train_df["category"])
    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])

    in_acc = accuracy_score(test_df["category"], model.predict(test_df[feats]))

    def binary(df: pd.DataFrame):
        proba = model.predict_proba(df[feats])
        score = 1.0 - proba[:, normal_idx]
        pred = classes[proba.argmax(axis=1)]
        return pred, score

    b_pred, b_score = binary(ctu_benign)
    a_pred, a_score = binary(ctu_attack)

    benign_acc = float((b_pred == "normal").mean())
    attack_recall = float((a_pred != "normal").mean())

    y = np.r_[np.zeros(len(ctu_benign)), np.ones(len(ctu_attack))]
    pred_bin = np.r_[(b_pred != "normal").astype(int), (a_pred != "normal").astype(int)]
    score_all = np.r_[b_score, a_score]

    bal = float(balanced_accuracy_score(y, pred_bin))
    mcc = float(matthews_corrcoef(y, pred_bin))
    auc = float(roc_auc_score(y, score_all))
    cm = confusion_matrix(y, pred_bin, labels=[0, 1]).ravel()

    return {
        "config": name,
        "n_feat": len(feats),
        "in_dist_acc": round(in_acc, 4),
        "ctu_benign_acc": round(benign_acc, 4),
        "ctu_attack_recall": round(attack_recall, 4),
        "ctu_balanced_acc": round(bal, 4),
        "ctu_auc": round(auc, 4),
        "ctu_mcc": round(mcc, 4),
        "tn": int(cm[0]), "fp": int(cm[1]), "fn": int(cm[2]), "tp": int(cm[3]),
    }


def main() -> None:
    train_df, test_df = build_dataset(verbose=False)
    ctu_benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
    ctu_attack = load_eve(CTU_DIR / "donbot_eve.json")

    print(f"train={len(train_df):,}  test={len(test_df):,}  "
          f"CTU benign={len(ctu_benign):,}  CTU attack={len(ctu_attack):,}")
    print(f"Baseline 'luon doan attack' tren CTU gop: "
          f"{len(ctu_attack) / (len(ctu_attack) + len(ctu_benign)):.4f} accuracy, "
          f"0.5 balanced accuracy\n")

    rows = []
    for name, feats in FEATURE_SETS.items():
        r = run(name, feats, train_df, test_df, ctu_benign, ctu_attack)
        rows.append(r)
        print(f"  {name:<14} in-dist={r['in_dist_acc']:.4f} | "
              f"CTU benign={r['ctu_benign_acc']:.4f} attack_recall={r['ctu_attack_recall']:.4f} | "
              f"balanced={r['ctu_balanced_acc']:.4f} AUC={r['ctu_auc']:.4f} MCC={r['ctu_mcc']:.4f}")

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    out = ROOT / "outputs" / "metrics" / "transfer_experiment.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")


if __name__ == "__main__":
    main()
