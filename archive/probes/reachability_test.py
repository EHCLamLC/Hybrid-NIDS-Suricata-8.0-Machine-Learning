"""Kiem tra nhanh: co dat 70% bat duoc tren du lieu moi khong?

Chay tren cache co san, khong goi Suricata, khong trich xuat lai.
Muc dich: tra loi CO/KHONG truoc khi viet code san pham.

Thiet ke:
  - Train : CIC-IDS2017 (cache) + mot nua CTU-13 (benign + Donbot)
  - Test  : nua con lai cua CTU-13  -> do recall tren du lieu chua thay
  - Test 2: Exploit Kit (86 luong)  -> mien thu ba, hoan toan moi

Bao cao balanced accuracy, recall, FPR va MCC, vi accuracy tho tren tap
mat can bang co the dat 90% bang cach luon doan "tan cong".
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.features import log1p_nonneg
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
CACHE = ROOT / "outputs" / "extracted_flows"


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


def report(name: str, y_true_bin: np.ndarray, pred_bin: np.ndarray, score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true_bin, pred_bin, labels=[0, 1]).ravel()
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    bal = balanced_accuracy_score(y_true_bin, pred_bin)
    mcc = matthews_corrcoef(y_true_bin, pred_bin)
    auc = roc_auc_score(y_true_bin, score) if len(np.unique(y_true_bin)) > 1 else float("nan")
    print(f"\n  {name}")
    print(f"    n={len(y_true_bin):,}  benign={int((y_true_bin == 0).sum()):,}  attack={int((y_true_bin == 1).sum()):,}")
    print(f"    recall (bat duoc)  = {recall:.4f}   <- muc tieu >= 0.70")
    print(f"    FPR (bao nham)     = {fpr:.4f}")
    print(f"    balanced accuracy  = {bal:.4f}")
    print(f"    MCC                = {mcc:.4f}")
    print(f"    ROC-AUC            = {auc:.4f}")
    return {"set": name, "n": len(y_true_bin), "recall": recall, "fpr": fpr,
            "balanced_acc": bal, "mcc": mcc, "auc": auc}


def main() -> None:
    feats = list(C.FEATURES)

    cic_train, cic_test = build_dataset(verbose=False)

    benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
    donbot = load_eve(CTU_DIR / "donbot_eve.json")
    benign["category"] = "normal"
    donbot["category"] = "R2L"

    ctu = pd.concat([benign, donbot], ignore_index=True)
    for c in feats:
        if c not in ctu.columns:
            ctu[c] = "-" if c in C.CATEGORICAL else 0

    ctu_train, ctu_test = train_test_split(
        ctu, test_size=0.5, random_state=C.SEED, stratify=ctu["category"])

    train_df = pd.concat([cic_train[feats + ["category"]], ctu_train[feats + ["category"]]],
                         ignore_index=True)
    print(f"train={len(train_df):,}  (CIC {len(cic_train):,} + CTU {len(ctu_train):,})")
    print(f"test CTU giu lai={len(ctu_test):,}  |  CIC test={len(cic_test):,}")

    model = Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=3,
            random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])
    model.fit(train_df[feats], train_df["category"])

    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])

    def score_of(df: pd.DataFrame):
        proba = model.predict_proba(df[feats])
        s = 1.0 - proba[:, normal_idx]
        p = classes[proba.argmax(axis=1)]
        return s, p

    print()
    print("=" * 92)
    print(" KET QUA")
    print("=" * 92)

    rows = []

    # CIC test: kiem tra khong quen bai cu
    s, p = score_of(cic_test)
    y = (cic_test["category"] != "normal").astype(int).to_numpy()
    rows.append(report("CIC test (trong phan phoi cu)", y, (p != "normal").astype(int), s))

    # CTU held-out: day la "du lieu moi"
    s, p = score_of(ctu_test)
    y = (ctu_test["category"] != "normal").astype(int).to_numpy()
    rows.append(report("CTU-13 giu lai (du lieu moi)", y, (p != "normal").astype(int), s))

    # Exploit Kit: mien thu ba
    ek = []
    for n in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
              "2013-07-21-Blackhole-EK-traffic"):
        f = CACHE / f"{n}_flows.joblib"
        if f.exists():
            ek.append(joblib.load(f))
    if ek:
        ek_df = pd.concat(ek, ignore_index=True)
        for c in feats:
            if c not in ek_df.columns:
                ek_df[c] = "-" if c in C.CATEGORICAL else 0
        s, p = score_of(ek_df)
        y = (ek_df["category"] != "normal").astype(int).to_numpy()
        rows.append(report("Exploit Kit (mien thu ba, chua thay)", y,
                           (p != "normal").astype(int), s))

    print()
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    ok = [r for r in rows if "CTU-13 giu lai" in r["set"]][0]
    print()
    if ok["recall"] >= 0.70:
        print(f"KET LUAN: DAT — recall tren du lieu moi = {ok['recall']:.2%} >= 70%")
    else:
        print(f"KET LUAN: CHUA DAT — recall = {ok['recall']:.2%}, can >= 70%")
        print("          Tiep theo: them dac trung flow hien dai hoac chinh nguong.")


if __name__ == "__main__":
    main()
