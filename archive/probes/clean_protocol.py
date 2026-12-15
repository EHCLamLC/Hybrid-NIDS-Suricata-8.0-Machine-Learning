"""Giao thuc danh gia SACH: khong capture nao xuat hien o ca train lan test.

Vi sao can script nay:
Lan do truoc train tren mot nua CTU-13 roi test tren nua con lai, dat recall 99,76%.
Nhung luong Donbot gan nhu lap lai, nen nua test chua ban sao cua nua train.
Do la ro ri, khong phai tong quat hoa.

Giao thuc nay:
  TRAIN : CIC-IDS2017 (cache) + CTU-13 Donbot + Exploit Kit
  TEST 1: CTU-13 Scenario 50 benign  -> do FPR, capture nay chua tung vao train
  TEST 2: CTU-13 Neris botnet         -> do recall, botnet khac, nam khac

Khong capture nao nam o ca hai phia.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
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
CACHE = ROOT / "outputs" / "extracted_flows"
LOG_DIR = ROOT / "outputs" / "suricata_logs"
NERIS_EVE = LOG_DIR / "pcap_ctu13_neris_botnet" / "eve.json"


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


def ensure_columns(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in feats:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0
    return df


def report(name: str, y: np.ndarray, pred_bin: np.ndarray, score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred_bin, labels=[0, 1]).ravel()
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    bal = balanced_accuracy_score(y, pred_bin)
    mcc = matthews_corrcoef(y, pred_bin)
    auc = roc_auc_score(y, score) if len(np.unique(y)) > 1 else float("nan")
    print(f"\n  {name}")
    print(f"    n={len(y):,}  benign={int((y == 0).sum()):,}  attack={int((y == 1).sum()):,}")
    print(f"    recall (bat duoc)  = {recall:.4f}   <- muc tieu >= 0.70")
    print(f"    FPR (bao nham)     = {fpr:.4f}")
    print(f"    balanced accuracy  = {bal:.4f}")
    print(f"    MCC                = {mcc:.4f}")
    print(f"    ROC-AUC            = {auc:.4f}")
    return {"tap": name, "n": len(y), "benign": int((y == 0).sum()),
            "attack": int((y == 1).sum()), "recall": recall, "fpr": fpr,
            "balanced_acc": bal, "mcc": mcc, "auc": auc}


def main() -> None:
    feats = list(C.FEATURES)

    cic_train, cic_test = build_dataset(verbose=False)

    donbot = ensure_columns(load_eve(CTU_DIR / "donbot_eve.json"), feats)
    donbot["category"] = "R2L"

    ek_frames = []
    for n in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
              "2013-07-21-Blackhole-EK-traffic"):
        f = CACHE / f"{n}_flows.joblib"
        if f.exists():
            ek_frames.append(joblib.load(f))
    ek = ensure_columns(pd.concat(ek_frames, ignore_index=True), feats) if ek_frames else None

    train_parts = [cic_train[feats + ["category"]], donbot[feats + ["category"]]]
    if ek is not None and "category" in ek.columns:
        train_parts.append(ek[feats + ["category"]])
    train_df = pd.concat(train_parts, ignore_index=True)

    print(f"TRAIN: {len(train_df):,} dong")
    print("  thanh phan:", train_df["category"].value_counts().to_dict())
    print(f"  CIC {len(cic_train):,} + Donbot {len(donbot):,}"
          + (f" + ExploitKit {len(ek):,}" if ek is not None else ""))

    benign_test = ensure_columns(load_eve(CTU_DIR / "normal_benign_ctu13_eve.json"), feats)
    benign_test["category"] = "normal"
    neris_test = ensure_columns(load_eve(NERIS_EVE), feats)
    neris_test["category"] = "R2L"
    print(f"\nTEST: benign={len(benign_test):,} (Scenario 50)  "
          f"neris={len(neris_test):,} (botnet khac)")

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
    print(" KET QUA (giao thuc sach: khong capture nao o ca train lan test)")
    print("=" * 92)

    rows = []

    s, p = score_of(cic_test)
    y = (cic_test["category"] != "normal").astype(int).to_numpy()
    rows.append(report("CIC test (giu bai cu)", y, (p != "normal").astype(int), s))

    s, p = score_of(benign_test)
    y = np.zeros(len(benign_test), dtype=int)
    rows.append(report("CTU-13 Scenario 50 benign (chua thay)", y,
                       (p != "normal").astype(int), s))

    s, p = score_of(neris_test)
    y = np.ones(len(neris_test), dtype=int)
    rows.append(report("CTU-13 Neris botnet (chua thay)", y,
                       (p != "normal").astype(int), s))

    print()
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    out = ROOT / "outputs" / "metrics" / "clean_protocol.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")

    neris = [r for r in rows if "Neris" in r["tap"]][0]
    benign = [r for r in rows if "Scenario 50" in r["tap"]][0]
    print()
    if neris["recall"] >= 0.70:
        print(f"KET LUAN: DAT — recall Neris = {neris['recall']:.2%} >= 70%, "
              f"FPR benign = {benign['fpr']:.2%}")
    else:
        print(f"KET LUAN: CHUA DAT — recall Neris = {neris['recall']:.2%}, can >= 70%")


if __name__ == "__main__":
    main()
