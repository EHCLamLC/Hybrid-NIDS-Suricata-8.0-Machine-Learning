"""Diagnose the domain shift between CIC-IDS2017 and CTU-13.

Two questions, both answered with numbers:

1. Which of the 41 features shift most between the two domains?
   Uses PSI (population stability index) computed on the training-normal reference
   against CTU benign traffic. PSI > 0.25 means major shift.

2. What is the ceiling? If a model trained on CTU-13 itself can separate CTU benign
   from CTU attack, then the features carry signal and the problem is cross-domain
   transfer. If it cannot, the features themselves are the limit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.drift import build_profile, profile_psi, psi_level
from ids_core.features import log1p_nonneg
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"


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


def part1_drift(train_normal: pd.DataFrame, ctu_benign: pd.DataFrame) -> None:
    print("=" * 100)
    print(" PHAN 1: DAC TRUNG NAO LECH GIUA CIC-IDS2017 VA CTU-13")
    print("=" * 100)

    profile = build_profile(train_normal[C.FEATURES], C.NUMERIC, C.CATEGORICAL)
    rows = []
    for feat, prof in profile.items():
        if feat not in ctu_benign.columns:
            continue
        try:
            psi = profile_psi(prof, ctu_benign[feat])
        except Exception:
            continue
        rows.append({"feature": feat, "psi": psi, "level": psi_level(psi)})

    df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    print(f"\n  So dac trung PSI > 0.25 (lech manh): {int((df['psi'] > 0.25).sum())} / {len(df)}")
    print(f"  So dac trung PSI 0.10-0.25 (lech vua): {int(((df['psi'] > 0.10) & (df['psi'] <= 0.25)).sum())}")
    print(f"  So dac trung PSI <= 0.10 (on dinh)  : {int((df['psi'] <= 0.10).sum())}")
    print("\n  Top 15 dac trung lech manh nhat:")
    print(df.head(15).to_string(index=False))

    stable = df[df["psi"] <= 0.10]["feature"].tolist()
    print(f"\n  Dac trung on dinh (PSI <= 0.10): {len(stable)}")
    print("  ", stable)

    out = ROOT / "outputs" / "metrics" / "domain_shift_psi.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n  [OK] {out}")


def part2_ceiling(ctu_benign: pd.DataFrame, ctu_attack: pd.DataFrame) -> None:
    print()
    print("=" * 100)
    print(" PHAN 2: TRAN TREN CHINH CTU-13 (neu train va test cung mien)")
    print("=" * 100)

    benign = ctu_benign.copy()
    benign["category"] = "normal"
    attack = ctu_attack.copy()
    attack["category"] = "R2L"
    df = pd.concat([benign, attack], ignore_index=True)

    for c in C.FEATURES:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0

    X_tr, X_te, y_tr, y_te = train_test_split(
        df[C.FEATURES], df["category"], test_size=0.25,
        random_state=C.SEED, stratify=df["category"])

    model = Pipeline([
        ("pre", build_preprocessor(list(C.FEATURES))),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=24, min_samples_leaf=3,
            random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    classes = list(model.named_steps["clf"].classes_)
    normal_idx = classes.index("normal")
    score = 1.0 - proba[:, normal_idx]
    y_bin = (y_te != "normal").astype(int)

    print(f"\n  Train tren CTU, test tren CTU (25% giu lai):")
    print(f"    accuracy      = {accuracy_score(y_te, pred):.4f}")
    print(f"    ROC-AUC       = {roc_auc_score(y_bin, score):.4f}")
    print(f"    recall attack = {float((pred[y_te != 'normal'] != 'normal').mean()):.4f}")
    print(f"    FPR           = {float((pred[y_te == 'normal'] != 'normal').mean()):.4f}")
    print("\n  Neu con so nay cao: dac trung CO tin hieu, van de la chuyen mien.")
    print("  Neu con so nay thap: dac trung khong du de phan biet, can thiet ke lai.")


def main() -> None:
    print("Dang nap du lieu...")
    train_df, _ = build_dataset(verbose=False)
    train_normal = train_df[train_df["category"] == "normal"]

    ctu_benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
    ctu_attack = load_eve(CTU_DIR / "donbot_eve.json")
    print(f"  CIC normal={len(train_normal):,} | CTU benign={len(ctu_benign):,} | CTU attack={len(ctu_attack):,}")

    part1_drift(train_normal, ctu_benign)
    part2_ceiling(ctu_benign, ctu_attack)


if __name__ == "__main__":
    main()
