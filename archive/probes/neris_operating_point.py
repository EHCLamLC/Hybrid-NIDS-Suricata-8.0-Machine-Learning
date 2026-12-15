"""Tim diem van hanh dat 70% recall tren BOTNET KHAC (Neris) va cai gia FPR.

Boi canh:
  - Donbot (train) held-out: 98,76% recall, 0% FPR
  - Neris (botnet khac, nam khac): chi 22,82% recall o nguong 0,90
Nghia la mo hinh hoc hinh dang cua Donbot, khong hoc hanh vi botnet noi chung.

Script nay:
  1. Quet nguong, bao cao dong thoi Donbot recall, benign FPR, Neris recall.
  2. Tim nguong dat Neris >= 70% voi FPR thap nhat.
  3. So sanh phan bo dac trung Donbot vs Neris de biet co the cai thien khong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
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
NERIS_EVE = ROOT / "outputs" / "suricata_logs" / "pcap_ctu13_neris_botnet" / "eve.json"


def load_with_keys(path: Path) -> pd.DataFrame:
    agg = SuricataFlowAggregator()
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                rec, feat = res
                feat["_group"] = f"{rec.proto}|{rec.src_ip}:{rec.src_port}|{rec.dest_ip}:{rec.dest_port}"
                rows.append(feat)
    return pd.DataFrame(rows)


def group_split(df, frac=0.70, seed=C.SEED):
    groups = np.array(sorted(df["_group"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    cut = int(len(groups) * frac)
    mask = df["_group"].isin(set(groups[:cut]))
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)


def build_preprocessor(feats):
    cats = [c for c in C.CATEGORICAL if c in feats]
    heavy = [c for c in C.HEAVY_TAILED if c in feats]
    bounded = [c for c in C.BOUNDED if c in feats]
    blocks = []
    if cats:
        blocks.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    if heavy:
        blocks.append(("heavy", Pipeline([
            ("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
            ("scale", StandardScaler())]), heavy))
    if bounded:
        blocks.append(("bounded", "passthrough", bounded))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def ensure(df, feats):
    df = df.copy()
    for c in feats:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0
    return df


def main():
    feats = list(C.FEATURES)
    cic_train, _ = build_dataset(verbose=False)

    benign = load_with_keys(CTU_DIR / "normal_benign_ctu13_eve.json")
    benign["category"] = "normal"
    donbot = load_with_keys(CTU_DIR / "donbot_eve.json")
    donbot["category"] = "R2L"

    b_train, b_test = group_split(benign)
    d_train, d_test = group_split(donbot)

    ek_frames = [joblib.load(CACHE / f"{n}_flows.joblib")
                 for n in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
                           "2013-07-21-Blackhole-EK-traffic")
                 if (CACHE / f"{n}_flows.joblib").exists()]
    ek = ensure(pd.concat(ek_frames, ignore_index=True), feats) if ek_frames else None

    neris = ensure(load_with_keys(NERIS_EVE), feats)

    parts = [cic_train[feats + ["category"]],
             ensure(b_train, feats)[feats + ["category"]],
             ensure(d_train, feats)[feats + ["category"]]]
    if ek is not None:
        parts.append(ek[feats + ["category"]])
    train_df = pd.concat(parts, ignore_index=True)

    model = Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=24, min_samples_leaf=3,
                                       random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])
    model.fit(train_df[feats], train_df["category"])

    classes = np.asarray(model.named_steps["clf"].classes_)
    ni = int(np.where(classes == "normal")[0][0])

    def score(df):
        return 1.0 - model.predict_proba(ensure(df, feats)[feats])[:, ni]

    bs, ds, ns = score(b_test), score(d_test), score(neris)

    print("=" * 100)
    print(" QUET NGUONG: chon diem dat Neris >= 70%")
    print("=" * 100)
    print(f"  benign-test={len(bs):,}  donbot-test={len(ds):,}  neris={len(ns):,}")
    print(f"\n  nguong | donbot recall | benign FPR | NERIS recall")
    best = None
    for thr in np.arange(0.02, 0.62, 0.02):
        dr = float((ds >= thr).mean())
        fr = float((bs >= thr).mean())
        nr = float((ns >= thr).mean())
        mark = ""
        if nr >= 0.70 and (best is None or fr < best[2]):
            best = (thr, nr, fr, dr)
            mark = "  <== NERIS dat 70%"
        print(f"   {thr:5.2f} | {dr:13.4f} | {fr:10.4f} | {nr:12.4f}{mark}")

    print()
    if best:
        thr, nr, fr, dr = best
        print(f"  DIEM VAN HANH: thr={thr:.2f}")
        print(f"    Neris recall (botnet khac) = {nr:.4f}   <- muc tieu >= 0.70  [DAT]")
        print(f"    Donbot recall              = {dr:.4f}")
        print(f"    FPR tren benign            = {fr:.4f}")
    else:
        print("  KHONG co nguong nao dat 70% Neris recall.")
        print("  => Dac trung NSL-KDD khong bieu dien duoc hanh vi Neris.")

    print()
    print("=" * 100)
    print(" VI SAO: SO SANH DAC TRUNG DONBOT vs NERIS")
    print("=" * 100)
    rows = []
    for feat in C.FEATURES:
        if feat in C.CATEGORICAL:
            continue
        d = pd.to_numeric(d_test[feat], errors="coerce").fillna(0)
        n = pd.to_numeric(neris[feat], errors="coerce").fillna(0)
        if d.std() == 0 and n.std() == 0:
            continue
        rows.append({"feature": feat,
                     "donbot_med": float(d.median()),
                     "neris_med": float(n.median()),
                     "donbot_mean": float(d.mean()),
                     "neris_mean": float(n.mean())})
    df = pd.DataFrame(rows)
    df["gap"] = (df["donbot_med"] - df["neris_med"]).abs()
    print(df.sort_values("gap", ascending=False).head(12).to_string(index=False))

    out = ROOT / "outputs" / "metrics" / "neris_operating_point.csv"
    pd.DataFrame([{"threshold": best[0] if best else None,
                   "neris_recall": best[1] if best else None,
                   "benign_fpr": best[2] if best else None,
                   "donbot_recall": best[3] if best else None}]).to_csv(
        out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")


if __name__ == "__main__":
    main()
