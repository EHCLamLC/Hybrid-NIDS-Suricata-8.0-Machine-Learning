"""Danh gia SACH bang cach chia theo NHOM 5-TUPLE.

Vi sao can:
Hai file normal_eve.json va normal_benign_ctu13_eve.json la CUNG mot capture
(304/304 5-tuple trung, timestamp y het). Train tren file nay, test tren file kia
la ro ri, va FPR 5,56% do duoc truoc do la gia.

Cach lam dung:
  - Gop benign thanh MOT tap, chia theo NHOM 5-TUPLE: 70% tuple vao train,
    30% tuple vao test. Khong tuple nao nam ca hai phia.
  - Donbot: cung chia theo nhom 5-tuple, 70/30.
  - Train = CIC + Donbot-train + benign-train + Exploit Kit
  - Test  = Donbot-test (recall) + benign-test (FPR) + Neris (mien thu ba)

Gioi han phai ghi ro: benign-train va benign-test van la cung mot mang, nen FPR
do duoc lac quan hon so voi mot mang hoan toan moi. Neris la capture khac mang.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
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

GROUP_FRACTION = 0.70
SEED = C.SEED


def load_with_keys(path: Path) -> pd.DataFrame:
    """Doc eve.json, giu lai 5-tuple de chia nhom."""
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


def group_split(df: pd.DataFrame, frac: float = GROUP_FRACTION, seed: int = SEED):
    """Chia theo nhom 5-tuple, khong nhom nao nam ca hai phia."""
    groups = np.array(sorted(df["_group"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    cut = int(len(groups) * frac)
    train_groups = set(groups[:cut])
    mask = df["_group"].isin(train_groups)
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)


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


def ensure(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in feats:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0
    return df


def main() -> None:
    feats = list(C.FEATURES)
    cic_train, cic_test = build_dataset(verbose=False)

    benign = load_with_keys(CTU_DIR / "normal_benign_ctu13_eve.json")
    benign["category"] = "normal"
    donbot = load_with_keys(CTU_DIR / "donbot_eve.json")
    donbot["category"] = "R2L"

    b_train, b_test = group_split(benign)
    d_train, d_test = group_split(donbot)

    print("CHIA THEO NHOM 5-TUPLE")
    print(f"  benign : train={len(b_train):,} ({b_train['_group'].nunique():,} tuple) | "
          f"test={len(b_test):,} ({b_test['_group'].nunique():,} tuple)")
    print(f"  donbot : train={len(d_train):,} ({d_train['_group'].nunique():,} tuple) | "
          f"test={len(d_test):,} ({d_test['_group'].nunique():,} tuple)")

    overlap_b = set(b_train["_group"]) & set(b_test["_group"])
    overlap_d = set(d_train["_group"]) & set(d_test["_group"])
    print(f"  tuple trung giua train/test: benign={len(overlap_b)} donbot={len(overlap_d)}")
    assert not overlap_b and not overlap_d, "RO RI: co tuple nam ca hai phia"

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
    print(f"\nTRAIN tong: {len(train_df):,} | {train_df['category'].value_counts().to_dict()}")

    model = Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=3,
            random_state=SEED, n_jobs=-1, class_weight="balanced")),
    ])
    model.fit(train_df[feats], train_df["category"])

    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])

    def score_of(df):
        proba = model.predict_proba(ensure(df, feats)[feats])
        return 1.0 - proba[:, normal_idx]

    b_score = score_of(b_test)
    d_score = score_of(d_test)
    n_score = score_of(neris)

    print()
    print("=" * 92)
    print(" KET QUA (chia theo nhom 5-tuple)")
    print("=" * 92)
    y = np.r_[np.zeros(len(b_score)), np.ones(len(d_score))]
    s = np.r_[b_score, d_score]
    print(f"  AUC benign-test vs donbot-test = {roc_auc_score(y, s):.4f}")

    print("\n  nguong | recall donbot | FPR benign")
    best = None
    for thr in np.arange(0.10, 0.96, 0.05):
        rec = float((d_score >= thr).mean())
        fpr = float((b_score >= thr).mean())
        mark = ""
        if rec >= 0.70 and (best is None or fpr < best[2]):
            best = (thr, rec, fpr)
            mark = "  <== dat 70%"
        print(f"   {thr:5.2f} | {rec:13.4f} | {fpr:10.4f}{mark}")

    print()
    if best:
        thr, rec, fpr = best
        print(f"  Nguong tot nhat: thr={thr:.2f}  recall={rec:.4f}  FPR={fpr:.4f}")
    else:
        thr = 0.5
        print(f"  Khong nguong nao dat 70%. Tai thr=0.5: "
              f"recall={float((d_score >= thr).mean()):.4f} "
              f"FPR={float((b_score >= thr).mean()):.4f}")

    print()
    print(f"  Neris (mien thu ba, botnet khac) tai thr={thr:.2f}:")
    print(f"    recall = {float((n_score >= thr).mean()):.4f}")

    out = ROOT / "outputs" / "metrics" / "group_split_eval.csv"
    pd.DataFrame([{
        "protocol": "group_split_5tuple",
        "threshold": thr,
        "donbot_recall": float((d_score >= thr).mean()),
        "benign_fpr": float((b_score >= thr).mean()),
        "neris_recall": float((n_score >= thr).mean()),
        "auc_benign_vs_donbot": roc_auc_score(y, s),
        "benign_train_tuples": int(b_train["_group"].nunique()),
        "benign_test_tuples": int(b_test["_group"].nunique()),
    }]).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")


if __name__ == "__main__":
    main()
