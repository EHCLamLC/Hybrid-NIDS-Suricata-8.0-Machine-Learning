"""Hai phep do con thieu, chay chung mot lan.

1. DANH DOI FPR <-> NERIS RECALL
   Quy tac chon nguong truoc do sai: "recall >= 70% voi FPR thap nhat" luon chon
   nguong cao nhat con dat, vi Donbot qua de. Ket qua thr=0.90, Neris chi 22,97%.
   Quy tac dung cho IDS: chot ngan sach FPR truoc, roi bao cao recall dat duoc.
   Can biet: de Neris dat 70%, FPR tren luong sach la bao nhieu.

2. THANH PHAN THAT CUA CAPTURE NERIS
   Nhan "100% tan cong" la quy uoc, khong phai su that: may nhiem van duyet web,
   cap nhat, DNS binh thuong. Neu phan lon 43.620 luong la luong nen cua may nhiem,
   thi "recall" dang do sai thu.

Ghi chu ky thuat: de ingest_line tu loc dong, khong so chuoi, tranh loi escape.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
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


def load_with_keys(path: Path):
    agg = SuricataFlowAggregator()
    rows = []
    recs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            res = agg.ingest_line(line)
            if res is None:
                continue
            rec, feat = res
            feat["_group"] = (f"{rec.proto}|{rec.src_ip}:{rec.src_port}|"
                              f"{rec.dest_ip}:{rec.dest_port}")
            rows.append(feat)
            recs.append(rec)
    return pd.DataFrame(rows), recs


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


def shared_split(frames, seed=C.SEED):
    groups = sorted({g for df in frames for g in df["_group"].unique()})
    arr = np.array(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    n = len(arr)
    g_tr = set(arr[: int(n * 0.60)])
    g_va = set(arr[int(n * 0.60): int(n * 0.80)])
    g_te = set(arr[int(n * 0.80):])
    out = []
    for df in frames:
        out.append((df[df["_group"].isin(g_tr)].reset_index(drop=True),
                    df[df["_group"].isin(g_va)].reset_index(drop=True),
                    df[df["_group"].isin(g_te)].reset_index(drop=True)))
    return out


def main():
    feats = list(C.FEATURES)
    cic_train, _ = build_dataset(verbose=False)

    benign, _ = load_with_keys(CTU_DIR / "normal_benign_ctu13_eve.json")
    benign["category"] = "normal"
    donbot, _ = load_with_keys(CTU_DIR / "donbot_eve.json")
    donbot["category"] = "R2L"

    (b_tr, b_va, b_te), (d_tr, d_va, d_te) = shared_split([benign, donbot])

    ek_frames = [joblib.load(CACHE / f"{n}_flows.joblib")
                 for n in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
                           "2013-07-21-Blackhole-EK-traffic")
                 if (CACHE / f"{n}_flows.joblib").exists()]
    ek = ensure(pd.concat(ek_frames, ignore_index=True), feats) if ek_frames else None

    neris, neris_recs = load_with_keys(NERIS_EVE)

    parts = [cic_train[feats + ["category"]],
             ensure(b_tr, feats)[feats + ["category"]],
             ensure(d_tr, feats)[feats + ["category"]]]
    if ek is not None and "category" in ek.columns:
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

    b_test_s = score(b_te)
    n_s = score(neris)

    print("=" * 96)
    print(" 1. DANH DOI FPR <-> NERIS RECALL")
    print("=" * 96)
    print(f"  benign test={len(b_test_s):,}  neris={len(n_s):,}")
    y = np.r_[np.zeros(len(b_test_s)), np.ones(len(n_s))]
    s = np.r_[b_test_s, n_s]
    auc = roc_auc_score(y, s)
    print(f"  AUC(benign-test vs Neris) = {auc:.4f}")

    fpr, tpr, thr = roc_curve(y, s)
    print("\n  Ngan sach FPR -> Neris recall dat duoc:")
    for budget in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30):
        ok = np.where(fpr <= budget)[0]
        if len(ok):
            i = ok[-1]
            print(f"    FPR <= {budget:5.1%}  ->  Neris recall = {tpr[i]:.4f}  (thr={thr[i]:.3f})")

    print("\n  De Neris recall >= 70%, FPR phai tra:")
    ok = np.where(tpr >= 0.70)[0]
    if len(ok):
        i = ok[0]
        print(f"    Neris recall = {tpr[i]:.4f}  ->  FPR = {fpr[i]:.4f}  (thr={thr[i]:.3f})")
    else:
        print("    KHONG dat duoc 70% Neris recall o bat ky nguong nao.")

    print()
    print("=" * 96)
    print(" 2. THANH PHAN THAT CUA CAPTURE NERIS")
    print("=" * 96)
    ports = Counter(r.dest_port for r in neris_recs)
    protos = Counter(r.proto for r in neris_recs)
    flags = Counter(r.flag for r in neris_recs)
    svc = Counter(r.service for r in neris_recs)
    print(f"  tong luong: {len(neris_recs):,}")
    print(f"  proto : {dict(protos.most_common(5))}")
    print(f"  flag  : {dict(flags.most_common(5))}")
    print(f"  service: {dict(svc.most_common(8))}")
    print(f"  cong dich vu: {dict(ports.most_common(10))}")

    print("\n  Nhom theo dac tinh hanh vi:")
    spam = sum(1 for r in neris_recs if r.dest_port in (25, 587, 465))
    dns = sum(1 for r in neris_recs if r.dest_port == 53)
    http = sum(1 for r in neris_recs if r.dest_port in (80, 8080, 443))
    failed = sum(1 for r in neris_recs if r.flag in ("S0", "REJ", "RSTO"))
    print(f"    SMTP/spam      : {spam:,} ({spam / len(neris_recs):.1%})")
    print(f"    DNS            : {dns:,} ({dns / len(neris_recs):.1%})")
    print(f"    HTTP/HTTPS     : {http:,} ({http / len(neris_recs):.1%})")
    print(f"    ket noi that bai: {failed:,} ({failed / len(neris_recs):.1%})")

    print("\n  Muc diem cua mo hinh theo nhom:")
    for name, mask in (
        ("SMTP", np.array([r.dest_port in (25, 587, 465) for r in neris_recs])),
        ("DNS", np.array([r.dest_port == 53 for r in neris_recs])),
        ("HTTP", np.array([r.dest_port in (80, 8080, 443) for r in neris_recs])),
        ("that bai", np.array([r.flag in ("S0", "REJ", "RSTO") for r in neris_recs])),
    ):
        if mask.sum():
            print(f"    {name:<10} n={int(mask.sum()):>6,}  "
                  f"diem trung binh={n_s[mask].mean():.3f}")

    print("\n  Neu phan lon la DNS/HTTP binh thuong cua may nhiem, thi '100% tan cong'")
    print("  la nhan quy uoc, va recall thap phan anh nhan sai chu khong phai mo hinh yeu.")


if __name__ == "__main__":
    main()
