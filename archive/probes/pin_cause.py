"""Pin the cause: what does the model predict on CTU, and what did it learn?

Three measurements:
  1. Prediction distribution on CTU benign and CTU Donbot.
  2. flag distribution by label inside the training pool.
  3. serror_rate distribution by label inside the training pool.

If CIC attack traffic is mostly RSTR/REJ rather than S0, the model never learned S0
as an attack signature, and CTU Donbot (92.7% S0) reads as unseen-but-quiet traffic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.bundle import load_bundle
from ids_core.dataset import build_dataset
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


def main() -> None:
    bundle = load_bundle(C.MODEL_DIR / "system_traffic_ids.joblib")
    model = bundle["model"]
    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])

    benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
    donbot = load_eve(CTU_DIR / "donbot_eve.json")

    print("=" * 92)
    print(" 1. MO HINH DU DOAN GI TREN CTU")
    print("=" * 92)
    print(f"  classes (thu tu cot proba): {list(classes)}")
    print(f"  normal_idx = {normal_idx}")

    for name, df in (("CTU benign", benign), ("CTU Donbot", donbot)):
        proba = model.predict_proba(df[C.FEATURES])
        pred = classes[proba.argmax(axis=1)]
        score = 1.0 - proba[:, normal_idx]
        print(f"\n  {name}: {len(df):,} luong")
        print(f"    du doan: {pd.Series(pred).value_counts().to_dict()}")
        print(f"    score trung binh = {score.mean():.4f} | trung vi = {np.median(score):.4f}")
        print(f"    P(normal) trung binh = {proba[:, normal_idx].mean():.4f}")
        print(f"    ty le score >= threshold ({bundle['threshold']:.4f}): {(score >= bundle['threshold']).mean():.4f}")

    print()
    print("=" * 92)
    print(" 2. PHAN BO flag THEO NHAN TRONG TAP HUAN LUYEN")
    print("=" * 92)
    train_df, _ = build_dataset(verbose=False)
    ct = pd.crosstab(train_df["flag"], train_df["category"], normalize="columns").round(3)
    print(ct.to_string())
    print("\n  So luong tuyet doi:")
    print(pd.crosstab(train_df["flag"], train_df["category"]).to_string())

    print()
    print("=" * 92)
    print(" 3. PHAN BO serror_rate THEO NHAN TRONG TAP HUAN LUYEN")
    print("=" * 92)
    g = train_df.groupby("category")["serror_rate"].agg(["mean", "median", "count"]).round(3)
    print(g.to_string())
    print("\n  Ty le serror_rate > 0.5 theo nhan:")
    share = train_df.assign(hi=train_df["serror_rate"] > 0.5).groupby("category")["hi"].mean().round(4)
    print(share.to_string())


if __name__ == "__main__":
    main()
