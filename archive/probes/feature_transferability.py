"""Find features that are BOTH stable across domains AND discriminative.

A feature is transferable if:
  - low PSI between CIC-normal and CTU-benign   (does not shift with the domain)
  - high AUC separating CTU-benign from CTU-attack (carries real signal)

Features with high AUC but high PSI are the trap: they work in-domain and break
out-of-domain, which is exactly what the 0.9986 in-distribution score hides.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.drift import build_profile, profile_psi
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
    train_df, _ = build_dataset(verbose=False)
    train_normal = train_df[train_df["category"] == "normal"]

    benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
    attack = load_eve(CTU_DIR / "donbot_eve.json")
    print(f"CIC normal={len(train_normal):,} | CTU benign={len(benign):,} | CTU attack={len(attack):,}")

    profile = build_profile(train_normal[C.FEATURES], C.NUMERIC, C.CATEGORICAL)
    mixed = pd.concat([benign, attack], ignore_index=True)
    y = np.r_[np.zeros(len(benign)), np.ones(len(attack))]

    rows = []
    for feat in C.FEATURES:
        if feat not in mixed.columns:
            continue

        if feat in C.CATEGORICAL:
            # One-vs-rest AUC over the categories present in CTU.
            auc = 0.0
            try:
                cats = mixed[feat].astype(str).unique()
                best = 0.0
                for cat in cats:
                    ind = (mixed[feat].astype(str) == cat).to_numpy()
                    if 0 < ind.sum() < len(ind):
                        a = roc_auc_score(y, ind.astype(int))
                        best = max(best, a)
                auc = best
            except Exception:
                auc = 0.0
            psi = profile_psi(profile[feat], benign[feat]) if feat in profile else np.nan
        else:
            v = pd.to_numeric(mixed[feat], errors="coerce").fillna(0).to_numpy(dtype=float)
            try:
                auc = roc_auc_score(y, v)
            except Exception:
                auc = 0.5
            psi = profile_psi(profile[feat], benign[feat]) if feat in profile else np.nan

        # AUC of 0.5 is useless; distance from 0.5 in either direction is signal.
        strength = abs(auc - 0.5) * 2
        rows.append({
            "feature": feat,
            "psi": float(psi) if psi == psi else np.nan,
            "auc_ctu": float(auc),
            "signal": float(strength),
        })

    df = pd.DataFrame(rows)
    df["transferable"] = (df["psi"] <= 0.25) & (df["signal"] >= 0.20)
    df = df.sort_values(["transferable", "signal"], ascending=[False, False]).reset_index(drop=True)

    print()
    print("=" * 96)
    print(" DAC TRUNG VUA ON DINH GIUA MIEN VUA CO TIN HIEU (transferable)")
    print("=" * 96)
    good = df[df["transferable"]]
    print(f"  So dac trung: {len(good)} / {len(df)}")
    print(good.to_string(index=False))

    print()
    print("=" * 96)
    print(" BAY: TIN HIEU MANH TRONG MIEN NHUNG LECH MIEN (khong dung duoc)")
    print("=" * 96)
    trap = df[(df["psi"] > 0.25) & (df["signal"] >= 0.20)]
    print(f"  So dac trung: {len(trap)}")
    print(trap.head(15).to_string(index=False))

    print()
    print("=" * 96)
    print(" VO DUNG: khong lech mien nhung cung khong co tin hieu")
    print("=" * 96)
    useless = df[(df["psi"] <= 0.25) & (df["signal"] < 0.20)]
    print(f"  So dac trung: {len(useless)}")
    print(useless.to_string(index=False))

    out = ROOT / "outputs" / "metrics" / "feature_transferability.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")


if __name__ == "__main__":
    main()
