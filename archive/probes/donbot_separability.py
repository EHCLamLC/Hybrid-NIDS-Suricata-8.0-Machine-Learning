"""Donbot co khac benign o 9 dac trung transferable khong?

Neu ca 9 dac trung deu khong phan biet duoc Donbot voi luong sach, thi day khong
phai loi mo hinh: schema dac trung NSL-KDD khong bieu dien duoc hanh vi botnet
DNS/spam. Ket luan do quyet dinh xem co nen tiep tuc toi uu hay doi cach lam.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"

TRANSFER9 = [
    "srv_serror_rate", "dst_host_srv_serror_rate", "serror_rate", "dst_host_serror_rate",
    "flag", "logged_in", "protocol_type", "srv_rerror_rate", "dst_host_srv_rerror_rate",
]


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


benign = load_eve(CTU_DIR / "normal_benign_ctu13_eve.json")
attack = load_eve(CTU_DIR / "donbot_eve.json")
print(f"CTU benign={len(benign):,} | Donbot={len(attack):,}")

print("\n" + "=" * 88)
print(" PHAN BO CAC DAC TRUNG PHAN BIET DUOC (numeric)")
print("=" * 88)
for feat in TRANSFER9:
    if feat not in benign.columns:
        continue
    if feat in ("flag", "protocol_type"):
        continue
    b = pd.to_numeric(benign[feat], errors="coerce").fillna(0)
    a = pd.to_numeric(attack[feat], errors="coerce").fillna(0)
    print(f"  {feat:<28} benign mean={b.mean():7.3f} med={b.median():6.3f} | "
          f"donbot mean={a.mean():7.3f} med={a.median():6.3f}")

print("\n" + "=" * 88)
print(" PHAN BO CAC DAC TRUNG PHAN LOAI")
print("=" * 88)
for feat in ("flag", "protocol_type"):
    print(f"\n  {feat}:")
    print("    benign:", benign[feat].value_counts(normalize=True).round(3).head(6).to_dict())
    print("    donbot:", attack[feat].value_counts(normalize=True).round(3).head(6).to_dict())

print("\n" + "=" * 88)
print(" DAC TRUNG MA DONBOT CO THE PHAN BIET (ngoai 9 dac trung tren)")
print("=" * 88)
from sklearn.metrics import roc_auc_score

mixed = pd.concat([benign, attack], ignore_index=True)
y = np.r_[np.zeros(len(benign)), np.ones(len(attack))]
rows = []
for feat in mixed.columns:
    if feat in ("category",):
        continue
    v = pd.to_numeric(mixed[feat], errors="coerce")
    if v.isna().all():
        continue
    v = v.fillna(0).to_numpy(dtype=float)
    if len(np.unique(v)) < 2:
        continue
    try:
        auc = roc_auc_score(y, v)
    except Exception:
        continue
    rows.append({"feature": feat, "auc": auc, "signal": abs(auc - 0.5) * 2})

df = pd.DataFrame(rows).sort_values("signal", ascending=False)
print(df.head(15).to_string(index=False))
