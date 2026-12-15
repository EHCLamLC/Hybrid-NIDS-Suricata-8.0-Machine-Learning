"""Kiem tra ro ri: normal_eve.json va normal_benign_ctu13_eve.json co phai CUNG capture?

Dau hieu dang ngo:
  - ca hai deu co 1.777 dong flow va 1.026 luong
  - du an cu co script randomize_times.py (xao timestamp)
Neu hai file la cung mot capture chi khac timestamp, thi train tren file nay va test
tren file kia la ro ri, va moi con so FPR thu duoc deu la gia.

Cach kiem tra: so sanh vector 41 dac trung, khong dung timestamp.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"


def load(path: Path):
    agg = SuricataFlowAggregator()
    feats, recs = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                rec, feat = res
                feats.append(feat)
                recs.append(rec)
    return pd.DataFrame(feats), recs


a, a_recs = load(CTU_DIR / "normal_eve.json")
b, b_recs = load(CTU_DIR / "normal_benign_ctu13_eve.json")

print(f"normal_eve.json          : {len(a):,} luong")
print(f"normal_benign_ctu13_eve  : {len(b):,} luong")

fa = a[C.FEATURES].astype(str).agg("|".join, axis=1)
fb = b[C.FEATURES].astype(str).agg("|".join, axis=1)

set_a, set_b = set(fa), set(fb)
inter = set_a & set_b

print()
print("=" * 80)
print(" SO SANH VECTOR 41 DAC TRUNG (bo qua timestamp)")
print("=" * 80)
print(f"  vector phan biet trong A : {len(set_a):,}")
print(f"  vector phan biet trong B : {len(set_b):,}")
print(f"  vector trung nhau        : {len(inter):,}")
print(f"  ty le trung so voi A     : {len(inter) / max(len(set_a), 1):.4f}")
print(f"  ty le trung so voi B     : {len(inter) / max(len(set_b), 1):.4f}")

print()
print("=" * 80)
print(" SO SANH THEO THU TU (neu la cung capture, thu tu se khop)")
print("=" * 80)
n = min(len(fa), len(fb))
same_pos = int((fa.iloc[:n].to_numpy() == fb.iloc[:n].to_numpy()).sum())
print(f"  so dong giong nhau o cung vi tri: {same_pos:,} / {n:,} ({same_pos / max(n,1):.4f})")

print()
print("=" * 80)
print(" SO SANH 5-TUPLE (khong dung timestamp)")
print("=" * 80)
def tup(recs):
    return [(r.proto, r.src_ip, r.src_port, r.dest_ip, r.dest_port) for r in recs]

ta, tb = set(tup(a_recs)), set(tup(b_recs))
print(f"  5-tuple phan biet A: {len(ta):,} | B: {len(tb):,} | trung: {len(ta & tb):,}")

print()
print("=" * 80)
print(" KET LUAN")
print("=" * 80)
if len(inter) / max(len(set_a), 1) > 0.5 or len(ta & tb) / max(len(ta), 1) > 0.5:
    print("  CANH BAO: hai file gan nhu la cung mot capture.")
    print("  => Train tren file nay, test tren file kia LA RO RI. Moi ket qua FPR la gia.")
else:
    print("  OK: hai file la hai capture khac nhau. Khong ro ri o cap luong.")
