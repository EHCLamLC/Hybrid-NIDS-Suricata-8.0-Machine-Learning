"""Chan doan cau truc du lieu de chia tap SACH, khong ro ri.

Boi canh:
Hai file normal_eve.json va normal_benign_ctu13_eve.json co 304/304 5-tuple trung nhau
va timestamp y het -> cung mot capture xu ly hai lan. Khong the dung mot file de train
va file kia de test.

Muon co FPR trung thuc, phai chia chinh capture do theo NHOM 5-TUPLE:
mot so host/cap host vao train, so con lai vao test. Script nay do cau truc du
lieu de biet cach chia do co kha thi khong.

Can do:
  1. Timestamp co bi thoai hoa khong (moi luong cung mot moc?).
  2. Bao nhieu 5-tuple, moi tuple co bao nhieu luong.
  3. Donbot co luong nao timestamp bang 0 khong.
  4. Hai file benign co that su la cung capture khong (so sanh 5-tuple day du).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd

from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
FILES = {
    "normal_eve": CTU_DIR / "normal_eve.json",
    "normal_benign": CTU_DIR / "normal_benign_ctu13_eve.json",
    "donbot": CTU_DIR / "donbot_eve.json",
}


def load(path: Path):
    agg = SuricataFlowAggregator()
    recs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                recs.append(res[0])
    return recs


print("=" * 88)
print(" 1. TIMESTAMP CO THOAI HOA KHONG")
print("=" * 88)
for name, path in FILES.items():
    recs = load(path)
    ts = [r.timestamp for r in recs]
    distinct = len(set(ts))
    zero = sum(1 for t in ts if t < 100)
    print(f"\n  {name}: {len(recs):,} luong")
    print(f"    timestamp phan biet : {distinct:,} / {len(ts):,}")
    print(f"    timestamp bang 0    : {zero:,}")
    if distinct > 1:
        print(f"    min={min(ts):.0f}  max={max(ts):.0f}  span={max(ts) - min(ts):.0f}s")

print()
print("=" * 88)
print(" 2. CAU TRUC 5-TUPLE CUA TUNG FILE")
print("=" * 88)
tuples = {}
for name, path in FILES.items():
    recs = load(path)
    keys = [(r.proto, r.src_ip, r.src_port, r.dest_ip, r.dest_port) for r in recs]
    counts = Counter(keys)
    tuples[name] = set(keys)
    per = pd.Series(list(counts.values()))
    print(f"\n  {name}: {len(recs):,} luong, {len(counts):,} 5-tuple")
    print(f"    luong moi tuple: min={per.min()}  med={per.median():.0f}  max={per.max()}")
    print(f"    so tuple chi co 1 luong: {int((per == 1).sum()):,}")

print()
print("=" * 88)
print(" 3. HAI FILE BENIGN CO PHAI CUNG CAPTURE")
print("=" * 88)
a, b = tuples["normal_eve"], tuples["normal_benign"]
print(f"  5-tuple A: {len(a):,} | B: {len(b):,} | trung: {len(a & b):,}")
print(f"  ty le trung / A: {len(a & b) / max(len(a), 1):.4f}")
print(f"  ket luan: {'CUNG CAPTURE' if len(a & b) / max(len(a), 1) > 0.9 else 'KHAC NHAU'}")

print()
print("=" * 88)
print(" 4. CO THE CHIA NHOM 5-TUPLE KHONG")
print("=" * 88)
if len(a) >= 50:
    print(f"  Co {len(a):,} tuple -> chia 70/30 theo tuple la kha thi.")
    print("  Luu y: day la cung mot mang, nen FPR do duoc la con so lac quan")
    print("  so voi mot mang hoan toan moi. Phai ghi ro trong bao cao.")
else:
    print(f"  Chi {len(a)} tuple -> qua it de chia nhom tin cay.")
