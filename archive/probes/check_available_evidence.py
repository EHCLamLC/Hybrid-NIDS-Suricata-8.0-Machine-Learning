"""Kiem tra cac log eve.json da co san va chat luong nhan cua Exploit Kit.

Hai viec:
1. Doc hai file _suricata_out_*/eve.json trong 'data for ML' xem con dung duoc khong
   (so flow, khoang thoi gian, event type), de khong phai chay lai Suricata tren
   48,83 GB PCAP CIC.
2. Xem 86 flow Exploit Kit vua trich xuat duoc gan nhan gi, va co bao nhieu flow
   thuc su mang tin hieu tan cong (co alert Suricata, co byte bat thuong).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

DATA_ML = ROOT / "data for ML"
CACHE = ROOT / "outputs" / "extracted_flows"

print("=" * 92)
print(" 1. LOG EVE CO SAN TRONG 'data for ML'")
print("=" * 92)
for eve in sorted(DATA_ML.glob("*/_suricata_out_*/eve.json")):
    types = Counter()
    flows = 0
    alerts = 0
    first = last = None
    with open(eve, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type"' not in line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("event_type")
            types[et] += 1
            if et in ("flow", "netflow"):
                flows += 1
            if et == "alert":
                alerts += 1
            ts = ev.get("timestamp")
            if ts:
                if first is None:
                    first = ts
                last = ts
    print(f"\n{eve.relative_to(ROOT)}  ({eve.stat().st_size / 1e6:.1f} MB)")
    print(f"  flows={flows:,}  alerts={alerts:,}  events={dict(types.most_common(4))}")
    print(f"  time: {first} -> {last}")

print()
print("=" * 92)
print(" 2. NHAN CUA EXPLOIT KIT VUA TRICH XUAT")
print("=" * 92)
for name in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
             "2013-07-21-Blackhole-EK-traffic"):
    f = CACHE / f"{name}_flows.joblib"
    if not f.exists():
        print(f"\n{name}: khong co cache")
        continue
    df = joblib.load(f)
    print(f"\n{name}: {len(df):,} flows")
    print("  nhan:", df["category"].value_counts().to_dict())
    if "service" in df.columns:
        print("  service:", df["service"].value_counts().head(5).to_dict())
    if "src_bytes" in df.columns:
        print(f"  src_bytes median={df['src_bytes'].median():.0f} max={df['src_bytes'].max():.0f}")
    if "flag" in df.columns:
        print("  flag:", df["flag"].value_counts().head(5).to_dict())
