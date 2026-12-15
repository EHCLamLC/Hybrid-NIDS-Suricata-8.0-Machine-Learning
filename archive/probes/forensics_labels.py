"""Forensics: what label did the CTU-Donbot flows get when they entered training?

If Donbot flows were cached with category 'normal', the model learned that S0 +
serror_rate=1.0 means normal traffic, which would explain why CTU recall is 1.5%
while the features themselves separate the classes at AUC 0.97.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "outputs" / "extracted_flows"

print("=" * 92)
print(" 1. NHAN TRONG TUNG FILE CACHE")
print("=" * 92)
for f in sorted(CACHE.glob("*_flows.joblib")):
    df = joblib.load(f)
    counts = df["category"].value_counts().to_dict() if "category" in df.columns else "KHONG CO COT category"
    print(f"\n  {f.name}")
    print(f"    rows={len(df):,}  nhan={counts}")

print()
print("=" * 92)
print(" 2. NHAN CUA CAC LUONG CTU-DONBOT NEU CO TRONG CACHE")
print("=" * 92)
total = Counter()
for f in sorted(CACHE.glob("*_flows.joblib")):
    df = joblib.load(f)
    if "category" in df.columns:
        total.update(df["category"].value_counts().to_dict())
print("\n  Tong hop toan bo cache:", dict(total))

print()
print("=" * 92)
print(" 3. build_dataset DOC NHUNG FILE NAO VA NHAN RA SAO")
print("=" * 92)
from ids_core.dataset import load_cached_flows, drop_bad_labels, deduplicate

raw = load_cached_flows(verbose=False)
print(f"\n  Sau load_cached_flows: {len(raw):,} dong")
print("  nhan:", raw["category"].value_counts().to_dict())
print("\n  Theo capture:")
print(pd.crosstab(raw["__capture"], raw["category"]).to_string())
