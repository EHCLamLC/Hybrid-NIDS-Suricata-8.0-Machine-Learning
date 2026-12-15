"""Benchmark ML IDS bundle on KDDTest+ and KDDTest-21."""
import sys
import time
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from ids_core import config as C
from ids_core.bundle import load_bundle, score_records
from ids_core.data import load_split
from ids_core.metrics import binary_metrics

bundle = load_bundle(C.MODEL_DIR / "ids_bundle.joblib")
print(f"Loaded Bundle: Policy={bundle['policy']}, Threshold={bundle['threshold']:.4f}\n")

for split_name in ["test", "test21"]:
    df = load_split(split_name)
    t0 = time.perf_counter()
    res = score_records(bundle, df)
    elapsed = time.perf_counter() - t0

    y_true = df["is_attack"].to_numpy()
    scores = res["score"].to_numpy()
    thr = bundle["threshold"]
    m = binary_metrics(y_true, scores, threshold=thr)
    acc = (res["category"] == df["category"]).mean()

    print("=" * 65)
    print(f"TẬP DỮ LIỆU: {split_name.upper()} ({len(df):,} mẫu)")
    print("=" * 65)
    print(f"Tốc độ suy luận           : {len(df)/elapsed:,.0f} records/giây (Tổng: {elapsed:.2f}s)")
    print(f"Độ chính xác (Accuracy)   : {acc:.2%}")
    print(f"Tỷ lệ phát hiện (Recall)  : {m['recall']:.2%}")
    print(f"Cảnh báo giả (FPR)        : {m['fpr']:.2%}")
    print(f"Độ chuẩn xác (Precision)  : {m['precision']:.2%}")
    print(f"Điểm F1-Score             : {m['f1']:.4f}")
    print("\nTỷ lệ phát hiện theo từng lớp tấn công (Detection Rate):")
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        cat_mask = (df["category"] == cat).to_numpy()
        cat_recall = res.loc[cat_mask, "alert"].mean() if cat_mask.sum() else 0
        print(f"  - {cat:<6}: {cat_recall:.2%} (Tổng: {cat_mask.sum():,} kết nối)")

    # Novel vs Known attack detection
    if "is_novel" in df.columns:
        known_mask = (df["is_attack"] == 1) & (~df["is_novel"])
        novel_mask = (df["is_attack"] == 1) & (df["is_novel"])
        dr_known = res.loc[known_mask, "alert"].mean()
        dr_novel = res.loc[novel_mask, "alert"].mean()
        print(f"\nPhát hiện loại đã biết (Known) vs Chưa từng thấy (Novel/Zero-day):")
        print(f"  - Tấn công đã biết trong Train : {dr_known:.2%}")
        print(f"  - Tấn công mới chỉ có ở Test   : {dr_novel:.2%}")
    print()
