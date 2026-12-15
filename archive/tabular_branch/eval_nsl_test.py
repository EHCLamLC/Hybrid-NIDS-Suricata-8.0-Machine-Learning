"""Kiểm tra mô hình IDS trên tập dữ liệu đặc trưng dạng bảng NSL-KDD Test+ (22.544 dòng).

Lưu ý khoa học:
  - KDDTest+.txt là dữ liệu đặc trưng đã trích xuất sẵn (Tabular Features), KHÔNG PHẢI lưu lượng gói tin thô (PCAP).
  - Tập này được thiết kế làm bài test cho các mô hình học trên KDDTrain+.
  - Khi đưa mô hình Suricata (CIC-IDS2017) vào chấm điểm, đây là phép thử độ lệch phân phối (Feature Representation Drift).
  - Kết quả xuất đầy đủ Confusion Matrix, Precision, Recall, Macro/Weighted F1, FPR và lưu file JSON kèm mã băm SHA256 để tái lập.

Cách chạy:
    python 2_detection/eval_nsl_test.py [--model outputs/models/system_traffic_ids.joblib]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

from ids_core.bundle import load_bundle, score_records


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# Phân loại 5 họ tấn công chuẩn theo tài liệu khoa học IEEE CISDA 2009 (Tavallaee et al.)
OFFICIAL_5CLASS_TAXONOMY = {
    "normal": "normal",
    # DoS
    "apache2": "DoS", "back": "DoS", "land": "DoS", "neptune": "DoS", "mailbomb": "DoS",
    "pod": "DoS", "processtable": "DoS", "smurf": "DoS", "teardrop": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "mscan": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "saint": "Probe", "satan": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "httptunnel": "R2L", "imap": "R2L",
    "multihop": "R2L", "named": "R2L", "phf": "R2L", "sendmail": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "ps": "U2R",
    "rootkit": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

cols = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]


def run_evaluation(data_file: Path, model_path: Path | None = None, output_file: Path | None = None):
    print("=" * 85)
    print("     ĐÁNH GIÁ NĂNG LỰC TRÊN TẬP ĐẶC TRƯNG BẢNG CHUẨN NSL-KDD TEST+")
    print("=" * 85)

    actual_model_path = model_path or (ROOT / "outputs" / "models" / "system_traffic_ids.joblib")
    if not actual_model_path.exists():
        print(f"Lỗi: Không tìm thấy model tại {actual_model_path}!")
        return

    model_hash = compute_sha256(actual_model_path)
    bundle = load_bundle(actual_model_path)
    threshold = float(bundle.get("threshold", 0.4))

    print(f"[*] Mô hình AI đang đánh giá:")
    print(f"    - Đường dẫn       : {actual_model_path}")
    print(f"    - SHA256          : {model_hash}")
    print(f"    - Nguồn huấn luyện: {bundle.get('source', 'N/A')}")
    print(f"    - Các lớp hỗ trợ  : {bundle.get('classes', [])}")
    print(f"    - Ngưỡng cảnh báo : {threshold:.4f} (Cố định trước khi đánh giá)")

    # 2. Đọc file dữ liệu dạng bảng (Tabular Features)
    if not data_file.exists():
        print(f"Lỗi: Không tìm thấy file dữ liệu tại {data_file}!")
        return

    print(f"\n[*] Đang nạp tập dữ liệu đặc trưng dạng bảng (Tabular Benchmark):")
    print(f"    - File: {data_file}")
    df = pd.read_csv(data_file, names=cols)
    total_samples = len(df)
    print(f"    -> Tổng số bản ghi kết nối: {total_samples:,} dòng.")

    # 3. Chuẩn hóa nhãn Ground Truth
    df["label_clean"] = df["label"].astype(str).str.strip().str.rstrip(".").str.lower()
    df["true_5class"] = df["label_clean"].map(OFFICIAL_5CLASS_TAXONOMY).fillna("unknown")
    y_true_binary = np.where(df["label_clean"] == "normal", "Normal", "Attack")

    unmapped = df[df["true_5class"] == "unknown"]["label_clean"].value_counts().to_dict()
    if unmapped:
        print(f"    -> [CẢNH BÁO] Nhãn chưa ánh xạ: {unmapped}")
    else:
        print(f"    -> Tỷ lệ ánh xạ Ground Truth: 100% ({total_samples:,}/{total_samples:,})")

    attack_cnt = int((y_true_binary == "Attack").sum())
    normal_cnt = int((y_true_binary == "Normal").sum())
    print(f"    -> Thống kê nhãn chuẩn: {attack_cnt:,} Tấn công | {normal_cnt:,} Bình thường (Normal)")

    # 4. Suy luận qua mô hình
    feature_cols = [c for c in cols if c not in ("label", "difficulty", "label_clean", "true_5class")]
    df_feat = df[feature_cols].copy()

    t0 = time.time()
    scores = score_records(bundle, df_feat, threshold=threshold)
    eval_time = time.time() - t0

    y_pred_binary = np.where(scores["alert"], "Attack", "Normal")
    y_pred_5class = scores["category"].to_numpy()
    y_true_5class = df["true_5class"].to_numpy()

    # 5. Đánh giá đa lớp 5-Class
    classes_5 = ["normal", "DoS", "Probe", "R2L", "U2R"]
    acc_5class = accuracy_score(y_true_5class, y_pred_5class) * 100.0
    macro_f1 = f1_score(y_true_5class, y_pred_5class, labels=classes_5, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_true_5class, y_pred_5class, labels=classes_5, average="weighted", zero_division=0) * 100.0

    print(f"\n" + "=" * 85)
    print(f"BẢNG 1: KẾT QUẢ ĐÁNH GIÁ ĐA LỚP 5-CLASS (MULTI-CLASS CLASSIFICATION):")
    print("-" * 85)
    print(f"  * Độ chính xác đa lớp (Accuracy) : {acc_5class:.2f}%")
    print(f"  * Weighted F1-Score              : {weighted_f1:.2f}%")
    print(f"  * Macro F1-Score                 : {macro_f1:.2f}%")
    print(f"  * Tốc độ suy luận                : {total_samples/max(eval_time, 0.001):,.0f} bản ghi/giây")

    print("\nChi tiết tỷ lệ nhận diện từng họ tấn công:")
    rep = classification_report(y_true_5class, y_pred_5class, labels=classes_5, digits=4, output_dict=True, zero_division=0)
    print(f"{'Lớp':<10} {'Số lượng mẫu':<15} {'Precision':<15} {'Recall (Bắt trúng)':<20} {'F1-Score'}")
    print("-" * 75)
    per_class_metrics = {}
    for c in classes_5:
        m = rep.get(c, {})
        sup = int(m.get("support", 0))
        pr = m.get("precision", 0) * 100.0
        rc = m.get("recall", 0) * 100.0
        f = m.get("f1-score", 0) * 100.0
        per_class_metrics[c] = {"support": sup, "precision_percent": round(pr, 2), "recall_percent": round(rc, 2), "f1_percent": round(f, 2)}
        print(f"{c:<10} {sup:<15,} {pr:6.2f}%{'':<8} {rc:6.2f}%{'':<12} {f:6.2f}%")

    print("\nMa trận nhầm lẫn 5x5 (Confusion Matrix):")
    cm_5 = confusion_matrix(y_true_5class, y_pred_5class, labels=classes_5)
    cm_df = pd.DataFrame(cm_5, index=[f"Thực: {c}" for c in classes_5], columns=[f"Đoán: {c}" for c in classes_5])
    print(cm_df.to_string())

    # 6. Đánh giá nhị phân
    acc_bin = accuracy_score(y_true_binary, y_pred_binary) * 100.0
    rec_bin = recall_score(y_true_binary, y_pred_binary, pos_label="Attack", zero_division=0) * 100.0
    prec_bin = precision_score(y_true_binary, y_pred_binary, pos_label="Attack", zero_division=0) * 100.0
    f1_bin = f1_score(y_true_binary, y_pred_binary, pos_label="Attack", zero_division=0) * 100.0

    cm_bin = confusion_matrix(y_true_binary, y_pred_binary, labels=["Normal", "Attack"])
    tn, fp, fn, tp = cm_bin.ravel()
    fpr = (fp / max(tn + fp, 1)) * 100.0

    print(f"\n" + "=" * 85)
    print(f"BẢNG 2: KẾT QUẢ ĐÁNH GIÁ NHỊ PHÂN (ANOMALY DETECTION: ATTACK VS NORMAL):")
    print("-" * 85)
    print(f"  * Độ chính xác phát hiện bất thường : {acc_bin:.2f}%")
    print(f"  * Tỷ lệ tóm bắt cuộc tấn công (TPR) : {rec_bin:.2f}% ({tp:,}/{tp+fn:,} tấn công)")
    print(f"  * Độ tin cậy cảnh báo (Precision)   : {prec_bin:.2f}%")
    print(f"  * F1-Score nhị phân                 : {f1_bin:.2f}%")
    print(f"  * Tỷ lệ báo động oan (FPR)          : {fpr:.2f}% ({fp:,}/{tn+fp:,} luồng sạch bị nhầm)")
    print(f"  * TN={tn:,} | FP={fp:,} | FN={fn:,} | TP={tp:,}")
    print("=" * 85)

    # 7. Lưu kết quả JSON có thể tái lập
    if output_file is None:
        output_file = ROOT / "outputs" / "metrics" / "nsl_kdd_test_reproducible_evaluation.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    result_json = {
        "dataset_info": {
            "name": "NSL-KDD Test+ (KDDTest+.txt)",
            "path": str(data_file.resolve()),
            "type": "Tabular Benchmark Features (Pre-extracted)",
            "total_samples": total_samples,
            "classes_distribution": {
                "Attack": attack_cnt,
                "Normal": normal_cnt,
            },
            "unmapped_labels": unmapped,
        },
        "model_info": {
            "model_path": str(actual_model_path.resolve()),
            "sha256": model_hash,
            "training_source": bundle.get("source", "N/A"),
            "classes": bundle.get("classes", []),
            "threshold": threshold,
            "algorithm": type(bundle.get("model", "")).__name__,
        },
        "evaluation_metrics": {
            "multiclass_5class": {
                "accuracy_percent": round(acc_5class, 2),
                "macro_f1_percent": round(macro_f1, 2),
                "weighted_f1_percent": round(weighted_f1, 2),
                "per_class": per_class_metrics,
                "confusion_matrix_5x5": {
                    "classes": classes_5,
                    "matrix": cm_5.tolist(),
                },
            },
            "binary_anomaly": {
                "accuracy_percent": round(acc_bin, 2),
                "recall_percent": round(rec_bin, 2),
                "precision_percent": round(prec_bin, 2),
                "f1_percent": round(f1_bin, 2),
                "fpr_percent": round(fpr, 2),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "speed": {
                "eval_seconds": round(eval_time, 3),
                "records_per_second": round(total_samples / max(eval_time, 0.001)),
            },
        },
    }
    output_file.write_text(json.dumps(result_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[*] Đã lưu kết quả báo cáo kiểm thử JSON có thể tái lập:")
    print(f"    -> {output_file.resolve()}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá mô hình IDS trên tập dữ liệu dạng bảng NSL-KDD Test+")
    default_data = ROOT / "dataset" / "test" / "KDDTest+.txt"
    parser.add_argument("--data", default=str(default_data),
                        help="Đường dẫn file KDDTest+.txt")
    parser.add_argument("--model", default=None, help="Đường dẫn file mô hình bundle .joblib")
    parser.add_argument("--output", default=None, help="Đường dẫn file JSON lưu kết quả")
    args = parser.parse_args()

    run_evaluation(
        Path(args.data),
        Path(args.model) if args.model else None,
        Path(args.output) if args.output else None,
    )
