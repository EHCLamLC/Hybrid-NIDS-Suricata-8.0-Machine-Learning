"""Chuyển đổi UNSW-NB15 testing-set sang schema 41 đặc trưng NSL-KDD,
để bổ sung dữ liệu cho các lớp thiểu số (R2L, U2R) thiếu trong KDDTrain+.

Ánh xạ nhãn UNSW-NB15 -> 5 lớp NSL-KDD:
  Normal         -> normal
  DoS            -> DoS
  Reconnaissance -> Probe
  Fuzzers        -> Probe
  Analysis       -> Probe
  Generic        -> R2L
  Backdoor       -> U2R
  Shellcode      -> U2R
  Worms          -> U2R
  Exploits       -> U2R

Các đặc trưng trực tiếp có trong UNSW-NB15 được ánh xạ 1-1. Các đặc trưng
tốc độ luồng (count, srv_count, serror_rate, ... 29 cột) không thể tính
đúng nghĩa vì UNSW-NB15 không cung cấp địa chỉ IP / nhiều luồng liên tiếp,
-> gán giá trị mặc định (0 hoặc 1 cho count-type, 1.0 cho same_srv_rate).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if ROOT.name in ("1_training", "2_detection", "3_monitoring", "tools"):
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C

UNSW_FILE = ROOT / "dataset" / "test" / "UNSW_NB15_testing-set.csv"
OUT_FILE = ROOT / "dataset" / "train" / "unsw_nb15_converted_to_nsl.csv"

# UNSW service -> NSL-KDD service
SERVICE_MAP = {
    "http": "http", "dns": "domain_u", "smtp": "smtp", "ftp": "ftp",
    "ftp-data": "ftp_data", "pop3": "pop_3", "ssh": "ssh", "ssl": "http",
    "snmp": "snmp", "dhcp": "dhcp", "radius": "auth", "irc": "irc",
    "-": "private",
}

# UNSW state -> NSL-KDD flag
STATE_MAP = {
    "FIN": "SF", "INT": "S0", "CON": "S0", "REQ": "S0", "ACC": "SF",
    "RST": "REJ", "CLO": "SF", "-": "S0",
}

# UNSW proto -> NSL-KDD protocol_type
PROTO_MAP = {
    "tcp": "tcp", "udp": "udp", "icmp": "icmp", "arp": "other",
}


def map_attack_cat(cat: str) -> str:
    c = str(cat).strip().lower()
    if c == "normal":
        return "normal"
    if c == "dos":
        return "DoS"
    if c in ("reconnaissance", "fuzzers", "analysis"):
        return "Probe"
    if c == "generic":
        return "R2L"
    if c in ("backdoor", "shellcode", "worms", "exploits"):
        return "U2R"
    return "R2L"  # fallback cho unseen


def convert(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # 1. duration
    out["duration"] = pd.to_numeric(df["dur"], errors="coerce").fillna(0.0).astype(float)

    # 2. protocol_type
    out["protocol_type"] = df["proto"].map(PROTO_MAP).fillna("other")

    # 3. service
    out["service"] = df["service"].map(SERVICE_MAP).fillna("private")

    # 4. flag
    out["flag"] = df["state"].map(STATE_MAP).fillna("S0")

    # 5-6. bytes
    out["src_bytes"] = pd.to_numeric(df["sbytes"], errors="coerce").fillna(0).astype(float)
    out["dst_bytes"] = pd.to_numeric(df["dbytes"], errors="coerce").fillna(0).astype(float)

    # 7-11. không có trong UNSW -> 0
    for c in ["land", "wrong_fragment", "urgent", "hot", "num_failed_logins"]:
        out[c] = 0

    # 12. logged_in
    out["logged_in"] = pd.to_numeric(df.get("is_ftp_login", 0), errors="coerce").fillna(0).astype(int)

    # 13-21. không có trong UNSW -> 0
    for c in ["num_compromised", "root_shell", "su_attempted", "num_root",
              "num_file_creations", "num_shells", "num_access_files",
              "num_outbound_cmds", "is_host_login", "is_guest_login"]:
        out[c] = 0

    # 22-41. traffic-rate features không có -> mặc định (luồng đơn lẻ)
    out["count"] = 1
    out["srv_count"] = 1
    out["serror_rate"] = 0.0
    out["srv_serror_rate"] = 0.0
    out["rerror_rate"] = 0.0
    out["srv_rerror_rate"] = 0.0
    out["same_srv_rate"] = 1.0
    out["diff_srv_rate"] = 0.0
    out["srv_diff_host_rate"] = 0.0
    out["dst_host_count"] = 1
    out["dst_host_srv_count"] = 1
    out["dst_host_same_srv_rate"] = 1.0
    out["dst_host_diff_srv_rate"] = 0.0
    out["dst_host_same_src_port_rate"] = 1.0
    out["dst_host_srv_diff_host_rate"] = 0.0
    out["dst_host_serror_rate"] = 0.0
    out["dst_host_srv_serror_rate"] = 0.0
    out["dst_host_rerror_rate"] = 0.0
    out["dst_host_srv_rerror_rate"] = 0.0

    # label
    out["category"] = df["attack_cat"].map(map_attack_cat)
    out["label"] = df["attack_cat"]
    out["difficulty"] = 0
    out["source"] = "unsw_nb15"

    # chỉ giữ các dòng có category hợp lệ
    out = out[out["category"].isin(C.CLASSES)].copy()
    return out


def main() -> None:
    print(f"[*] Đọc UNSW-NB15: {UNSW_FILE.name}")
    df = pd.read_csv(UNSW_FILE)
    print(f"    -> {len(df):,} bản ghi | attack_cat: {df['attack_cat'].value_counts().to_dict()}")

    out = convert(df)
    print(f"    -> Sau khi chuyển đổi: {len(out):,} bản ghi hợp lệ")
    print(f"    -> Phân bố 5 lớp: {out['category'].value_counts().to_dict()}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8")
    print(f"[OK] Đã lưu: {OUT_FILE}")


if __name__ == "__main__":
    main()
