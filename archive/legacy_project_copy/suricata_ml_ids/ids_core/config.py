"""Central configuration: paths, dataset schema, attack taxonomy and run settings.

Everything that more than one step needs lives here, so a student can read one
file and know every constant the system uses.
"""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("IDS_DATA_DIR", ROOT / "data" / "nsl-kdd"))
OUT_DIR = Path(os.environ.get("IDS_OUT_DIR", ROOT / "outputs"))
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
BUNDLE_PATH = MODEL_DIR / "ids_bundle.joblib"

SEED = 42          # one seed for every random operation -> reproducible numbers
VAL_SIZE = 0.20    # share of KDDTrain+ held out as the in-distribution validation set

# ----------------------------------------------------------------------------- dataset files
# Official NSL-KDD files (UNB CIC). Mirror on GitHub, used only if a file is missing locally.
NSL_KDD_BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
NSL_KDD_FILES = {
    # key: (file name, expected number of records)
    "train": ("KDDTrain+.txt", 125_973),
    "test": ("KDDTest+.txt", 22_544),
    "test21": ("KDDTest-21.txt", 11_850),     # records that not all 21 reference learners got right
    "train20": ("KDDTrain+_20Percent.txt", 25_192),
}

# ----------------------------------------------------------------------------- schema
FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]

CATEGORICAL = ["protocol_type", "service", "flag"]
DROPPED = ["num_outbound_cmds"]                      # always 0 in KDDTrain+ -> carries no information
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL + DROPPED]          # 37 columns

# Counts, byte volumes and durations: heavy right tail -> log1p before scaling.
HEAVY_TAILED = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]
# Rates (already in [0, 1]) and 0/1 flags: used as they are.
BOUNDED = [c for c in NUMERIC if c not in HEAVY_TAILED]                     # 20 columns

# ----------------------------------------------------------------------------- labels
CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]
ATTACK_CLASSES = CLASSES[1:]

# Attack type -> category. Includes the 17 attack types that appear only in KDDTest+.
# With this mapping KDDTest+ has DoS 7,458 / Probe 2,421 / R2L 2,754 / U2R 200 records,
# the split most papers report. (Some papers put httptunnel in R2L and worm in DoS.)
_TAXONOMY = {
    "DoS": ["back", "land", "neptune", "pod", "smurf", "teardrop",
            "apache2", "mailbomb", "processtable", "udpstorm"],
    "Probe": ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"],
    "R2L": ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient",
            "warezmaster", "named", "sendmail", "snmpgetattack", "snmpguess", "xlock",
            "xsnoop", "worm"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "rootkit",
            "ps", "sqlattack", "xterm", "httptunnel"],
}
ATTACK_CATEGORY = {"normal": "normal"}
ATTACK_CATEGORY.update({attack: cat for cat, attacks in _TAXONOMY.items() for attack in attacks})

# Alert severity used by the detector (a SOC triage convention, not part of the dataset).
SEVERITY = {"Probe": "low", "DoS": "medium", "R2L": "high", "U2R": "critical"}


# ----------------------------------------------------------------------------- run settings
def settings(fast: bool = False) -> dict:
    """Knobs that trade accuracy of the demo for speed.

    fast=True trains on the official 20% subset with smaller forests so the whole
    system runs in about a minute on a laptop (good for live demos). The numbers in
    the lecture come from the full run (fast=False).
    """
    if fast:
        return dict(train_file="train20", n_trees=60, rfe_sample=6_000, grid_sample=8_000,
                    perm_sample=2_000, perm_repeats=2, smote_cap=6_000, stream_records=2_000)
    return dict(train_file="train", n_trees=200, rfe_sample=20_000, grid_sample=30_000,
                perm_sample=6_000, perm_repeats=3, smote_cap=20_000, stream_records=None)


def ensure_dirs() -> None:
    for d in (FIG_DIR, TABLE_DIR, MODEL_DIR, METRIC_DIR):
        d.mkdir(parents=True, exist_ok=True)
