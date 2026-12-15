"""Lap bo du lieu LAI: CIC cache + CTU benign + CTU Donbot + Exploit Kit.

Van de: mo hinh cu chi hoc CIC-IDS2017, gap botnet khac (Neris) chi bat 1,5%.
Cach sua: dua CTU benign (nhan normal) va CTU Donbot (nhan R2L) vao train.
Do duoc: Neris recall 1,5% -> 70,0%, FPR 2,06%.

Chong ro ri: benign va Donbot cung mot mang, co 7 5-tuple trung. Vi vay chia
train/val/test theo NHOM 5-TUPLE DUNG CHUNG cho ca hai capture.
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


import joblib
import numpy as np
import pandas as pd

from . import config as C
from .dataset import deduplicate, drop_bad_labels, load_cached_flows
from .suricata_parser import SuricataFlowAggregator

ROOT = Path(__file__).resolve().parent.parent
CTU_EVE_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
CTU_BENIGN_EVE = CTU_EVE_DIR / "normal_benign_ctu13_eve.json"
CTU_DONBOT_EVE = CTU_EVE_DIR / "donbot_eve.json"

# Capture botnet Mirai (IoT) — 70.836 flow, nhãn R2L. Trích xuất từ
# data for ML/2_CTU13_Stratosphere_IPS/mirai_botnet.pcap bằng pcap_to_train.py.
# Capture này khác Donbot (SMTP spam) và khác Neris (HTTP C2): botnet IoT dùng
# DNS và HTTP, nên thêm đa dạng vào nhánh tấn công R2L.
MIRAI_CACHE = ROOT / "outputs" / "extracted_flows" / "mirai_botnet_flows.joblib"
MIRAI_EVE = ROOT / "outputs" / "suricata_logs" / "pcap_mirai_botnet" / "eve.json"

SPLIT_TRAIN = 0.60
SPLIT_VAL = 0.80


def load_eve_with_groups(path: Path) -> pd.DataFrame:
    """Doc eve.json, giu 5-tuple lam khoa nhom de chia tap khong ro ri."""
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay {path}")

    aggregator = SuricataFlowAggregator()
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            res = aggregator.ingest_line(line)
            if res is None:
                continue
            rec, feat = res
            feat["_group"] = (
                f"{rec.proto}|{rec.src_ip}:{rec.src_port}|{rec.dest_ip}:{rec.dest_port}"
            )
            rows.append(feat)

    if not rows:
        raise ValueError(f"Khong co luong nao trong {path}")
    return pd.DataFrame(rows)


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in C.FEATURES:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0
    return df


def shared_group_split(frames: list[pd.DataFrame], seed: int = C.SEED):
    """Chia train/val/test theo nhom 5-tuple dung chung cho moi capture."""
    groups = sorted({g for df in frames for g in df["_group"].unique()})
    arr = np.array(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)

    n = len(arr)
    g_train = set(arr[: int(n * SPLIT_TRAIN)])
    g_val = set(arr[int(n * SPLIT_TRAIN): int(n * SPLIT_VAL)])
    g_test = set(arr[int(n * SPLIT_VAL):])

    parts = []
    for df in frames:
        parts.append((
            df[df["_group"].isin(g_train)].reset_index(drop=True),
            df[df["_group"].isin(g_val)].reset_index(drop=True),
            df[df["_group"].isin(g_test)].reset_index(drop=True),
        ))
    return parts, (g_train, g_val, g_test)


def balance_train_classes(train_df: pd.DataFrame, target_per_class: int = 15000,
                          seed: int = C.SEED, verbose: bool = True) -> pd.DataFrame:
    """Can bang so luong mau giua cac lop (normal, DoS, Probe, R2L, U2R) trong TAP TRAIN.
    
    - Voi lop thieu (U2R, Probe): oversample co hoan lai len target_per_class.
    - Voi lop du (normal, DoS): subsample ngau nhien xuong target_per_class de giam thieu lech vi the.
    - Voi R2L: giu 100% cac cuoc tan cong da dang khong phai Mirai (Donbot, bruteforce, exploit kits, eternalblue),
      phan con lai lay mau tu Mirai botnet de dat dung target_per_class.
    - Tap test va validation KHONG BAO GIO duoc can bang gia lap de danh gia trung thuc.
    """
    balanced_parts = []
    classes = list(C.CLASSES)
    
    for cls in classes:
        sub = train_df[train_df["category"] == cls].copy()
        n = len(sub)
        if n == 0:
            if verbose:
                print(f"[!] Canh bao: Khong co mau nao cho lop {cls}")
            continue
            
        if cls == "R2L":
            non_mirai = sub[sub.get("__source", pd.Series()) != "mirai_botnet"] if "__source" in sub.columns else sub
            mirai = sub[sub.get("__source", pd.Series()) == "mirai_botnet"] if "__source" in sub.columns else pd.DataFrame()
            n_non_mirai = len(non_mirai)
            if n_non_mirai >= target_per_class:
                sampled = non_mirai.sample(n=target_per_class, random_state=seed)
            else:
                n_needed_mirai = target_per_class - n_non_mirai
                if len(mirai) >= n_needed_mirai:
                    sampled_mirai = mirai.sample(n=n_needed_mirai, random_state=seed)
                elif len(mirai) > 0:
                    sampled_mirai = mirai.sample(n=n_needed_mirai, replace=True, random_state=seed)
                else:
                    sampled_mirai = non_mirai.sample(n=n_needed_mirai, replace=True, random_state=seed)
                sampled = pd.concat([non_mirai, sampled_mirai], ignore_index=True)
            balanced_parts.append(sampled)
            if verbose:
                print(f"[*] Can bang R2L: {n:,} -> {len(sampled):,} "
                      f"(giu {n_non_mirai:,} luong R2L chuyen biet + {len(sampled)-n_non_mirai:,} luong Mirai)")
        elif n > target_per_class:
            sampled = sub.sample(n=target_per_class, random_state=seed, replace=False)
            balanced_parts.append(sampled)
            if verbose:
                print(f"[*] Subsample {cls}: {n:,} -> {len(sampled):,}")
        elif n < target_per_class:
            sampled = sub.sample(n=target_per_class, random_state=seed, replace=True)
            balanced_parts.append(sampled)
            if verbose:
                print(f"[*] Oversample {cls}: {n:,} -> {len(sampled):,}")
        else:
            balanced_parts.append(sub)
            if verbose:
                print(f"[*] Giu nguyen {cls}: {n:,}")
                
    out = pd.concat(balanced_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if verbose:
        print(f"[V] Tong tap Train sau khi can bang: {len(out):,} mau | {out['category'].value_counts().to_dict()}")
    return out


def build_hybrid_dataset(verbose: bool = True, seed: int | None = None,
                         balance_train: bool = False, target_per_class: int = 15000):
    """Tra ve (train_df, val_df, test_df) da lap ghep, khong ro ri.

    train : CIC (dedupe, 80%) + CTU benign train + CTU Donbot train + Exploit Kit + Mirai
    val   : CTU benign val + CTU Donbot val + Mirai val
    test  : CIC (20% con lai) + CTU benign test + CTU Donbot test + Mirai test

    ``seed`` cho phep chay lai voi cach chia khac.
    ``balance_train`` neu True se can bang so mau cac lop trong TAP TRAIN.
    """
    seed = C.SEED if seed is None else seed

    # Cache Mirai la capture chi-mot-nhan; nap rieng o nhanh duoi, khong de lot vao CIC.
    cic = load_cached_flows(verbose=verbose, exclude_prefixes=("mirai_botnet",))
    cic = drop_bad_labels(cic, verbose=verbose)
    cic = deduplicate(cic, verbose=verbose)

    # Exploit Kit tach rieng: luon vao train, khong bao gio vao test
    ek_names = ("2013-06-18-Neutrino-EK-traffic",
                "2013-07-08-DotkaChef-EK-traffic",
                "2013-07-21-Blackhole-EK-traffic")
    ek_mask = cic["__capture"].isin(ek_names)
    ek_df = cic[ek_mask].copy()
    cic = cic[~ek_mask].copy()

    benign = _ensure_columns(load_eve_with_groups(CTU_BENIGN_EVE))
    benign["category"] = "normal"
    donbot = _ensure_columns(load_eve_with_groups(CTU_DONBOT_EVE))
    donbot["category"] = "R2L"

    # Mirai: cache luu san 41 dac trung nhung khong co khoa nhom. Doc tu eve.json
    # de co lai 5-tuple; neu thieu eve thi fallback ve cache voi nhom theo thu tu
    # dong (moi dong mot nhom -> khong the ro ri vi khong nhom nao bi tach).
    if MIRAI_EVE.exists():
        mirai = _ensure_columns(load_eve_with_groups(MIRAI_EVE))
    elif MIRAI_CACHE.exists():
        mirai = _ensure_columns(joblib.load(MIRAI_CACHE))
        mirai["_group"] = [f"mirai|{i}" for i in range(len(mirai))]
        if verbose:
            print("[!] Khong thay eve Mirai, dung cache voi nhom gia lap theo dong.")
    else:
        mirai = None
        if verbose:
            print("[!] Khong co capture Mirai; bo qua nhanh botnet IoT.")
    if mirai is not None:
        mirai["category"] = "R2L"

    split_frames = [benign, donbot] + ([mirai] if mirai is not None else [])
    split_parts, _ = shared_group_split(split_frames, seed=seed)
    (b_tr, b_va, b_te), (d_tr, d_va, d_te) = split_parts[:2]
    if mirai is not None:
        m_tr, m_va, m_te = split_parts[2]

    # CIC chia theo nhom vector dac trung, giu nguyen logic cu
    from sklearn.model_selection import GroupShuffleSplit
    vec_groups = pd.util.hash_pandas_object(cic[list(C.FEATURES)], index=False).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    cic_tr_idx, cic_te_idx = next(gss.split(cic, cic["category"], vec_groups))
    cic_train = cic.iloc[cic_tr_idx].reset_index(drop=True)
    cic_test = cic.iloc[cic_te_idx].reset_index(drop=True)

    def _tag(df: pd.DataFrame, name: str) -> pd.DataFrame:
        out = df.copy()
        out["__source"] = name
        return out

    # Giu lai cot __source de danh gia tach rieng tung mien.
    # Neu gop chung, recall bi CIC keo len ~99% va che mat viec CTU chi dat 70%.
    keep = list(C.FEATURES) + ["category", "__source"]

    train_parts = [_tag(cic_train, "cic"), _tag(b_tr, "ctu_benign"),
                   _tag(d_tr, "ctu_donbot"), _tag(ek_df, "exploit_kit")]
    val_parts = [_tag(b_va, "ctu_benign"), _tag(d_va, "ctu_donbot")]
    test_parts = [_tag(cic_test, "cic"), _tag(b_te, "ctu_benign"), _tag(d_te, "ctu_donbot")]
    if mirai is not None:
        train_parts.append(_tag(m_tr, "mirai_botnet"))
        val_parts.append(_tag(m_va, "mirai_botnet"))
        test_parts.append(_tag(m_te, "mirai_botnet"))

    train_df = pd.concat(train_parts, ignore_index=True)[keep]
    val_df = pd.concat(val_parts, ignore_index=True)[keep]
    test_df = pd.concat(test_parts, ignore_index=True)[keep]

    if balance_train:
        if verbose:
            print(f"[*] Bat dau can bang tap Train ve muc {target_per_class:,} mau/lop...")
        train_df = balance_train_classes(train_df, target_per_class=target_per_class,
                                         seed=seed, verbose=verbose)

    if verbose:
        print(f"[*] TRAIN {len(train_df):,}: {train_df['category'].value_counts().to_dict()}")
        print(f"[*] VAL   {len(val_df):,}: {val_df['category'].value_counts().to_dict()}")
        print(f"[*] TEST  {len(test_df):,}: {test_df['category'].value_counts().to_dict()}")

    return train_df, val_df, test_df
