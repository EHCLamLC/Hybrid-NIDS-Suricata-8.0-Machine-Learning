"""Load NSL-KDD: download missing files, parse them, add the targets used in the case study.

Columns added to every split:
    category   normal / DoS / Probe / R2L / U2R   (multiclass target)
    is_attack  0 = normal, 1 = attack             (binary target)
    is_novel   True for test attacks whose type never appears in the training data
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


# ----------------------------------------------------------------------------- files
def _count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def find_file(key: str, data_dir: Path | None = None) -> Path:
    """Return the local path of a dataset file (.txt or .csv); download it if missing."""
    data_dir = Path(data_dir or C.DATA_DIR)
    name, expected = C.NSL_KDD_FILES[key]
    for candidate in (data_dir / name, (data_dir / name).with_suffix(".csv")):
        if candidate.exists():
            return candidate

    data_dir.mkdir(parents=True, exist_ok=True)
    url = C.NSL_KDD_BASE_URL + name
    target = data_dir / name
    partial = target.with_name(target.name + ".part")
    print(f"[data] {name} not found in {data_dir} -> downloading from {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
    except OSError as exc:  # no internet in the lab room, proxy, ...
        partial.unlink(missing_ok=True)
        raise SystemExit(
            f"Could not download {name} ({exc}).\n"
            f"Copy the NSL-KDD files ({', '.join(f for f, _ in C.NSL_KDD_FILES.values())}) "
            f"into {data_dir} and run again."
        ) from exc
    partial.replace(target)
    lines = _count_lines(target)
    if lines != expected:
        print(f"[data] WARNING: {name} has {lines:,} lines, expected {expected:,}")
    return target


# ----------------------------------------------------------------------------- parsing
def _looks_numeric(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def read_records(path: Path | str) -> pd.DataFrame:
    """Read an NSL-KDD style file with or without a header row.

    Accepts 43 columns (41 features + label + difficulty, the official format),
    42 columns (no difficulty) or 41 columns (unlabelled traffic, e.g. live input).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first_field = f.readline().split(",")[0].strip().strip('"')
    has_header = not _looks_numeric(first_field)
    df = pd.read_csv(path, header=0 if has_header else None, skipinitialspace=True)

    n_cols = df.shape[1]
    if n_cols == 43:
        df.columns = C.COLUMNS
    elif n_cols == 42:
        df.columns = C.FEATURES + ["label"]
    elif n_cols == 41:
        df.columns = C.FEATURES
    else:
        raise ValueError(f"{path.name}: expected 41-43 columns in NSL-KDD format, found {n_cols}")

    for col in C.CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()
    if "label" in df.columns:
        # KDD Cup 99 files end labels with a dot ("neptune."): strip it.
        df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add `category` and `is_attack` from the attack-type label."""
    labels = set(df["label"].unique())
    if labels <= {"normal", "anomaly"}:
        raise ValueError(
            "This file only has normal/anomaly labels (a binary re-packaging of NSL-KDD). "
            "The case study needs the attack-type labels of the official files."
        )
    df["category"] = df["label"].map(C.ATTACK_CATEGORY)
    unknown = sorted(df.loc[df["category"].isna(), "label"].unique())
    if unknown:
        raise ValueError(f"Attack labels missing from config.ATTACK_CATEGORY: {unknown}")
    df["is_attack"] = (df["category"] != "normal").astype(int)
    return df


def load_split(key: str, data_dir: Path | None = None) -> pd.DataFrame:
    return add_targets(read_records(find_file(key, data_dir)))


def load_nsl_kdd(fast: bool = False, data_dir: Path | None = None):
    """Return (train, test, test21) DataFrames with targets and the `is_novel` flag."""
    train = load_split(C.settings(fast)["train_file"], data_dir)
    test = load_split("test", data_dir)
    test21 = load_split("test21", data_dir)
    known_types = set(train["label"])
    for df in (train, test, test21):
        df["is_novel"] = (df["is_attack"] == 1) & ~df["label"].isin(known_types)
    return train, test, test21


def train_val_split(train: pd.DataFrame):
    """Stratified hold-out split of the training file (same distribution as training)."""
    tr, va = train_test_split(train, test_size=C.VAL_SIZE, stratify=train["category"],
                              random_state=C.SEED)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def features_only(df: pd.DataFrame) -> pd.DataFrame:
    """The 41 raw input columns (what a sensor would actually send)."""
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing NSL-KDD columns: {missing}")
    return df[C.FEATURES]


def stratified_sample(df: pd.DataFrame, n: int, by: str = "category", seed: int = C.SEED) -> pd.DataFrame:
    """Sample about n rows keeping class proportions, but keep every row of tiny classes."""
    if n >= len(df):
        return df
    frac = n / len(df)
    parts = []
    for _, group in df.groupby(by, sort=False):
        k = max(int(round(len(group) * frac)), min(len(group), 10))
        parts.append(group.sample(n=k, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def describe_split(df: pd.DataFrame) -> pd.Series:
    counts = df["category"].value_counts().reindex(C.CLASSES, fill_value=0)
    counts.name = "records"
    return counts


def as_float_matrix(x) -> np.ndarray:
    return np.asarray(x, dtype=float)
