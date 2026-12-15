"""The deployable artefact: fitted pipeline + alert threshold + monitoring reference.

Saved once by step s07 and loaded by the streaming simulation (s11) and detect.py.
Keeping preprocessing, threshold and reference statistics together is what makes
offline training and online inference consistent.
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config as C
from .data import features_only
from .drift import profile_psi
from .features import log1p_nonneg


def normal_baseline(train_normal: pd.DataFrame) -> dict:
    """Per-feature statistics of normal traffic, used to explain why a record looks unusual."""
    base = {"numeric": {}, "categorical": {}}
    for col in C.NUMERIC:
        v = train_normal[col].to_numpy(dtype=float)
        if col in C.HEAVY_TAILED:
            v = log1p_nonneg(v)
        floor = 0.10 if col in C.HEAVY_TAILED else 0.05
        base["numeric"][col] = {"mean": float(v.mean()), "std": float(max(v.std(), floor)),
                                "median_raw": float(train_normal[col].median())}
    for col in C.CATEGORICAL:
        base["categorical"][col] = train_normal[col].astype(str).value_counts(normalize=True).to_dict()
    return base


def save_bundle(model, threshold: float, policy: str, input_profile: dict, score_ref: dict,
                baseline: dict, metrics: dict, path: Path | None = None) -> Path:
    path = Path(path or C.BUNDLE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model, "threshold": float(threshold), "policy": policy,
        "classes": list(model.classes_), "features": C.FEATURES,
        "input_profile": input_profile, "score_profile": score_ref, "normal_baseline": baseline,
        "metrics": metrics,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: Path | None = None) -> dict:
    path = Path(path or C.BUNDLE_PATH)
    if not path.exists():
        raise SystemExit(f"Model bundle not found at {path}. Train it first: python run_all.py")
    bundle = joblib.load(path)
    if bundle["versions"]["sklearn"] != sklearn.__version__:
        print(f"[bundle] note: trained with scikit-learn {bundle['versions']['sklearn']}, "
              f"running {sklearn.__version__}. Retrain if you see errors.")
    return bundle


def score_records(bundle: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score raw records -> attack score, alert flag, predicted category, severity."""
    model = bundle["model"]
    thr = bundle["threshold"] if threshold is None else threshold
    proba = model.predict_proba(features_only(df))
    classes = np.array(bundle["classes"])
    normal_idx = int(np.where(classes == "normal")[0][0])
    attack_idx = np.array([i for i in range(len(classes)) if i != normal_idx])
    score = 1.0 - proba[:, normal_idx]
    best_attack = classes[attack_idx][proba[:, attack_idx].argmax(axis=1)]
    alert = score >= thr
    category = np.where(alert, best_attack, "normal")
    return pd.DataFrame({
        "score": score,
        "alert": alert,
        "category": category,
        "severity": pd.Series(category).map(C.SEVERITY).fillna("none").to_numpy(),
    }, index=df.index)


def explain_record(bundle: dict, row: pd.Series, top: int = 3) -> list[str]:
    """Top reasons a record deviates from the normal-traffic baseline (heuristic, not SHAP)."""
    base = bundle["normal_baseline"]
    reasons = []
    for col, st in base["numeric"].items():
        x = float(row[col])
        v = float(log1p_nonneg(x)) if col in C.HEAVY_TAILED else x
        z = (v - st["mean"]) / st["std"]
        reasons.append((abs(z), f"{col}={x:g} (normal median {st['median_raw']:g})"))
    for col, freq in base["categorical"].items():
        share = freq.get(str(row[col]), 0.0)
        if share < 0.01:
            reasons.append((4.0 + 4.0 * (0.01 - share) / 0.01,
                            f"{col}={row[col]} ({share:.2%} of normal traffic)"))
    reasons.sort(key=lambda t: t[0], reverse=True)
    return [text for _, text in reasons[:top]]


def batch_drift(bundle: dict, df: pd.DataFrame, scores: np.ndarray) -> dict:
    """Label-free drift check for one batch: worst input-feature PSI and score PSI."""
    feature_psi = {f: profile_psi(p, df[f]) for f, p in bundle["input_profile"].items()}
    worst = max(feature_psi, key=feature_psi.get)
    return {"score_psi": profile_psi(bundle["score_profile"], scores),
            "worst_feature": worst, "worst_feature_psi": feature_psi[worst]}
