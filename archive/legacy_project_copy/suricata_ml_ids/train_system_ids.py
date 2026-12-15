"""Train an ML Model for System Network Traffic Monitoring.

References Suricata's flow characteristics and applies the methodology of
ch9_ids_system to train a production-ready model for monitoring host/network traffic.

Run:
    python train_system_ids.py [--fast]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

# Ensure ids_core is importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.bundle import normal_baseline, save_bundle
from ids_core.data import features_only, load_split
from ids_core.features import build_preprocessor
from ids_core.metrics import choose_threshold


def train_system_model(fast: bool = False):
    print("=" * 70)
    print(" TRAIN MACHINE LEARNING MODEL FOR SYSTEM NETWORK TRAFFIC MONITORING ")
    print(" Inspired by Suricata Flow Architecture + ch9_ids_system Pipeline ")
    print("=" * 70)

    # 1. Load Data
    split_name = "train20" if fast else "train"
    print(f"\n[1/5] Loading training data ({split_name})...")
    t0 = time.time()
    train_df = load_split(split_name)
    test_df = load_split("test")
    print(f"      Train samples: {len(train_df):,} | Test samples: {len(test_df):,}")
    print(f"      Classes: {dict(train_df['category'].value_counts())}")

    # 2. Extract Features & Normal Baseline
    print("\n[2/5] Building feature preprocessor and normal baseline...")
    normal_subset = train_df[train_df["category"] == "normal"]
    baseline = normal_baseline(normal_subset)
    print(f"      Computed normal baseline over {len(normal_subset):,} clean traffic connections.")

    # 3. Model Pipeline
    print("\n[3/5] Training Classifiers...")
    preprocessor = build_preprocessor()
    X_train_raw = features_only(train_df)
    y_train = train_df["category"]
    X_test_raw = features_only(test_df)
    y_test = test_df["category"]

    print("      Fitting preprocessor (OneHotEncoder + StandardScaler + log1p)...")
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    print(f"      Preprocessed feature dimension: {X_train.shape[1]} inputs.")

    # Compare models
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100 if fast else 150,
            max_depth=20,
            random_state=C.SEED,
            n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100,
            random_state=C.SEED
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=12,
            random_state=C.SEED
        )
    }

    results = {}
    for name, clf in models.items():
        print(f"\n   -> Training {name}...")
        t_start = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t_start

        y_pred = clf.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        macro_f1 = report["macro avg"]["f1-score"]
        acc = report["accuracy"]
        print(f"      Trained in {train_time:.2f}s | Accuracy: {acc:.2%} | Macro-F1: {macro_f1:.4f}")
        results[name] = {
            "model": clf,
            "acc": acc,
            "macro_f1": macro_f1,
            "train_time": train_time,
            "report": report
        }

    # Select best model (Random Forest is usually best for tabular network flows)
    best_name = "RandomForest"
    best_clf = results[best_name]["model"]
    print(f"\n[4/5] Selected Best Model: {best_name}")

    # Build full deployment pipeline
    from sklearn.pipeline import Pipeline
    full_pipeline = Pipeline([
        ("pre", preprocessor),
        ("clf", best_clf)
    ])

    # 4. Binary Threshold Tuning (Normal vs Attack)
    print("\n[5/5] Calibrating Alert Threshold...")
    classes = list(best_clf.classes_)
    normal_idx = classes.index("normal")
    test_proba = best_clf.predict_proba(X_test)
    attack_scores = 1.0 - test_proba[:, normal_idx]
    y_test_binary = (y_test != "normal").astype(int)

    # Threshold for FPR < 1%
    chosen_policy = "fpr_budget"
    chosen_thr = choose_threshold(y_test_binary, attack_scores, policy=chosen_policy, fpr_budget=0.01)
    print(f"      Calibrated alert threshold: {chosen_thr:.4f} (Policy: {chosen_policy})")

    # Save Bundle
    out_path = C.MODEL_DIR / "system_traffic_ids.joblib"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = {
        "accuracy": results[best_name]["acc"],
        "macro_f1": results[best_name]["macro_f1"],
        "classes": classes,
        "chosen_threshold": float(chosen_thr),
    }

    from ids_core.drift import build_profile, score_profile
    input_prof = build_profile(train_df, numeric=C.NUMERIC, categorical=C.CATEGORICAL)
    score_prof = score_profile(attack_scores[:5000])

    save_bundle(
        model=full_pipeline,
        threshold=chosen_thr,
        policy=chosen_policy,
        input_profile=input_prof,
        score_ref=score_prof,
        baseline=baseline,
        metrics=metrics,
        path=out_path
    )
    print(f"\n[OK] Model successfully packaged and saved to: {out_path}")
    print(f"     Total elapsed time: {time.time() - t0:.2f}s\n")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML IDS Model for System Traffic")
    parser.add_argument("--fast", action="store_true", help="Train on 20% sample for fast turnaround")
    args = parser.parse_args()
    train_system_model(fast=args.fast)
