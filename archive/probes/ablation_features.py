"""Ablation: which feature groups drive false positives on unseen data?

Measures every configuration on two sets:
  - in-dist : the held-out test split of the training pool (must stay >= 0.90)
  - external: CTU-13 benign capture (1,026 flows) and CTU-13 Donbot (9,172 flows)

Configurations:
  FULL            all 41 features
  NO_SATURATED    drop count, srv_count, dst_host_count, dst_host_srv_count
  NO_DEAD         drop the 12 features Suricata always returns 0
  NO_BOTH         drop both groups
  NO_BOTH_NO_SVC  drop both groups and `service`
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.features import log1p_nonneg
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
CTU_BENIGN = CTU_DIR / "normal_benign_ctu13_eve.json"
CTU_ATTACK = CTU_DIR / "donbot_eve.json"

SATURATED = ["count", "srv_count", "dst_host_count", "dst_host_srv_count"]
DEAD = [
    "hot", "num_failed_logins", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login",
]

FEATURE_SETS = {
    "FULL": list(C.FEATURES),
    "NO_SATURATED": [f for f in C.FEATURES if f not in SATURATED],
    "NO_DEAD": [f for f in C.FEATURES if f not in DEAD],
    "NO_BOTH": [f for f in C.FEATURES if f not in SATURATED + DEAD],
    "NO_BOTH_NO_SVC": [f for f in C.FEATURES if f not in SATURATED + DEAD + ["service"]],
}


def build_preprocessor(feats: list[str]) -> ColumnTransformer:
    cats = [c for c in C.CATEGORICAL if c in feats]
    heavy = [c for c in C.HEAVY_TAILED if c in feats]
    bounded = [c for c in C.BOUNDED if c in feats]
    blocks = []
    if cats:
        blocks.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    if heavy:
        blocks.append(("heavy", Pipeline([
            ("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), heavy))
    if bounded:
        blocks.append(("bounded", "passthrough", bounded))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def load_eve(path: Path) -> pd.DataFrame:
    agg = SuricataFlowAggregator()
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                rows.append(res[1])
    return pd.DataFrame(rows)


def evaluate(name: str, feats: list[str], train_df, test_df, benign, attack):
    model = Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=24, min_samples_leaf=3,
            random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])
    t0 = time.time()
    model.fit(train_df[feats], train_df["category"])

    y = test_df["category"].to_numpy()
    pred = model.predict(test_df[feats])
    acc = accuracy_score(y, pred)

    classes = list(model.named_steps["clf"].classes_)
    normal_idx = classes.index("normal")

    b_proba = model.predict_proba(benign[feats])
    b_score = 1.0 - b_proba[:, normal_idx]
    b_pred = model.named_steps["clf"].classes_[b_proba.argmax(axis=1)]
    benign_acc = float((b_pred == "normal").mean())
    benign_fpr = 1.0 - benign_acc

    a_proba = model.predict_proba(attack[feats])
    a_score = 1.0 - a_proba[:, normal_idx]
    a_pred = model.named_steps["clf"].classes_[a_proba.argmax(axis=1)]
    attack_recall = float((a_pred != "normal").mean())

    print(f"  {name:<16} n_feat={len(feats):>2}  "
          f"in-dist acc={acc:.4f}  "
          f"CTU benign acc={benign_acc:.4f} (FPR={benign_fpr:.4f})  "
          f"CTU attack recall={attack_recall:.4f}  ({time.time() - t0:.0f}s)")
    return {
        "config": name, "n_feat": len(feats), "in_dist_acc": acc,
        "ctu_benign_acc": benign_acc, "ctu_benign_fpr": benign_fpr,
        "ctu_attack_recall": attack_recall,
        "mean_score_benign": float(b_score.mean()),
        "mean_score_attack": float(a_score.mean()),
    }


def main() -> None:
    print("Dang nap du lieu...")
    train_df, test_df = build_dataset(verbose=False)
    print(f"  train={len(train_df):,}  test={len(test_df):,}")

    benign = load_eve(CTU_BENIGN)
    attack = load_eve(CTU_ATTACK)
    print(f"  CTU benign={len(benign):,}  CTU attack={len(attack):,}")

    print()
    print("=" * 118)
    print(" ABLATION: ANH HUONG CUA TUNG NHOM DAC TRUNG")
    print("=" * 118)
    results = []
    for name, feats in FEATURE_SETS.items():
        results.append(evaluate(name, feats, train_df, test_df, benign, attack))

    df = pd.DataFrame(results)
    print()
    print(df.to_string(index=False))
    out = ROOT / "outputs" / "metrics" / "ablation_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {out}")


if __name__ == "__main__":
    main()
