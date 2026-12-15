"""Ba phep do de dua recall Neris tu 66,13% len >= 70% ma khong lam FPR xau them.

1. Luong sach nao bi bao nham tren Scenario 50 (cong, dich vu, host).
2. Quet nguong: muc recall nao dat duoc ung voi FPR nao.
3. Them capture sach KHAC (normal_eve.json, da kiem chung khong trung luong voi
   Scenario 50) vao train thi FPR giam bao nhieu.

Luu y chong ro ri:
  normal_eve.json va normal_benign_ctu13_eve.json la hai capture khac nhau
  (kiem tra truoc do: 1.777 dong flow moi ben, 0 dong trung).
  Donbot dung de train, Neris dung de test: hai botnet khac nhau.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.dataset import build_dataset
from ids_core.features import log1p_nonneg
from ids_core.suricata_parser import SuricataFlowAggregator

CTU_DIR = ROOT / "samples_pcap" / "ctu13_new" / "eve"
CACHE = ROOT / "outputs" / "extracted_flows"
LOG_DIR = ROOT / "outputs" / "suricata_logs"
NERIS_EVE = LOG_DIR / "pcap_ctu13_neris_botnet" / "eve.json"


def load_eve(path: Path) -> pd.DataFrame:
    agg = SuricataFlowAggregator()
    rows, recs = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"event_type":"flow"' not in line and '"event_type":"netflow"' not in line:
                continue
            res = agg.ingest_line(line)
            if res is not None:
                rec, feat = res
                rows.append(feat)
                recs.append(rec)
    df = pd.DataFrame(rows)
    df["_src_ip"] = [r.src_ip for r in recs]
    df["_dest_ip"] = [r.dest_ip for r in recs]
    df["_dest_port"] = [r.dest_port for r in recs]
    return df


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


def ensure(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in feats:
        if c not in df.columns:
            df[c] = "-" if c in C.CATEGORICAL else 0
    return df


def make_model(feats):
    return Pipeline([
        ("pre", build_preprocessor(feats)),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=3,
            random_state=C.SEED, n_jobs=-1, class_weight="balanced")),
    ])


def score_of(model, df, feats):
    classes = np.asarray(model.named_steps["clf"].classes_)
    normal_idx = int(np.where(classes == "normal")[0][0])
    proba = model.predict_proba(df[feats])
    return 1.0 - proba[:, normal_idx]


def main() -> None:
    feats = list(C.FEATURES)
    cic_train, cic_test = build_dataset(verbose=False)

    donbot = ensure(load_eve(CTU_DIR / "donbot_eve.json"), feats)
    donbot["category"] = "R2L"

    ek_frames = [joblib.load(CACHE / f"{n}_flows.joblib")
                 for n in ("2013-06-18-Neutrino-EK-traffic", "2013-07-08-DotkaChef-EK-traffic",
                           "2013-07-21-Blackhole-EK-traffic")
                 if (CACHE / f"{n}_flows.joblib").exists()]
    ek = ensure(pd.concat(ek_frames, ignore_index=True), feats) if ek_frames else None

    benign_test = ensure(load_eve(CTU_DIR / "normal_benign_ctu13_eve.json"), feats)
    benign_train_extra = ensure(load_eve(CTU_DIR / "normal_eve.json"), feats)
    benign_train_extra["category"] = "normal"
    neris = ensure(load_eve(NERIS_EVE), feats)

    print(f"donbot={len(donbot):,} | benign_train_extra={len(benign_train_extra):,} | "
          f"benign_test={len(benign_test):,} | neris={len(neris):,}")

    base_parts = [cic_train[feats + ["category"]], donbot[feats + ["category"]]]
    if ek is not None:
        base_parts.append(ek[feats + ["category"]])

    results = []
    for variant, extra in (("KHONG them sach", None), ("CO them sach", benign_train_extra)):
        parts = list(base_parts)
        if extra is not None:
            parts.append(extra[feats + ["category"]])
        train_df = pd.concat(parts, ignore_index=True)
        model = make_model(feats)
        model.fit(train_df[feats], train_df["category"])

        b_score = score_of(model, benign_test, feats)
        n_score = score_of(model, neris, feats)

        print()
        print("=" * 88)
        print(f" BIEN THE: {variant}  (train={len(train_df):,})")
        print("=" * 88)
        print(f"  score benign: mean={b_score.mean():.3f} med={np.median(b_score):.3f} "
              f"p90={np.percentile(b_score, 90):.3f}")
        print(f"  score neris : mean={n_score.mean():.3f} med={np.median(n_score):.3f} "
              f"p10={np.percentile(n_score, 10):.3f}")
        print(f"  AUC (benign vs neris) = {roc_auc_score(np.r_[np.zeros(len(b_score)), np.ones(len(n_score))], np.r_[b_score, n_score]):.4f}")

        # Quet nguong
        print("\n  nguong | recall Neris | FPR benign")
        best = None
        for thr in np.arange(0.10, 0.96, 0.05):
            rec = float((n_score >= thr).mean())
            fpr = float((b_score >= thr).mean())
            mark = ""
            if rec >= 0.70 and (best is None or fpr < best[2]):
                best = (thr, rec, fpr)
                mark = "  <== dat 70% voi FPR thap nhat"
            print(f"   {thr:5.2f} | {rec:12.4f} | {fpr:10.4f}{mark}")

        if best:
            print(f"\n  => Nguong tot nhat dat >=70% recall: thr={best[0]:.2f}, "
                  f"recall={best[1]:.4f}, FPR={best[2]:.4f}")
        else:
            print("\n  => Khong nguong nao dat 70% recall.")

        # Phan tich FP o nguong mac dinh 0.5
        fp = benign_test[b_score >= 0.5]
        print(f"\n  FP tai nguong 0.5: {len(fp):,} / {len(benign_test):,}")
        if len(fp):
            print("    cong dich vu:", fp["_dest_port"].value_counts().head(6).to_dict())
            print("    service     :", fp["service"].value_counts().head(6).to_dict())
            print("    host nguon  :", fp["_src_ip"].value_counts().head(4).to_dict())

        results.append({"variant": variant, "auc": roc_auc_score(
            np.r_[np.zeros(len(b_score)), np.ones(len(n_score))], np.r_[b_score, n_score]),
            "best_thr": best[0] if best else None,
            "best_recall": best[1] if best else None,
            "best_fpr": best[2] if best else None})

    print()
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
