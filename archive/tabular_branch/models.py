"""Model zoo for the case study. Every model is wrapped with the same preprocessor."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import build_preprocessor

MODEL_NAMES = ["logreg", "dtree", "rf", "hgb"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "dtree": "Decision Tree",
    "rf": "Random Forest",
    "hgb": "Gradient Boosting",
}


def make_classifier(name: str, n_trees: int = 200, class_weight=None, **params):
    if name == "logreg":
        return LogisticRegression(max_iter=3000, class_weight=class_weight, **params)
    if name == "dtree":
        return DecisionTreeClassifier(random_state=C.SEED, class_weight=class_weight, **params)
    if name == "rf":
        if class_weight is None:
            class_weight = "balanced"  # cân bằng lớp thiểu số (R2L, U2R) để giảm bỏ sót
        return RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=C.SEED,
                                      class_weight=class_weight, **params)
    if name == "hgb":
        # scikit-learn's histogram GBDT: same family as LightGBM, no extra install needed.
        return HistGradientBoostingClassifier(max_iter=n_trees, learning_rate=0.1,
                                              random_state=C.SEED, class_weight=class_weight,
                                              **params)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def make_pipeline(name: str, **kwargs) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", make_classifier(name, **kwargs))])
