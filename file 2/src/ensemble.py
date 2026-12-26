from sklearn.base import clone
from sklearn.ensemble import VotingClassifier

DEFAULT_ENSEMBLE_ORDER = (
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "GradientBoosting",
    "SVM",
    "LogisticRegression",
)


def build_ensemble(models: dict, names=None, voting: str = "soft") -> VotingClassifier:
    """Build a soft-voting ensemble from selected probabilistic models."""
    if names is None:
        selected = [n for n in DEFAULT_ENSEMBLE_ORDER if n in models][:5]
    else:
        selected = [n for n in names if n in models]

    if not selected:
        raise ValueError("No valid models available to build ensemble.")

    estimators = [(name, clone(models[name])) for name in selected]
    return VotingClassifier(estimators=estimators, voting=voting)
