from pathlib import Path
import warnings

import joblib
import pandas as pd

from src.ensemble import build_ensemble
from src.evaluation import evaluate_models
from src.feature_selection import select_features
from src.models import train_models
from src.preprocessing import prepare_single_input, preprocess_data

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "heart.csv"
MODEL_PATH = BASE_DIR / "models" / "heart_ensemble.joblib"


def _prompt_int(label: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(f"{label} ({min_val}-{max_val}): ").strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"  Please enter a valid integer between {min_val} and {max_val}.")


def _prompt_float(label: str, min_val: float, max_val: float) -> float:
    while True:
        raw = input(f"{label} ({min_val} to {max_val}): ").strip()
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"  Please enter a valid number between {min_val} and {max_val}.")


def _prompt_choice(label: str, choices: list[str]) -> str:
    lookup = {c.lower(): c for c in choices}
    choices_str = "/".join(choices)
    while True:
        raw = input(f"{label} ({choices_str}): ").strip().lower()
        if raw in lookup:
            return lookup[raw]
        print(f"  Please enter one of: {choices_str}.")


def train_pipeline(use_smote: bool = True, save_path: Path = MODEL_PATH) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning)

    data = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test, scaler, train_columns, medians = preprocess_data(data)

    X_train_sel, X_test_sel, selector, selected_features = select_features(
        X_train, y_train, X_test, k=12
    )

    if use_smote and SMOTE is not None:
        smote = SMOTE(random_state=42)
        X_train_sel, y_train = smote.fit_resample(X_train_sel, y_train)
        print("Applied SMOTE balancing on training set.")
    elif use_smote:
        print("Note: imbalanced-learn not installed; using class-weighted models without SMOTE.")

    models = train_models(X_train_sel, y_train, random_state=42)
    scores = evaluate_models(models, X_test_sel, y_test)

    ensemble_model = build_ensemble(models)
    ensemble_model.fit(X_train_sel, y_train)

    ensemble_scores = evaluate_models({"Ensemble": ensemble_model}, X_test_sel, y_test)
    scores.update(ensemble_scores)

    print(
        f"\nModel training completed. Final Ensemble Accuracy: "
        f"{ensemble_scores['Ensemble']['accuracy'] * 100:.2f}% "
        f"(ROC-AUC: {ensemble_scores['Ensemble']['roc_auc']:.4f})"
    )

    bundle = {
        "ensemble": ensemble_model,
        "scaler": scaler,
        "selector": selector,
        "train_columns": train_columns,
        "selected_features": selected_features,
        "medians": medians,
        "scores": scores,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)
    print(f"Saved trained bundle to {save_path}")
    return bundle


def main():
    bundle = train_pipeline()

    print("\nEnter Patient Details")
    patient = {
        "Age": _prompt_int("Age", 18, 100),
        "Sex": _prompt_choice("Sex", ["M", "F"]),
        "ChestPainType": _prompt_choice("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"]),
        "RestingBP": _prompt_int("Resting BP (mm Hg)", 70, 220),
        "Cholesterol": _prompt_int("Cholesterol (mg/dL, 0 if unknown)", 0, 650),
        "FastingBS": _prompt_int("FastingBS > 120 mg/dL (0=No, 1=Yes)", 0, 1),
        "RestingECG": _prompt_choice("Resting ECG", ["Normal", "ST", "LVH"]),
        "MaxHR": _prompt_int("Max Heart Rate (bpm)", 60, 220),
        "ExerciseAngina": _prompt_choice("Exercise Angina", ["Y", "N"]),
        "Oldpeak": _prompt_float("Oldpeak (ST depression)", -3.0, 7.0),
        "ST_Slope": _prompt_choice("ST Slope", ["Up", "Flat", "Down"]),
    }

    user_selected = prepare_single_input(
        patient,
        train_columns=bundle["train_columns"],
        medians=bundle["medians"],
        scaler=bundle["scaler"],
        selector=bundle["selector"],
    )

    proba = float(bundle["ensemble"].predict_proba(user_selected)[0, 1])
    prediction = int(proba >= 0.5)

    print(f"\nEstimated Risk Probability: {proba * 100:.1f}%")
    if prediction == 1:
        print("Prediction: High Risk of Heart Disease")
    else:
        print("Prediction: Low Risk of Heart Disease")
    print("Note: Educational tool only; not a substitute for medical advice.")


if __name__ == "__main__":
    main()
