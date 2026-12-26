"""Train the Heart Disease prediction models and export ultra-compact JSON
weights (Logistic Regression + GaussianNB + MLP Neural Net) for the
zero-cold-start Vercel static web application.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from src.ensemble import build_ensemble
from src.evaluation import evaluate_models
from src.feature_selection import select_features
from src.models import train_models
from src.preprocessing import preprocess_data

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if (SCRIPT_DIR.parent / "public").exists() else SCRIPT_DIR.parent.parent
DATA_PATH = SCRIPT_DIR / "dataset" / "heart.csv"
MODEL_PATH = SCRIPT_DIR / "models" / "heart_ensemble.joblib"
EXPORT_PATH = REPO_ROOT / "public" / "model_data.json"


def _predict_lr_py(lr_data: dict, X: np.ndarray) -> np.ndarray:
    coef = np.array(lr_data["coef"])
    z = X @ coef + lr_data["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def _predict_nb_py(nb_data: dict, X: np.ndarray) -> np.ndarray:
    priors = np.array(nb_data["priors"])
    theta = np.array(nb_data["theta"])
    var = np.array(nb_data["var"])
    log_p = []
    for c in (0, 1):
        lp = math.log(priors[c]) - 0.5 * np.sum(
            np.log(2.0 * np.pi * var[c]) + ((X - theta[c]) ** 2) / var[c], axis=1
        )
        log_p.append(lp)
    diff = np.clip(log_p[0] - log_p[1], -50, 50)
    return 1.0 / (1.0 + np.exp(diff))


def _predict_mlp_py(mlp_data: dict, X: np.ndarray) -> np.ndarray:
    h = X
    layers = mlp_data["layers"]
    for i, layer in enumerate(layers):
        w = np.array(layer["w"])
        b = np.array(layer["b"])
        h = h @ w + b
        if i < len(layers) - 1:
            h = np.maximum(0.0, h)
    z = np.clip(h[:, 0], -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def main():
    warnings.filterwarnings("ignore", category=UserWarning)

    data = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test, scaler, train_columns, medians = preprocess_data(
        data, test_size=0.2, random_state=42
    )

    X_train_sel, X_test_sel, selector, selected_features = select_features(
        X_train, y_train, X_test, k=12
    )

    if SMOTE is not None:
        smote = SMOTE(random_state=42)
        X_train_bal, y_train_bal = smote.fit_resample(X_train_sel, y_train)
        smote_used = True
    else:
        X_train_bal, y_train_bal = X_train_sel, y_train
        smote_used = False

    # Train full suite of models for benchmark comparison
    models = train_models(X_train_bal, y_train_bal, random_state=42)
    scores = evaluate_models(models, X_test_sel, y_test)

    # Full soft-voting ensemble
    full_ensemble = build_ensemble(models)
    full_ensemble.fit(X_train_bal, y_train_bal)
    scores.update(evaluate_models({"FullEnsemble": full_ensemble}, X_test_sel, y_test))

    # Build compact, high-accuracy, 100%-browser-reproducible ensemble
    web_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    web_nb = GaussianNB()
    web_mlp = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        alpha=0.5,
        max_iter=1500,
        random_state=42,
    )

    web_lr.fit(X_train_bal, y_train_bal)
    web_nb.fit(X_train_bal, y_train_bal)
    web_mlp.fit(X_train_bal, y_train_bal)

    lr_data = {
        "coef": [round(float(v), 5) for v in web_lr.coef_[0]],
        "intercept": round(float(web_lr.intercept_[0]), 5),
    }

    nb_data = {
        "priors": [round(float(v), 5) for v in web_nb.class_prior_],
        "theta": [[round(float(c), 5) for c in row] for row in web_nb.theta_],
        "var": [[round(float(c), 5) for c in row] for row in web_nb.var_],
    }

    mlp_data = {
        "layers": [
            {
                "w": [[round(float(c), 4) for c in row] for row in w],
                "b": [round(float(c), 4) for c in b],
            }
            for w, b in zip(web_mlp.coefs_, web_mlp.intercepts_)
        ]
    }

    # Verify exported math matches sklearn accurately
    lr_sk = web_lr.predict_proba(X_test_sel)[:, 1]
    lr_ex = _predict_lr_py(lr_data, X_test_sel)
    lr_err = float(np.max(np.abs(lr_sk - lr_ex)))

    nb_sk = web_nb.predict_proba(X_test_sel)[:, 1]
    nb_ex = _predict_nb_py(nb_data, X_test_sel)
    nb_err = float(np.max(np.abs(nb_sk - nb_ex)))

    mlp_sk = web_mlp.predict_proba(X_test_sel)[:, 1]
    mlp_ex = _predict_mlp_py(mlp_data, X_test_sel)
    mlp_err = float(np.max(np.abs(mlp_sk - mlp_ex)))

    print(
        f"\nExport fidelity max abs error -> "
        f"LR: {lr_err:.6f}, NB: {nb_err:.6f}, MLP: {mlp_err:.6f}"
    )

    assert lr_err < 1e-3, f"LR export mismatch: {lr_err}"
    assert nb_err < 1e-3, f"NB export mismatch: {nb_err}"
    assert mlp_err < 1e-3, f"MLP export mismatch: {mlp_err}"

    # Soft-voting weights across the 3 browser ensemble models
    weights = [0.35, 0.35, 0.30]  # LR, GaussianNB, MLP
    web_probs = weights[0] * lr_ex + weights[1] * nb_ex + weights[2] * mlp_ex
    web_preds = (web_probs >= 0.5).astype(int)

    # Also record standalone MLP score
    scores["MLPNeuralNet"] = {
        "accuracy": round(float(accuracy_score(y_test, mlp_sk >= 0.5)), 4),
        "precision": round(float(precision_score(y_test, mlp_sk >= 0.5)), 4),
        "recall": round(float(recall_score(y_test, mlp_sk >= 0.5)), 4),
        "f1": round(float(f1_score(y_test, mlp_sk >= 0.5)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, mlp_sk)), 4),
        "confusion_matrix": confusion_matrix(y_test, mlp_sk >= 0.5).tolist(),
    }

    web_metrics = {
        "accuracy": round(float(accuracy_score(y_test, web_preds)), 4),
        "precision": round(float(precision_score(y_test, web_preds)), 4),
        "recall": round(float(recall_score(y_test, web_preds)), 4),
        "f1": round(float(f1_score(y_test, web_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, web_probs)), 4),
        "confusion_matrix": confusion_matrix(y_test, web_preds).tolist(),
    }
    scores["WebEnsemble"] = web_metrics

    print(
        f"WebEnsemble -> Accuracy: {web_metrics['accuracy']*100:.2f}%, "
        f"Precision: {web_metrics['precision']*100:.2f}%, "
        f"Recall: {web_metrics['recall']*100:.2f}%, "
        f"F1: {web_metrics['f1']:.4f}, ROC-AUC: {web_metrics['roc_auc']:.4f}"
    )

    # ROC curve points (downsampled for compact chart)
    fpr, tpr, _ = roc_curve(y_test, web_probs)
    idx = np.linspace(0, len(fpr) - 1, min(40, len(fpr)), dtype=int)
    roc_points = [
        {"fpr": round(float(fpr[i]), 3), "tpr": round(float(tpr[i]), 3)}
        for i in idx
    ]

    # Feature importance via ANOVA F-scores
    f_scores = selector.scores_
    selected_mask = selector.get_support()
    feature_importance = []
    for col, score, kept in zip(train_columns, f_scores, selected_mask):
        val = 0.0 if math.isnan(float(score)) else float(score)
        feature_importance.append(
            {
                "feature": col,
                "f_score": round(val, 2),
                "selected": bool(kept),
            }
        )
    feature_importance.sort(key=lambda x: x["f_score"], reverse=True)

    dataset_stats = {
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_count": int(data["HeartDisease"].sum()),
        "negative_count": int((data["HeartDisease"] == 0).sum()),
        "zero_cholesterol_imputed": int((data["Cholesterol"] == 0).sum()),
        "zero_resting_bp_imputed": int((data["RestingBP"] == 0).sum()),
        "smote_applied": smote_used,
    }

    selected_indices = [int(i) for i, keep in enumerate(selected_mask) if keep]

    export_payload = {
        "version": "2.1.0",
        "dataset": dataset_stats,
        "preprocessing": {
            "train_columns": train_columns,
            "medians": {k: round(float(v), 2) for k, v in medians.items()},
            "scaler_mean": [round(float(v), 5) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 5) for v in scaler.scale_],
            "selected_indices": selected_indices,
            "selected_features": selected_features,
        },
        "models_comparison": scores,
        "feature_importance": feature_importance,
        "roc_curve": roc_points,
        "ensemble": {
            "weights": {"lr": weights[0], "nb": weights[1], "mlp": weights[2]},
            "lr": lr_data,
            "nb": nb_data,
            "mlp": mlp_data,
        },
        "sample_verification": [
            {
                "scaled_selected": [round(float(v), 5) for v in X_test_sel[i]],
                "expected_prob": round(float(web_probs[i]), 5),
                "lr": round(float(lr_ex[i]), 5),
                "nb": round(float(nb_ex[i]), 5),
                "mlp": round(float(mlp_ex[i]), 5),
            }
            for i in range(4)
        ],
    }

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, separators=(",", ":"))

    size_kb = EXPORT_PATH.stat().st_size / 1024
    print(f"Exported model data to {EXPORT_PATH} ({size_kb:.1f} KB)")

    bundle = {
        "ensemble": full_ensemble,
        "scaler": scaler,
        "selector": selector,
        "train_columns": train_columns,
        "selected_features": selected_features,
        "medians": medians,
        "scores": scores,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved joblib bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
