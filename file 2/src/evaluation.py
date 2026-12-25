from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_models(models: dict, X_test, y_test) -> dict:
    """Evaluate a dict of trained models and print a formatted metrics table."""
    scores = {}
    header = f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}"
    print("\n" + header)
    print("-" * len(header))

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        auc = None
        if hasattr(model, "predict_proba"):
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        elif hasattr(model, "decision_function"):
            auc = roc_auc_score(y_test, model.decision_function(X_test))

        scores[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(auc), 4) if auc is not None else None,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        auc_str = f"{auc:>9.4f}" if auc is not None else f"{'N/A':>9}"
        print(f"{name:<22} {acc:>9.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {auc_str}")

    return scores
