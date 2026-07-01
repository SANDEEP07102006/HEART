from sklearn.metrics import accuracy_score

def evaluate_models(models, X_test, y_test):
    scores = {}

    for model in models:
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        name = model.__class__.__name__
        scores[name] = acc
        print(f"{name}: {acc:.4f}")

    return scores