from sklearn.feature_selection import SelectKBest, f_classif


def select_features(X_train, y_train, X_test, k: int = 12):
    """Select the top-k features using ANOVA F-test scoring.

    Returns (X_train_selected, X_test_selected, selector, selected_features).
    """
    k_val = min(k, X_train.shape[1]) if isinstance(k, int) else k
    selector = SelectKBest(score_func=f_classif, k=k_val)

    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)

    if hasattr(X_train, "columns"):
        mask = selector.get_support()
        selected_features = list(X_train.columns[mask])
    else:
        selected_features = [f"feature_{i}" for i, keep in enumerate(selector.get_support()) if keep]

    return X_train_sel, X_test_sel, selector, selected_features
