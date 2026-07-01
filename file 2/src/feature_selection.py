from sklearn.feature_selection import SelectKBest, f_classif

def select_features(X_train, y_train, X_test):

    selector = SelectKBest(score_func=f_classif, k=10)

    X_train = selector.fit_transform(X_train, y_train)
    X_test = selector.transform(X_test)

    return X_train, X_test, selector