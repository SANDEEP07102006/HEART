from sklearn.ensemble import VotingClassifier

def build_ensemble(rf, xgb, lgbm, svm, lr):

    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('xgb', xgb),
            ('lgbm', lgbm),
            ('svm', svm),
            ('lr', lr)
        ],
        voting='soft'
    )

    return ensemble