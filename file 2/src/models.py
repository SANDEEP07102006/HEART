from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def train_models(X_train, y_train):

    # -----------------------------
    # 🌳 Tree & Boosting Models
    # -----------------------------
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    )
    rf.fit(X_train, y_train)

    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        use_label_encoder=False
    )
    xgb.fit(X_train, y_train)

    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3
    )
    gb.fit(X_train, y_train)

    et = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    )
    et.fit(X_train, y_train)

    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31
    )
    lgbm.fit(X_train, y_train)

    # -----------------------------
    # 📈 Linear & Kernel Models
    # -----------------------------
    svm = SVC(
        kernel='rbf',
        C=1.0,
        probability=True
    )
    svm.fit(X_train, y_train)

    lr = LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    )
    lr.fit(X_train, y_train)

    ridge = RidgeClassifier()
    ridge.fit(X_train, y_train)

    # -----------------------------
    # 🔍 Probabilistic Model
    # -----------------------------
    nb = GaussianNB()
    nb.fit(X_train, y_train)

    # ADD THIS FIX ONLY
    return rf, xgb, gb, et, lgbm, svm, lr, ridge, nb