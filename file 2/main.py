import pandas as pd
from sklearn.metrics import accuracy_score

from src.preprocessing import preprocess_data
from src.feature_selection import select_features
from src.models import train_models
from src.ensemble import build_ensemble
from src.evaluation import evaluate_models

# -----------------------------
# Step 1: Load dataset
# -----------------------------
data = pd.read_csv("dataset/heart.csv")

# -----------------------------
# Step 2: Preprocess
# -----------------------------
X_train, X_test, y_train, y_test = preprocess_data(data)

# ✅ Save columns BEFORE feature selection
train_columns = X_train.columns

# -----------------------------
# Step 3: Feature Selection
# -----------------------------
X_train, X_test, selector = select_features(X_train, y_train, X_test)

# -----------------------------
# Step 4: SMOTE
# -----------------------------
from imblearn.over_sampling import SMOTE
smote = SMOTE()
X_train, y_train = smote.fit_resample(X_train, y_train)

# -----------------------------
# Step 5: Train Models
# -----------------------------
rf, xgb, gb, et, lgbm, svm, lr, ridge, nb = train_models(X_train, y_train)

# -----------------------------
# Step 6: Evaluate
# -----------------------------
models = [rf, xgb, gb, et, lgbm, svm, lr, ridge, nb]
scores = evaluate_models(models, X_test, y_test)

# -----------------------------
# Step 7: Select Top Models
# -----------------------------
top_models = {
    "rf": rf,
    "xgb": xgb,
    "lgbm": lgbm,
    "svm": svm,
    "lr": lr
}

# -----------------------------
# Step 8: Ensemble
# -----------------------------
ensemble_model = build_ensemble(
    top_models["rf"],
    top_models["xgb"],
    top_models["lgbm"],
    top_models["svm"],
    top_models["lr"]
)

ensemble_model.fit(X_train, y_train)

print("\n✅ Model training completed")

# -----------------------------
# Step 9: Evaluate Ensemble
# -----------------------------
y_pred = ensemble_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("🎯 Final Ensemble Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# Step 10: User Input
# -----------------------------
print("\nEnter Patient Details")

age = int(input("Age (20-100): "))
sex = input("Sex (M/F): ")
cp = input("Chest Pain Type (ATA/NAP/ASY/TA): ")
bp = int(input("Resting BP (80-200): "))
chol = int(input("Cholesterol (100-600): "))
fasting = int(input("FastingBS (0 or 1): "))
ecg = input("Resting ECG (Normal/ST/LVH): ")
maxhr = int(input("Max Heart Rate (60-220): "))
angina = input("Exercise Angina (Y/N): ")
oldpeak = float(input("Oldpeak (0-6): "))
slope = input("ST Slope (Up/Flat/Down): ")

# -----------------------------
# Step 11: Convert Input
# -----------------------------
user_df = pd.DataFrame([{
    "Age": age,
    "Sex": sex,
    "ChestPainType": cp,
    "RestingBP": bp,
    "Cholesterol": chol,
    "FastingBS": fasting,
    "RestingECG": ecg,
    "MaxHR": maxhr,
    "ExerciseAngina": angina,
    "Oldpeak": oldpeak,
    "ST_Slope": slope
}])

# One-hot encoding
user_df = pd.get_dummies(user_df)

# ✅ Align columns with training data
user_df = user_df.reindex(columns=train_columns, fill_value=0)

# -----------------------------
# Step 12: Feature Selection
# -----------------------------
user_selected = selector.transform(user_df)

# -----------------------------
# Step 13: Prediction
# -----------------------------
prediction = ensemble_model.predict(user_selected)

if prediction[0] == 1:
    print("\n🔴 Prediction: High Risk of Heart Disease")
else:
    print("\n🟢 Prediction: Low Risk of Heart Disease")