# CardioGuard AI — Heart Disease Prediction

**Live Demo:** https://cardioguard-heart-predictor.vercel.app

An end-to-end **Heart Disease Risk Prediction** machine learning project featuring both:

1. **A fixed, reproducible Python ML pipeline & CLI** (`file 2/`) trained on the 918-patient Heart Failure Prediction dataset.
2. **A zero-cold-start interactive web application** (`public/`) deployed as a static Vercel app that runs the exported soft-voting ensemble (**Logistic Regression + Gaussian Naive Bayes + MLP Neural Network**) directly in the browser with exact numerical parity (`8.6 KB` model payload).

---

## ✨ What Was Updated

Compared to the original Python script, this update fixes several critical bugs and adds full web deployment support:

- **Fixed data-leakage & missing-scaler bug:** The original `main.py` fit `StandardScaler` inside `preprocess_data()` but never returned it, feeding **unscaled** user inputs into the model at prediction time. Both `main.py` and `train_and_export.py` now reuse the exact fitted training scaler, column order, and medians.
- **Handled clinically invalid zeros:** Imputed the 172 rows with `Cholesterol == 0` and 1 row with `RestingBP == 0` using **training-split medians** (no leakage into the test split).
- **Stratified splitting & reproducibility:** Added `stratify=y` in `train_test_split` and `random_state=42` across all models and SMOTE.
- **Modernized scikit-learn / XGBoost compatibility:** Removed deprecated `use_label_encoder=False`, replaced deprecated `SVC(probability=True)` with `CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)`, and made `lightgbm` and `imbalanced-learn` optional fallbacks.
- **Fixed `requirements.txt`:** Added missing `lightgbm` and `joblib` dependencies.
- **Added validation & probability output:** CLI now validates ranges (including negative `Oldpeak` values down to `-3.0`), normalizes case-insensitive inputs, reports estimated risk percentage, and saves the trained bundle with `joblib`.
- **Added Vercel-ready interactive web app:** Built a responsive HTML/CSS/JS frontend (`public/`) displaying a live risk gauge, per-model ensemble votes, key clinical factors, benchmark table, ROC curve, confusion matrix, and ANOVA F-score feature importance chart.

---

## 📊 Model Benchmarks (Stratified 80/20 Test Split)

Evaluated on 184 held-out test patients using the top 12 ANOVA F-test selected features (`SelectKBest`).

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Web Ensemble (Live)** *(LR + GaussianNB + MLP)* | **90.22%** | **91.18%** | **91.18%** | **0.9118** | **0.9376** |
| GaussianNB | 89.13% | 91.00% | 89.22% | 90.10% | 0.9403 |
| LogisticRegression | 88.04% | 90.00% | 88.24% | 89.11% | 0.9340 |
| Ridge | 87.50% | 87.62% | 90.20% | 88.89% | 0.9296 |
| SVM (RBF, calibrated) | 86.96% | 84.82% | 93.14% | 88.79% | 0.9198 |
| GradientBoosting | 86.41% | 89.69% | 85.29% | 87.44% | 0.9204 |
| Full Ensemble (Python) | 85.87% | 87.25% | 87.25% | 87.25% | 0.9286 |
| ExtraTrees | 85.33% | 85.71% | 88.24% | 86.96% | 0.9127 |
| XGBoost | 85.33% | 86.41% | 87.25% | 86.83% | 0.9095 |
| RandomForest | 84.78% | 87.00% | 85.29% | 86.14% | 0.9115 |
| MLP Neural Net (16, 8) | 84.78% | 84.26% | 89.22% | 86.67% | 0.9136 |

*(Install `lightgbm` and `imbalanced-learn` locally if you also want LightGBM and SMOTE included when retraining.)*

**Export parity verified against scikit-learn:**
- Logistic Regression max abs error: `0.000006`
- Gaussian Naive Bayes max abs error: `0.000008`
- MLP Neural Network (16, 8) max abs error: `0.000165`

---

## 📁 Project Structure

```text
HEART/
├── public/
│   ├── index.html          # CardioGuard AI web interface
│   ├── styles.css          # Responsive dark clinical UI
│   ├── app.js              # Client-side ensemble inference & charts
│   └── model_data.json     # Exported scaler, selector, weights & metrics (~8.6 KB)
├── file 2/
│   ├── dataset/
│   │   └── heart.csv       # 918 patient records, 11 features + HeartDisease target
│   ├── src/
│   │   ├── preprocessing.py     # Leakage-free split, median imputation, scaling
│   │   ├── feature_selection.py # SelectKBest ANOVA F-test selector
│   │   ├── models.py            # Candidate classifiers (RF, XGB, LGBM, GB, ET, SVM, LR, Ridge, NB)
│   │   ├── ensemble.py          # Soft-voting VotingClassifier builder
│   │   └── evaluation.py        # Accuracy, Precision, Recall, F1, ROC-AUC, CM
│   ├── main.py                  # Interactive CLI trainer & predictor
│   ├── train_and_export.py      # Trains models & exports public/model_data.json
│   └── requirements.txt         # Python dependencies
├── vercel.json             # Vercel static output & security/cache headers
├── .vercelignore           # Keeps raw Python files out of Vercel upload
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Run the Python ML Pipeline & CLI

```bash
cd "file 2"
pip install -r requirements.txt
python main.py
```

### 2. Retrain & Re-Export the Web App Model

```bash
python "file 2/train_and_export.py"
```

This updates `public/model_data.json` and saves `file 2/models/heart_ensemble.joblib`.

### 3. Preview the Web App Locally

```bash
python -m http.server 8000 --directory public
```

Open `http://localhost:8000` in your browser.

---

## ☁️ Deploy to Vercel

Because inference runs directly in the browser using `public/model_data.json` (only `8.6 KB`), this project deploys instantaneously on Vercel with **zero Python serverless size issues and zero cold starts**.

### Option A: Vercel CLI

```bash
npm i -g vercel
vercel --prod
```

`vercel.json` is already configured with `"outputDirectory": "public"`, clean URLs, caching, and security headers.

### Option B: GitHub + Vercel Dashboard

1. Go to [vercel.com/new](https://vercel.com/new) and import `samrethigat/HEART`.
2. Keep Framework Preset as **Other** and Output Directory as **`public`**.
3. Click **Deploy**.

---

## ⚠️ Medical Disclaimer

This software is for **educational and research demonstration purposes only**. Predictions are generated by a machine learning model trained on historical public data and must **not** be used for medical diagnosis, treatment, or clinical decision-making. Always consult a qualified healthcare professional.
