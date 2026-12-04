import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix

# 1. Load dataset
df = pd.read_csv("data/credit_card_fraud_2026.csv")

# Separate target (is_fraud) and drop transaction_id from features
X = df.drop(columns=["is_fraud", "transaction_id"])
y = df["is_fraud"]

# Identify column types automatically
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Convert booleans (True/False) to 1/0 so all models handle them cleanly
for col in bool_cols:
    X[col] = X[col].astype(int)
num_cols = num_cols + bool_cols

# 2. Split into Train (80%) and Test (20%) BEFORE any fitting to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Build Preprocessing Pipeline (scales numbers, one-hot encodes text)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

# 4. Define candidate models (testing standard vs. imbalance-weighted models)
models = {
    "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest (Standard)": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
    "Random Forest (Balanced)": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
}

results = []
best_model_name = None
best_pr_auc = -1
best_pipeline = None

print("Training and evaluating models on hidden 20% test set...\n")

for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()

    results.append({
        "Model": name,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "PR_AUC": round(pr_auc, 4),
        "Confusion_Matrix": cm
    })

    print(f"{name}:")
    print(f"  Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | PR-AUC: {pr_auc:.4f}")
    print(f"  Confusion Matrix [TN, FP], [FN, TP]: {cm}\n")

    if pr_auc > best_pr_auc:
        best_pr_auc = pr_auc
        best_model_name = name
        best_pipeline = pipe

# 5. Also train an Anomaly Detector (Isolation Forest) for novel/unseen patterns
X_train_processed = best_pipeline.named_steps["preprocessor"].transform(X_train)
anomaly_model = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
anomaly_model.fit(X_train_processed)

# 6. Save artifacts for our Streamlit web app
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipeline, "models/finshield_model.joblib")
joblib.dump(anomaly_model, "models/anomaly_model.joblib")

# Save baseline feature stats (for Drift Detection & Plain-English Explanations later!)
baseline_stats = {
    "best_model": best_model_name,
    "feature_columns": X.columns.tolist(),
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "bool_cols": bool_cols,
    "train_means": X_train[num_cols].mean().to_dict(),
    "train_stds": X_train[num_cols].std().replace(0, 1).to_dict(),
    "model_comparison": results
}

with open("models/metadata.json", "w") as f:
    json.dump(baseline_stats, f, indent=2)

print(f"Winner saved: {best_model_name} (PR-AUC: {best_pr_auc:.4f})")
print("Saved files in models/: finshield_model.joblib, anomaly_model.joblib, metadata.json")