import time
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

start = time.time()
print("Loading data...", flush=True)
df = pd.read_csv("data/credit_card_fraud_2026.csv")

X = df.drop(columns=["is_fraud", "transaction_id"])
y = df["is_fraud"]

cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

for col in bool_cols:
    X[col] = X[col].astype(int)
num_cols = num_cols + bool_cols

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

rng = np.random.default_rng(42)
fraud_idx = y_train[y_train == 1].index
legit_idx = y_train[y_train == 0].index
n_legit_keep = min(len(legit_idx), len(fraud_idx) * 5)
sampled_legit_idx = rng.choice(legit_idx, size=n_legit_keep, replace=False)
under_idx = fraud_idx.append(pd.Index(sampled_legit_idx))

X_train_under = X_train.loc[under_idx]
y_train_under = y_train.loc[under_idx]

experiments = [
    ("LogReg (Balanced)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), X_train, y_train),
    ("LogReg (1:5 Undersampled)", LogisticRegression(max_iter=1000, random_state=42), X_train_under, y_train_under),
    ("Random Forest (Balanced)", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42), X_train, y_train),
    ("Random Forest (1:5 Undersampled)", RandomForestClassifier(n_estimators=100, random_state=42), X_train_under, y_train_under),
    ("Gradient Boosting (Raw Train)", GradientBoostingClassifier(n_estimators=100, random_state=42), X_train, y_train),
]

thresholds = np.linspace(0.10, 0.90, 41)

print("Starting experiments...", flush=True)
for name, clf, X_tr, y_tr in experiments:
    t0 = time.time()
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, probs)

    best_t, best_f1, best_p, best_r = 0.5, 0.0, 0.0, 0.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(y_test, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            best_p = precision_score(y_test, preds, zero_division=0)
            best_r = recall_score(y_test, preds, zero_division=0)

    print(
        f"{name:32s} | PR-AUC: {pr_auc:.4f} | Thr: {best_t:.2f} | "
        f"P: {best_p:.3f} | R: {best_r:.3f} | F1: {best_f1:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

print(f"\nDone in {time.time()-start:.1f}s", flush=True)