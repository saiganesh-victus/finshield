import json
import joblib
import numpy as np
import pandas as pd


def load_artifacts(models_dir="models"):
    model = joblib.load(f"{models_dir}/finshield_model.joblib")
    anomaly_model = joblib.load(f"{models_dir}/anomaly_model.joblib")
    with open(f"{models_dir}/metadata.json", "r") as f:
        metadata = json.load(f)
    return model, anomaly_model, metadata


def prepare_features(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    work_df = df.copy()
    required_cols = metadata["feature_columns"]

    missing = [c for c in required_cols if c not in work_df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {missing}")

    X = work_df[required_cols].copy()

    # Normalize boolean columns to int (handles True/False, "True"/"False", 1/0)
    for col in metadata.get("bool_cols", []):
        if col in X.columns:
            if X[col].dtype == object or str(X[col].dtype) == "string":
                X[col] = X[col].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).fillna(0).astype(int)
            else:
                X[col] = X[col].fillna(0).astype(int)

    # Ensure numeric columns are numeric and fill any missing values with training mean
    train_means = metadata.get("train_means", {})
    for col in metadata.get("num_cols", []):
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].fillna(train_means.get(col, 0.0))

    # Ensure categorical columns are strings
    for col in metadata.get("cat_cols", []):
        if col in X.columns:
            X[col] = X[col].fillna("Unknown").astype(str)

    return X


def explain_row(row: pd.Series, means: dict, stds: dict) -> str:
    reasons = []

    flag_labels = {
        "is_ai_generated_scam_attempt": "AI scam attempt flag is True",
        "ip_country_mismatch": "IP country mismatch detected",
        "billing_shipping_mismatch": "Billing vs. shipping mismatch",
        "used_vpn": "VPN usage detected",
        "is_foreign_transaction": "Foreign transaction",
        "is_new_merchant": "First time at merchant",
    }
    for col, label in flag_labels.items():
        if col in row and row[col] == 1:
            reasons.append(label)

    # Check numeric z-score deviations against baseline
    high_checks = [
        ("amount_usd", "High transaction amount"),
        ("velocity_score", "Elevated velocity score"),
        ("txn_count_last_24h", "High 24h transaction count"),
        ("cvv_retry_count", "Multiple CVV retries"),
        ("distance_from_home_km", "Far from home location"),
        ("merchant_risk_score", "High-risk merchant"),
        ("prior_disputes", "Prior account disputes"),
    ]
    for col, label in high_checks:
        if col in row and col in means and col in stds:
            std_val = stds[col] if stds[col] else 1.0
            z = (float(row[col]) - float(means[col])) / float(std_val)
            if z >= 1.5:
                reasons.append(f"{label} ({row[col]:.2f} vs avg {means[col]:.2f})" if isinstance(row[col], float) else f"{label} ({row[col]})")

    if not reasons:
        return "Moderate combined risk across transaction & behavioral features"
    return "; ".join(reasons[:4])


def score_transactions(
    df: pd.DataFrame,
    model,
    anomaly_model,
    metadata: dict,
    high_risk_threshold: int = 70,
    review_threshold: int = 45,
):
    X = prepare_features(df, metadata)

    probs = model.predict_proba(X)[:, 1]
    risk_scores = np.clip(np.round(probs * 100), 0, 100).astype(int)

    # Anomaly detection (-1 = anomaly, 1 = normal in IsolationForest)
    X_proc = model.named_steps["preprocessor"].transform(X)
    iso_pred = anomaly_model.predict(X_proc)
    anomaly_flags = np.where(iso_pred == -1, "Anomaly", "Normal")

    decisions = []
    for score in risk_scores:
        if score >= high_risk_threshold:
            decisions.append("High risk")
        elif score >= review_threshold:
            decisions.append("Review")
        else:
            decisions.append("Low risk")

    means = metadata.get("train_means", {})
    stds = metadata.get("train_stds", {})
    explanations = [explain_row(X.iloc[i], means, stds) for i in range(len(X))]

    out = df.copy()
    if "transaction_id" not in out.columns:
        out.insert(0, "transaction_id", [f"TX{1000 + i}" for i in range(len(out))])

    out["fraud_probability"] = np.round(probs, 4)
    out["risk_score"] = risk_scores
    out["decision"] = decisions
    out["anomaly_status"] = anomaly_flags
    out["top_factors"] = explanations

    # Drift summary across numeric features
    drift_rows = []
    for col in metadata.get("num_cols", []):
        if col in X.columns and col in means and col in stds:
            cur_mean = float(X[col].mean())
            base_mean = float(means[col])
            base_std = float(stds[col]) if float(stds[col]) else 1.0
            shift_std = abs(cur_mean - base_mean) / base_std
            drift_rows.append({
                "feature": col,
                "baseline_mean": round(base_mean, 3),
                "current_mean": round(cur_mean, 3),
                "shift_in_std": round(shift_std, 3),
                "drifted": shift_std >= 0.5,
            })

    drift_df = pd.DataFrame(drift_rows).sort_values("shift_in_std", ascending=False) if drift_rows else pd.DataFrame()
    return out, drift_df