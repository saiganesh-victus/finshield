import numpy as np
import pandas as pd
from src.scorer import load_artifacts, score_transactions

model, anomaly_model, metadata = load_artifacts("models")
df = pd.read_csv("data/credit_card_fraud_2026.csv")

# Edge case 1: Single-row transaction (very high risk / extreme values)
single_row = df.iloc[[0]].copy()
single_row["amount_usd"] = 99999.99
single_row["used_vpn"] = True
single_row["ip_country_mismatch"] = True
single_row["cvv_retry_count"] = 8

# Edge case 2: Zero / tiny transaction
zero_row = df.iloc[[1]].copy()
zero_row["amount_usd"] = 0.0
zero_row["account_balance_usd"] = 0.0
zero_row["txn_count_last_24h"] = 0

# Edge case 3: Dataset with NO transaction_id column
no_id_df = df.head(5).drop(columns=["transaction_id"]).copy()

for label, test_df in [
    ("High-risk single row", single_row),
    ("Zero-amount single row", zero_row),
    ("Missing transaction_id column (5 rows)", no_id_df),
]:
    scored, drift = score_transactions(test_df, model, anomaly_model, metadata)
    assert not scored[["risk_score", "fraud_probability"]].isna().any().any(), f"NaN found in {label}"
    assert len(scored) == len(test_df), f"Row count mismatch in {label}"
    print(f"[PASS] {label}:")
    print(scored[["transaction_id", "amount_usd", "risk_score", "decision", "anomaly_status", "top_factors"]].to_string(index=False))
    print("-" * 60)

# Edge case 4: Missing required column should raise a clear ValueError
bad_df = df.head(3).drop(columns=["amount_usd"]).copy()
try:
    score_transactions(bad_df, model, anomaly_model, metadata)
    print("[FAIL] Should have rejected missing 'amount_usd'")
except ValueError as e:
    print(f"[PASS] Caught missing column cleanly: {e}")