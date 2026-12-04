import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.scorer import load_artifacts, score_transactions

st.set_page_config(
    page_title="FinShield — Adaptive Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ FinShield: Intelligent Financial Fraud Detection System")
st.caption(
    "Imbalanced fraud classification, 0–100 risk scoring, anomaly & drift signals, "
    "and plain-English transaction investigation."
)

# Load trained model & metadata safely
try:
    model, anomaly_model, metadata = load_artifacts("models")
except Exception as e:
    st.error(
        "Could not load trained models from 'models/'. "
        f"Run 'python src/train_models.py' first. Details: {e}"
    )
    st.stop()

# Sidebar controls
st.sidebar.header("Detection & Data Controls")

high_thresh = st.sidebar.slider(
    "High Risk Threshold (0–100)", min_value=50, max_value=95, value=70, step=1
)
review_thresh = st.sidebar.slider(
    "Review Threshold (0–100)", min_value=15, max_value=high_thresh - 1, value=45, step=1
)

data_source = st.sidebar.radio(
    "Transaction Data Source",
    ["Use Sample Dataset (2,000 rows)", "Upload CSV File"],
)

uploaded_df = None
if data_source == "Upload CSV File":
    file = st.sidebar.file_uploader("Upload a transaction CSV", type=["csv"])
    if file is not None:
        try:
            uploaded_df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Failed to read CSV file: {e}")
            st.stop()
    else:
        st.info(
            "Upload a CSV file from the sidebar, or switch back to "
            "**Use Sample Dataset** to explore immediately."
        )
        st.stop()
else:
    try:
        full_df = pd.read_csv("data/credit_card_fraud_2026.csv")
        uploaded_df = full_df.sample(
            n=min(2000, len(full_df)), random_state=42
        ).reset_index(drop=True)
    except Exception as e:
        st.error(f"Could not load sample dataset 'data/credit_card_fraud_2026.csv': {e}")
        st.stop()

if uploaded_df.empty:
    st.warning("The selected dataset has 0 rows.")
    st.stop()

# Score transactions with error handling
try:
    with st.spinner("Analyzing transactions, anomaly scores, and feature drift..."):
        scored_df, drift_df = score_transactions(
            uploaded_df,
            model=model,
            anomaly_model=anomaly_model,
            metadata=metadata,
            high_risk_threshold=high_thresh,
            review_threshold=review_thresh,
        )
except Exception as e:
    st.error(f"Error scoring transactions: {e}")
    st.stop()

# Drift banner
if not drift_df.empty:
    drifted_features = drift_df[drift_df["drifted"]]
    if len(drifted_features) > 0:
        st.warning(
            f"⚠️ **Data Drift Notice:** {len(drifted_features)} numeric feature(s) shifted "
            "by ≥ 0.5 SD from training baseline: "
            + ", ".join(drifted_features["feature"].tolist())
        )
    else:
        st.success(
            "✅ **Data Distribution Healthy:** Uploaded features closely match the training baseline."
        )

# Top KPI cards
flagged_mask = scored_df["decision"].isin(["High risk", "Review"])
total_txns = len(scored_df)
flagged_count = int(flagged_mask.sum())
high_risk_count = int((scored_df["decision"] == "High risk").sum())
flag_rate = (flagged_count / total_txns * 100) if total_txns else 0.0
flagged_amount = (
    float(scored_df.loc[flagged_mask, "amount_usd"].sum())
    if "amount_usd" in scored_df.columns
    else 0.0
)
anomaly_count = int((scored_df["anomaly_status"] == "Anomaly").sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Transactions Analysed", f"{total_txns:,}")
k2.metric(
    "Flagged (High + Review)",
    f"{flagged_count:,}",
    delta=f"{high_risk_count} High risk",
    delta_color="inverse",
)
k3.metric("Flag Rate", f"{flag_rate:.2f}%")
k4.metric("Flagged Amount ($)", f"${flagged_amount:,.2f}")
k5.metric("Unusual Anomalies", f"{anomaly_count:,}")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Dashboard & Risk Overview",
        "🔍 Transaction Investigation",
        "📈 Analytics & Model Comparison",
        "⚠️ Limitations & Methodology",
    ]
)

with tab1:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Risk Score Distribution (0–100)")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(scored_df["risk_score"], bins=20, edgecolor="black", alpha=0.8)
        ax.axvline(review_thresh, linestyle="--", label=f"Review ({review_thresh})")
        ax.axvline(high_thresh, linestyle="-", label=f"High Risk ({high_thresh})")
        ax.set_xlabel("Risk Score")
        ax.set_ylabel("Transactions")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Decision Breakdown")
        decision_counts = (
            scored_df["decision"]
            .value_counts()
            .reindex(["Low risk", "Review", "High risk"], fill_value=0)
        )
        st.bar_chart(decision_counts)

    st.subheader("Top Highest-Risk Transactions")
    preview_cols = [
        c
        for c in [
            "transaction_id",
            "amount_usd",
            "merchant_category",
            "risk_score",
            "decision",
            "anomaly_status",
            "top_factors",
        ]
        if c in scored_df.columns
    ]
    st.dataframe(
        scored_df.sort_values("risk_score", ascending=False)[preview_cols].head(25),
        width="stretch",
    )

with tab2:
    st.subheader("Filter & Inspect Individual Transactions")

    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        selected_decisions = st.multiselect(
            "Filter by Decision",
            ["High risk", "Review", "Low risk"],
            default=["High risk", "Review"],
        )
    with f2:
        anomaly_filter = st.selectbox("Anomaly Status", ["All", "Anomaly", "Normal"])
    with f3:
        search_id = st.text_input(
            "Search by Transaction ID (optional)", placeholder="e.g. 1042 or TX1005"
        )

    filtered = scored_df.copy()
    if selected_decisions:
        filtered = filtered[filtered["decision"].isin(selected_decisions)]
    if anomaly_filter != "All":
        filtered = filtered[filtered["anomaly_status"] == anomaly_filter]
    if search_id.strip():
        filtered = filtered[
            filtered["transaction_id"]
            .astype(str)
            .str.contains(search_id.strip(), case=False, na=False)
        ]

    st.write(f"Showing **{len(filtered):,}** matching transactions:")
    show_cols = [
        c
        for c in [
            "transaction_id",
            "amount_usd",
            "fraud_probability",
            "risk_score",
            "decision",
            "anomaly_status",
            "top_factors",
        ]
        if c in filtered.columns
    ]
    st.dataframe(
        filtered.sort_values("risk_score", ascending=False)[show_cols],
        width="stretch",
    )

    if not filtered.empty:
        st.divider()
        st.subheader("Individual Transaction Inspector")
        sorted_ids = (
            filtered.sort_values("risk_score", ascending=False)["transaction_id"]
            .astype(str)
            .tolist()
        )
        chosen_id = st.selectbox("Select a Transaction ID to inspect", sorted_ids)
        tx_row = filtered[filtered["transaction_id"].astype(str) == chosen_id].iloc[0]

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Risk Score", f"{int(tx_row['risk_score'])}/100")
        i2.metric("Decision", str(tx_row["decision"]))
        i3.metric("Fraud Probability", f"{float(tx_row['fraud_probability']):.2%}")
        i4.metric("Anomaly Check", str(tx_row["anomaly_status"]))

        st.markdown(f"**Why it was flagged / scored:** {tx_row['top_factors']}")
        st.markdown("**Full Transaction Details:**")
        details_df = pd.DataFrame(
            {
                "Field": tx_row.index.astype(str),
                "Value": [str(v) for v in tx_row.values],
            }
        )
        st.dataframe(details_df, width="stretch", hide_index=True)
    else:
        st.info("No transactions match the current filters.")

with tab3:
    st.subheader("Model Comparison on Held-Out Test Set (Imbalance-Aware Metrics)")
    comp_df = pd.DataFrame(metadata.get("model_comparison", []))
    if not comp_df.empty:
        st.caption(
            f"Saved active model: **{metadata.get('best_model')}** "
            "(selected by highest PR-AUC; threshold tuning also explored in experiments)"
        )
        display_comp = comp_df.drop(columns=["Confusion_Matrix"], errors="ignore")
        st.dataframe(display_comp, width="stretch")

        st.markdown("**Confusion Matrices `[True Neg, False Pos], [False Neg, True Pos]`:**")
        for item in metadata.get("model_comparison", []):
            st.write(f"- **{item['Model']}**: `{item['Confusion_Matrix']}`")

    st.divider()
    st.subheader("Transaction Amount & Pattern Insights")
    if "is_fraud" in scored_df.columns and "amount_usd" in scored_df.columns:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Average Transaction Amount: Legitimate (`0`) vs. Fraud (`1`)**")
            amt_by_fraud = scored_df.groupby("is_fraud")["amount_usd"].agg(
                ["count", "mean", "median"]
            )
            st.dataframe(amt_by_fraud, width="stretch")
        with a2:
            if "merchant_category" in scored_df.columns:
                st.markdown("**Fraud Rate by Merchant Category (%)**")
                cat_fraud = (
                    scored_df.groupby("merchant_category")["is_fraud"].mean() * 100
                ).sort_values(ascending=False)
                st.bar_chart(cat_fraud)

    if not drift_df.empty:
        st.divider()
        st.subheader("Feature Drift Diagnostics (Current Batch vs. Training Baseline)")
        st.dataframe(drift_df, width="stretch")

with tab4:
    st.subheader("Honest Limitations, Risks & Prototype Scope")
    st.markdown(
        """
        - **Precision vs. Recall Trade-Off:** Fraud represents a small minority of transactions (~1.7% in the dataset). Prioritizing high fraud recall increases false alarms, which can create analyst review overhead or customer friction if thresholds are too low.
        - **Anomaly & Heuristic Explanations:** Isolation Forest flags statistically unusual rows—not proven fraud—and plain-English factor notes highlight feature deviations/risk flags rather than exact causal proof.
        - **Concept Drift & Static Training:** Models trained on historical snapshot data can degrade as fraud tactics, merchant mix, or user behavior shift over time. Use the **Data Drift Notice** and **Feature Drift Diagnostics** as early-warning checks, not automated retraining.
        - **Prototype / Non-Production Disclaimer:** FinShield is an educational/portfolio ML prototype and should not be used as a standalone real-time payment-blocking engine without human review, live latency engineering, and financial compliance controls.
        """
    )