
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------
# 2. LOAD MODEL
# ----------------------------------


from pathlib import Path

@st.cache_resource
def load_model():
    BASE_DIR = Path(__file__).resolve().parent

    possible_paths = [
        BASE_DIR / "models" / "churn_model.joblib",
        BASE_DIR / "churn_model.joblib"
    ]

    model_path = next(
        (path for path in possible_paths if path.is_file()),
        None
    )

    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Please check the GitHub repository."
        )

    return joblib.load(model_path)

# ----------------------------------
# 3. CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>
.main {
    background-color: #F7F8FC;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
}
h1 {
    color: #312E81;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# 4. SIDEBAR
# ----------------------------------

st.sidebar.title("📊 Churn Intelligence")

st.sidebar.write("Customer Analytics Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Explorer",
        "Risk Analysis",
        "Business Insights",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "AI-Powered Customer Churn Prediction System"
)

# ----------------------------------
# 5. UPLOAD DATASET
# ----------------------------------

st.title("📊 Customer Churn Intelligence")

st.write(
    "Predict customer churn, analyze customer behavior "
    "and discover business insights."
)

uploaded_file = st.file_uploader(
    "Upload Customer Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    df.columns = df.columns.str.strip()

    if df.empty:
        st.error("The uploaded dataset is empty.")
        st.stop()

    # Preserve actual churn if supplied
    actual_churn = None

    if "Churn" in df.columns:
        actual_churn = df["Churn"].copy()

    # Customer IDs
    if "customerID" in df.columns:
        customer_ids = df["customerID"].fillna(
            "Unknown"
        ).astype(str)
    else:
        customer_ids = pd.Series(
            [f"Customer_{i+1}" for i in range(len(df))]
        )

    # Prepare features
    X = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    ).copy()

    # Clean numeric data
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )

    feature_columns = model.feature_names_in_
    X = X.reindex(columns=feature_columns, fill_value=0)

    # Predictions
    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    # ----------------------------------
    # 6. CREATE RESULTS
    # ----------------------------------

    results = df.copy()

    results["Customer_ID"] = customer_ids

    results["Predicted_Churn"] = predictions

    results["Churn_Probability"] = (
        probabilities * 100
    ).round(2)

    results["Risk_Level"] = np.where(
        probabilities >= 0.70,
        "High Risk",
        np.where(
            probabilities >= 0.40,
            "Medium Risk",
            "Low Risk"
        )
    )

    results["Prediction"] = np.where(
        predictions == 1,
        "Likely to Churn",
        "Likely to Stay"
    )

    # ----------------------------------
    # 7. SIDEBAR FILTERS
    # ----------------------------------

    st.sidebar.subheader("Customer Filters")

    risk_options = [
        "All",
        "High Risk",
        "Medium Risk",
        "Low Risk"
    ]

    selected_risk = st.sidebar.selectbox(
        "Risk Level",
        risk_options
    )

    contract_options = ["All"]

    if "Contract" in results.columns:
        contract_options += sorted(
            results["Contract"].dropna().unique().tolist()
        )

    selected_contract = st.sidebar.selectbox(
        "Contract Type",
        contract_options
    )

    internet_options = ["All"]

    if "InternetService" in results.columns:
        internet_options += sorted(
            results["InternetService"].dropna().unique().tolist()
        )

    selected_internet = st.sidebar.selectbox(
        "Internet Service",
        internet_options
    )

    # Apply filters
    filtered = results.copy()

    if selected_risk != "All":
        filtered = filtered[
            filtered["Risk_Level"] == selected_risk
        ]

    if selected_contract != "All":
        filtered = filtered[
            filtered["Contract"] == selected_contract
        ]

    if selected_internet != "All":
        filtered = filtered[
            filtered["InternetService"] == selected_internet
        ]

    # ----------------------------------
    # 8. CALCULATE KPIs
    # ----------------------------------

    total = len(filtered)

    churn_count = int(
        filtered["Predicted_Churn"].sum()
    )

    churn_rate = (
        churn_count / total * 100 if total else 0
    )

    high_risk_count = int(
        (filtered["Risk_Level"] == "High Risk").sum()
    )

    monthly_revenue = 0

    if "MonthlyCharges" in filtered.columns:
        monthly_revenue = pd.to_numeric(
            filtered["MonthlyCharges"],
            errors="coerce"
        ).fillna(0).sum()

    revenue_at_risk = 0

    if "MonthlyCharges" in filtered.columns:
        revenue_at_risk = (
            pd.to_numeric(
                filtered["MonthlyCharges"],
                errors="coerce"
            ).fillna(0)
            * filtered["Churn_Probability"] / 100
        ).sum()

    # ----------------------------------
    # 9. OVERVIEW PAGE
    # ----------------------------------

    if page == "Overview":

        st.subheader("Business Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Customers",
            f"{total:,}"
        )

        c2.metric(
            "Predicted Churn",
            f"{churn_count:,}"
        )

        c3.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )

        c4.metric(
            "High Risk Customers",
            f"{high_risk_count:,}"
        )

        c5, c6 = st.columns(2)

        c5.metric(
            "Monthly Revenue",
            f"${monthly_revenue:,.2f}"
        )

        c6.metric(
            "Expected Revenue at Risk",
            f"${revenue_at_risk:,.2f}"
        )

        st.divider()

        st.subheader("Customer Analytics")

        left, right = st.columns(2)

        with left:

            risk_data = (
                filtered["Risk_Level"]
                .value_counts()
                .reindex(
                    ["Low Risk", "Medium Risk", "High Risk"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_data.columns = [
                "Risk Level",
                "Customers"
            ]

            fig = px.pie(
                risk_data,
                names="Risk Level",
                values="Customers",
                hole=0.45,
                title="Customer Risk Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.histogram(
                filtered,
                x="Churn_Probability",
                nbins=20,
                title="Churn Probability Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Churn Prediction Summary")

        prediction_counts = (
            filtered["Prediction"]
            .value_counts()
            .reset_index()
        )

        prediction_counts.columns = [
            "Prediction",
            "Customers"
        ]

        fig = px.bar(
            prediction_counts,
            x="Prediction",
            y="Customers",
            color="Prediction",
            title="Customers Likely to Stay vs Churn"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ----------------------------------
    # 10. CUSTOMER EXPLORER
    # ----------------------------------

    elif page == "Customer Explorer":

        st.subheader("🔎 Customer Explorer")

        search = st.text_input(
            "Search Customer ID"
        )

        customer_data = filtered.copy()

        if search:
            customer_data = customer_data[
                customer_data["Customer_ID"]
                .str.contains(search, case=False, na=False)
            ]

        st.write(
            f"Showing {len(customer_data)} customers"
        )

        st.dataframe(
            customer_data,
            use_container_width=True,
            hide_index=True
        )

        if not customer_data.empty:

            selected_id = st.selectbox(
                "Select Customer",
                customer_data["Customer_ID"].tolist()
            )

            customer = customer_data[
                customer_data["Customer_ID"] == selected_id
            ].iloc[0]

            st.divider()

            st.subheader("Customer Profile")

            a, b, c = st.columns(3)

            a.metric(
                "Churn Probability",
                f"{customer['Churn_Probability']:.2f}%"
            )

            b.metric(
                "Risk Category",
                customer["Risk_Level"]
            )

            c.metric(
                "Prediction",
                customer["Prediction"]
            )

            st.write("Customer Details")

            st.json({
                key: str(value)
                for key, value in customer.to_dict().items()
            })

    # ----------------------------------
    # 11. RISK ANALYSIS
    # ----------------------------------

    elif page == "Risk Analysis":

        st.subheader("⚠️ Customer Risk Analysis")

        high_risk = filtered[
            filtered["Risk_Level"] == "High Risk"
        ]

        medium_risk = filtered[
            filtered["Risk_Level"] == "Medium Risk"
        ]

        low_risk = filtered[
            filtered["Risk_Level"] == "Low Risk"
        ]

        a, b, c = st.columns(3)

        a.metric("High Risk", len(high_risk))
        b.metric("Medium Risk", len(medium_risk))
        c.metric("Low Risk", len(low_risk))

        st.divider()

        st.subheader("High-Risk Customers")

        st.dataframe(
            high_risk.sort_values(
                "Churn_Probability",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Risk Level Comparison")

        fig = px.box(
            filtered,
            x="Risk_Level",
            y="Churn_Probability",
            color="Risk_Level",
            title="Churn Probability by Risk Category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ----------------------------------
    # 12. BUSINESS INSIGHTS
    # ----------------------------------

    elif page == "Business Insights":

        st.subheader("💡 Business Intelligence")

        st.write(
            "Understand customer behavior and "
            "identify important business patterns."
        )

        if "Contract" in filtered.columns:

            contract_data = (
                filtered.groupby("Contract")
                .agg(
                    Customers=("Predicted_Churn", "size"),
                    Predicted_Churn=("Predicted_Churn", "sum")
                )
                .reset_index()
            )

            contract_data["Churn Rate"] = (
                contract_data["Predicted_Churn"]
                / contract_data["Customers"] * 100
            )

            fig = px.bar(
                contract_data,
                x="Contract",
                y="Churn Rate",
                color="Contract",
                title="Predicted Churn Rate by Contract"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                contract_data,
                use_container_width=True,
                hide_index=True
            )

        if "tenure" in filtered.columns:

            tenure_data = filtered.copy()

            tenure_data["Tenure Group"] = pd.cut(
                tenure_data["tenure"],
                bins=[-1, 12, 24, 48, 72],
                labels=[
                    "0-12 Months",
                    "13-24 Months",
                    "25-48 Months",
                    "49-72 Months"
                ]
            )

            tenure_summary = (
                tenure_data.groupby(
                    "Tenure Group",
                    observed=False
                )
                .agg(
                    Customers=("Predicted_Churn", "size"),
                    Predicted_Churn=("Predicted_Churn", "sum")
                )
                .reset_index()
            )

            tenure_summary["Churn Rate"] = (
                tenure_summary["Predicted_Churn"]
                / tenure_summary["Customers"].replace(0, np.nan)
                * 100
            )

            fig = px.bar(
                tenure_summary,
                x="Tenure Group",
                y="Churn Rate",
                title="Predicted Churn by Customer Tenure"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Retention Recommendations")

        st.success(
            "1. Prioritize high-risk customers "
            "for personalized retention campaigns."
        )

        st.info(
            "2. Review contract options and "
            "offer suitable long-term plans."
        )

        st.warning(
            "3. Investigate customer service issues "
            "and improve customer experience."
        )

        st.write(
            "4. Monitor customer behavior regularly "
            "to identify early warning signs."
        )

    # ----------------------------------
    # 13. MODEL INFORMATION
    # ----------------------------------

    elif page == "Model Information":

        st.subheader("🤖 Machine Learning Model")

        st.write(
            "This application uses a trained "
            "machine learning pipeline."
        )

        a, b = st.columns(2)

        a.metric(
            "Selected Model",
            bundle["model_name"]
        )

        b.metric(
            "Test F1 Score",
            f"{bundle['f1_score'] * 100:.2f}%"
        )

        st.divider()

        st.subheader("Model Details")

        st.write("Algorithm: Logistic Regression or selected best model")

        st.write("Training dataset: IBM Telco Customer Churn")

        st.write("Evaluation: Accuracy, Precision, Recall and F1-score")

        st.write("Input features:")

        st.write(feature_columns)

        st.info(
            "The displayed F1-score comes from the original "
            "held-out test set, not the uploaded dataset."
        )

    # ----------------------------------
    # 14. DOWNLOAD REPORT
    # ----------------------------------

    st.divider()

    st.subheader("📥 Export Customer Report")

    csv = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Filtered Customer Report",
        data=csv,
        file_name="customer_churn_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Customer Churn Intelligence | Machine Learning Analytics"
    )

else:

    st.info(
        "Upload your customer CSV dataset to access "
        "the complete analytics dashboard."
    )

    st.markdown("""
    ### Available Modules

    - Business Overview
    - Customer Explorer
    - Risk Analysis
    - Business Insights
    - Model Information
    """)
