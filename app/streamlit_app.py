# Build the Streamlit App (app/streamlit_app.py)
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Verify artifacts exist before rendering
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error(
        "Model artifacts not found in `models/`. "
        "Please run Cell 37 in `notebooks/01_bank_churn.ipynb` to generate "
        "`churn_pipeline.joblib` and `metrics.json`."
    )
    st.stop()

pipeline = load_pipeline()
metrics_data = load_metrics()

# ---------- Header ----------
st.title("🏦 Bank Churn Predictor")
st.caption(
    "Interactive customer churn prediction and model evaluation dashboard "
    "powered by our CV-tuned Scikit-learn Random Forest pipeline."
)

tab_predict, tab_eval = st.tabs([
    "🔮 Predict Customer Churn",
    "📊 Model Comparison & Evaluation",
])

# ==========================================================
# TAB 1 — LIVE PREDICTION INTERFACE
# ==========================================================
with tab_predict:
    st.subheader("Enter Customer Details")
    st.write(
        "Fill in the customer attributes below and click **Predict Churn Risk** "
        "to estimate whether this customer is likely to leave or stay."
    )

    with st.form("churn_input_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=40, step=1)
            geography = st.selectbox("Geography", options=["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", options=["Male", "Female"])
            credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=650)
            tenure = st.slider("Tenure (years with bank)", min_value=0, max_value=10, value=5)

        with col2:
            balance = st.number_input(
                "Account Balance ($)",
                min_value=0.0,
                max_value=300000.0,
                value=75000.0,
                step=1000.0,
                format="%.2f",
            )
            num_of_products = st.selectbox("Number of Bank Products", options=[1, 2, 3, 4], index=0)
            has_cr_card_label = st.selectbox("Has Credit Card?", options=["Yes", "No"], index=0)
            is_active_label = st.selectbox("Is Active Member?", options=["Yes", "No"], index=0)
            estimated_salary = st.number_input(
                "Estimated Annual Salary ($)",
                min_value=0.0,
                max_value=250000.0,
                value=100000.0,
                step=1000.0,
                format="%.2f",
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "CreditScore": int(credit_score),
            "Geography": geography,
            "Gender": gender,
            "Age": int(age),
            "Tenure": int(tenure),
            "Balance": float(balance),
            "NumOfProducts": int(num_of_products),
            "HasCrCard": 1 if has_cr_card_label == "Yes" else 0,
            "IsActiveMember": 1 if is_active_label == "Yes" else 0,
            "EstimatedSalary": float(estimated_salary),
        }])

        pred_class = int(pipeline.predict(input_df)[0])
        churn_prob = float(pipeline.predict_proba(input_df)[0, 1])

        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2, res_col3 = st.columns(3)
        if pred_class == 1:
            res_col1.metric("Predicted Class", "Likely to Leave")
            risk_banner = st.warning(
                f"**High Churn Signal:** This customer profile is predicted as **Likely to Leave** "
                f"(model churn score: **{churn_prob:.1%}**)."
            )
        else:
            res_col1.metric("Predicted Class", "Likely to Stay")
            risk_banner = st.success(
                f"**Lower Churn Signal:** This customer profile is predicted as **Likely to Stay** "
                f"(model churn score: **{churn_prob:.1%}**)."
            )

        res_col2.metric("Predicted Churn Probability", f"{churn_prob:.1%}")
        res_col3.metric("Decision Cutoff", "50.0%")

        st.write("**Relative Churn Score Gauge**")
        st.progress(min(max(churn_prob, 0.0), 1.0))

        st.info(
            "**Important Disclaimer — Prediction, Not a Guarantee:** "
            "This output is a statistical estimate learned from historical snapshot data (`Churn_Modelling.csv`). "
            "Because the final Random Forest used class balancing during training, raw probabilities are shifted "
            "upward relative to uncalibrated real-world odds. On our untouched test set, the model caught "
            f"{metrics_data['final_test_metrics']['Recall (Churn)']:.1%} of actual churners with "
            f"{metrics_data['final_test_metrics']['Precision (Churn)']:.1%} precision—so false alarms and missed "
            "churners both occur. Use this tool to prioritize human retention review, never as an automated decision."
        )

# ==========================================================
# TAB 2 — MODEL COMPARISON & FINAL EVALUATION
# ==========================================================
with tab_eval:
    st.subheader("Final Untouched Test Set Performance (Selected Champion)")
    st.caption(
        f"Champion: **{metrics_data['champion_model']}** — refitted on "
        f"{metrics_data['train_val_rows']:,} combined Train + Validation rows and evaluated once on "
        f"{metrics_data['test_rows']:,} untouched Test rows."
    )

    test_m = metrics_data["final_test_metrics"]
    kpi_cols = st.columns(5)
    for col, (metric_name, val) in zip(kpi_cols, test_m.items()):
        col.metric(metric_name, f"{val:.4f}")

    st.divider()

    # 1. Validation Comparison Table & Bar Chart (Decision Tree vs Random Forest vs XGBoost)
    st.subheader("Model Comparison on Validation Set (Decision Tree vs. Random Forest vs. XGBoost)")
    val_df = pd.DataFrame(metrics_data["validation_comparison"])
    st.dataframe(val_df, use_container_width=True, hide_index=True)

    tuned_df = val_df[val_df["Model"].str.contains("Tuned")].copy()
    if not tuned_df.empty:
        plot_metrics = ["Val Accuracy", "Val Precision", "Val Recall", "Val F1", "Val ROC-AUC"]
        melted = tuned_df.melt(
            id_vars="Model",
            value_vars=plot_metrics,
            var_name="Metric",
            value_name="Score",
        )
        fig_comp, ax_comp = plt.subplots(figsize=(10, 4.2))
        sns.set_theme(style="whitegrid")
        sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax_comp)
        ax_comp.set_title("CV-Tuned Model Families — Validation Set Comparison")
        ax_comp.set_ylim(0, 1.12)
        for container in ax_comp.containers:
            ax_comp.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        plt.tight_layout()
        st.pyplot(fig_comp)
        plt.close(fig_comp)

    st.divider()

    # 2. Side-by-Side: Final Test Confusion Matrix + Feature Importance
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Final Test Confusion Matrix")
        cm_arr = np.array(metrics_data["final_test_confusion_matrix"])
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted Stayed (0)", "Predicted Left (1)"],
            yticklabels=["Actual Stayed (0)", "Actual Left (1)"],
            ax=ax_cm,
        )
        ax_cm.set_title("Untouched Test Set Counts (n = 1,500)")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with chart_col2:
        st.subheader("Final Model Feature Importance")
        feat_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        clean_names = [name.replace("num__", "").replace("cat__", "") for name in feat_names]
        imp_series = pd.Series(
            pipeline.named_steps["model"].feature_importances_,
            index=clean_names,
        ).sort_values(ascending=False)

        fig_imp, ax_imp = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=imp_series.values, y=imp_series.index, hue=imp_series.index, legend=False, ax=ax_imp)
        ax_imp.set_title("Normalized Entropy Reduction Across Forest")
        ax_imp.set_xlabel("Importance")
        ax_imp.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)