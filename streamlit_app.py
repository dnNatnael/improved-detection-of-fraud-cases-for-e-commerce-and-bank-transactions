"""
Streamlit Dashboard for Fraud Detection (E-commerce & Bank Credit Card Transactions).

Run with:
    streamlit run streamlit_app.py
"""

from datetime import datetime, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.feature_engineering import engineer_features

MODELS_DIR = Path("models")
CHARTS_DIR = Path("temp_charts")


st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_model(model_path: str):
    """Load a serialized scikit-learn / XGBoost model from disk."""
    return joblib.load(model_path)


def list_saved_models() -> list[Path]:
    """Return all .pkl / .joblib model files in models/."""
    if not MODELS_DIR.exists():
        return []
    return sorted(
        list(MODELS_DIR.glob("*.pkl")) + list(MODELS_DIR.glob("*.joblib"))
    )


def align_features(df: pd.DataFrame, model) -> pd.DataFrame:
    """
    Align dataframe columns to match what the trained model expects.
    Drops non-numeric/target columns and fills any missing expected columns with 0.
    """
    df_aligned = df.copy()
    for target_col in ("class", "Class"):
        if target_col in df_aligned.columns:
            df_aligned = df_aligned.drop(columns=[target_col])

    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        for col in expected_features:
            if col not in df_aligned.columns:
                df_aligned[col] = 0
        return df_aligned[list(expected_features)]

    return df_aligned.select_dtypes(include=[np.number])


def predict_transactions(model, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Run fraud probability predictions and apply the decision threshold."""
    X = align_features(df, model)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = model.predict(X).astype(float)

    results = df.copy()
    results["fraud_probability"] = np.round(probs, 4)
    results["predicted_fraud"] = (probs >= threshold).astype(int)
    return results


def render_sidebar() -> tuple[Path | None, float]:
    """Render sidebar controls for model selection and threshold tuning."""
    st.sidebar.title("🛡️ Fraud Detection")
    st.sidebar.markdown("Configure model and scoring threshold.")

    model_files = list_saved_models()
    selected_model_path = None

    if model_files:
        model_names = [m.name for m in model_files]
        selected_name = st.sidebar.selectbox("Trained Model", model_names)
        selected_model_path = MODELS_DIR / selected_name
    else:
        st.sidebar.warning(
            "No trained models found in `models/`. "
            "Run `python scripts/train_fraud_models.py` first."
        )

    threshold = st.sidebar.slider(
        "Fraud Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Transactions with fraud probability >= threshold are flagged as fraud.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Built on `src/feature_engineering.py` and models saved by `scripts/train_fraud_models.py`."
    )
    return selected_model_path, threshold


def render_single_transaction_tab(model, threshold: float):
    """Render single-transaction scoring forms for E-commerce and Credit Card."""
    st.subheader("Score a Single Transaction")

    domain = st.radio(
        "Transaction Domain",
        ["E-commerce (Fraud_Data)", "Bank Credit Card (creditcard)"],
        horizontal=True,
    )

    if domain.startswith("E-commerce"):
        col1, col2, col3 = st.columns(3)
        with col1:
            user_id = st.number_input("User ID", min_value=1, value=10001, step=1)
            purchase_value = st.number_input("Purchase Value ($)", min_value=0.0, value=45.0, step=1.0)
            age = st.number_input("User Age", min_value=18, max_value=120, value=32, step=1)
        with col2:
            sex = st.selectbox("Sex", ["M", "F"])
            source = st.selectbox("Traffic Source", ["SEO", "Ads", "Direct"])
            browser = st.selectbox("Browser", ["Chrome", "Safari", "FireFox", "IE", "Opera"])
        with col3:
            ip_address = st.number_input("IP Address (numeric)", min_value=0.0, value=732758368.0)
            signup_dt = st.datetime_input(
                "Signup Time",
                value=datetime.now() - timedelta(days=7),
            )
            purchase_dt = st.datetime_input("Purchase Time", value=datetime.now())

        if st.button("Predict E-commerce Fraud", type="primary"):
            if model is None:
                st.error("Load or train a model first (`python scripts/train_fraud_models.py`).")
                return

            raw_df = pd.DataFrame(
                [
                    {
                        "user_id": user_id,
                        "signup_time": signup_dt,
                        "purchase_time": purchase_dt,
                        "purchase_value": purchase_value,
                        "source": source,
                        "browser": browser,
                        "sex": sex,
                        "age": age,
                        "ip_address": ip_address,
                    }
                ]
            )
            featured_df = engineer_features(raw_df, dataset_type="fraud_data")
            scored = predict_transactions(model, featured_df, threshold)
            prob = float(scored["fraud_probability"].iloc[0])
            is_fraud = int(scored["predicted_fraud"].iloc[0])

            if is_fraud:
                st.error(f"🚨 **FRAUD FLAGGED** — Fraud probability: **{prob:.2%}** (threshold: {threshold:.0%})")
            else:
                st.success(f"✅ **LEGITIMATE** — Fraud probability: **{prob:.2%}** (threshold: {threshold:.0%})")

            with st.expander("Engineered Features"):
                st.dataframe(featured_df)

    else:
        col1, col2 = st.columns(2)
        with col1:
            tx_time = st.number_input("Time (seconds since first tx)", min_value=0.0, value=3600.0)
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=120.0)
        with col2:
            v_values_text = st.text_area(
                "PCA Features V1–V28 (comma-separated, leave blank for zeros)",
                value="",
                height=100,
                placeholder="0.0, -1.2, 0.4, ... (28 values)",
            )

        if st.button("Predict Credit Card Fraud", type="primary"):
            if model is None:
                st.error("Load or train a model first (`python scripts/train_fraud_models.py`).")
                return

            if v_values_text.strip():
                try:
                    v_vals = [float(x.strip()) for x in v_values_text.split(",")]
                    if len(v_vals) != 28:
                        st.error(f"Expected 28 V-features, got {len(v_vals)}.")
                        return
                except ValueError:
                    st.error("Could not parse V1–V28 as comma-separated numbers.")
                    return
            else:
                v_vals = [0.0] * 28

            row = {"Time": tx_time, "Amount": amount}
            for idx, val in enumerate(v_vals, start=1):
                row[f"V{idx}"] = val

            raw_df = pd.DataFrame([row])
            featured_df = engineer_features(raw_df, dataset_type="creditcard")
            scored = predict_transactions(model, featured_df, threshold)
            prob = float(scored["fraud_probability"].iloc[0])
            is_fraud = int(scored["predicted_fraud"].iloc[0])

            if is_fraud:
                st.error(f"🚨 **FRAUD FLAGGED** — Fraud probability: **{prob:.2%}** (threshold: {threshold:.0%})")
            else:
                st.success(f"✅ **LEGITIMATE** — Fraud probability: **{prob:.2%}** (threshold: {threshold:.0%})")

            with st.expander("Engineered Features"):
                st.dataframe(featured_df)


def render_batch_tab(model, threshold: float):
    """Render batch CSV upload and scoring."""
    st.subheader("Batch Transaction Scoring (CSV)")
    uploaded_file = st.file_uploader("Upload a transactions CSV", type=["csv"])

    dataset_type = st.selectbox(
        "Apply Feature Engineering?",
        ["None (already preprocessed)", "fraud_data (E-commerce)", "creditcard (Bank)"],
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to score multiple transactions at once.")
        return

    df = pd.read_csv(uploaded_file)
    st.write(f"Loaded **{len(df):,}** rows × **{df.shape[1]}** columns.")
    st.dataframe(df.head(5))

    if model is None:
        st.warning("Train a model first (`python scripts/train_fraud_models.py`) to run predictions.")
        return

    if st.button("Run Batch Predictions", type="primary"):
        work_df = df.copy()
        if dataset_type.startswith("fraud_data"):
            work_df = engineer_features(work_df, dataset_type="fraud_data")
        elif dataset_type.startswith("creditcard"):
            work_df = engineer_features(work_df, dataset_type="creditcard")

        scored = predict_transactions(model, work_df, threshold)
        fraud_count = int(scored["predicted_fraud"].sum())
        fraud_rate = (fraud_count / len(scored) * 100) if len(scored) else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Transactions", f"{len(scored):,}")
        m2.metric("Flagged as Fraud", f"{fraud_count:,}")
        m3.metric("Flagged Rate", f"{fraud_rate:.2f}%")

        st.dataframe(scored.sort_values("fraud_probability", ascending=False).head(100))

        csv_bytes = scored.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scored CSV",
            data=csv_bytes,
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )


def render_charts_tab():
    """Display generated EDA and evaluation charts from temp_charts/."""
    st.subheader("Project Charts & Visuals")
    if not CHARTS_DIR.exists():
        st.info("No `temp_charts/` directory found.")
        return

    images = sorted(CHARTS_DIR.glob("*.png"))
    if not images:
        st.info("No PNG charts found in `temp_charts/`.")
        return

    cols = st.columns(2)
    for idx, img_path in enumerate(images):
        with cols[idx % 2]:
            st.image(str(img_path), caption=img_path.name, use_container_width=True)


def main():
    selected_model_path, threshold = render_sidebar()
    model = load_model(str(selected_model_path)) if selected_model_path else None

    st.title("🛡️ Fraud Detection for E-commerce & Bank Transactions")
    st.markdown(
        "Interactive Streamlit interface for scoring transactions, adjusting decision thresholds, "
        "and inspecting EDA/model visualizations."
    )

    tab1, tab2, tab3 = st.tabs(
        ["🔍 Single Transaction", "📂 Batch CSV Scoring", "📊 Charts & Visuals"]
    )
    with tab1:
        render_single_transaction_tab(model, threshold)
    with tab2:
        render_batch_tab(model, threshold)
    with tab3:
        render_charts_tab()


if __name__ == "__main__":
    main()
