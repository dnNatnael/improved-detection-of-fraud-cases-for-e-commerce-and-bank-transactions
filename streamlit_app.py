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
from sklearn.ensemble import RandomForestClassifier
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


@st.cache_resource
def build_demo_model(domain: str) -> RandomForestClassifier:
    """
    Build and cache a lightweight synthetic demo model when no .pkl exists in models/.
    Ensures the hosted app works out of the box for testing the UI and pipeline.
    """
    rng = np.random.default_rng(42)
    n_samples = 600

    if domain == "fraud_data":
        # Match numeric + engineered columns from engineer_features(..., "fraud_data")
        base_time = datetime(2025, 1, 1, 12, 0, 0)
        is_fraud = rng.binomial(1, 0.15, size=n_samples)
        purchase_value = np.where(
            is_fraud == 1,
            rng.uniform(80, 300, size=n_samples),
            rng.uniform(10, 120, size=n_samples),
        )
        # Fraudulent cases skew toward quick purchases after signup
        hours_since_signup = np.where(
            is_fraud == 1,
            rng.uniform(0.01, 0.5, size=n_samples),
            rng.uniform(2.0, 500.0, size=n_samples),
        )
        signup_times = [base_time for _ in range(n_samples)]
        purchase_times = [
            base_time + timedelta(hours=float(h)) for h in hours_since_signup
        ]
        demo_df = pd.DataFrame(
            {
                "user_id": rng.integers(1, 5000, size=n_samples),
                "signup_time": signup_times,
                "purchase_time": purchase_times,
                "purchase_value": purchase_value,
                "age": rng.integers(18, 70, size=n_samples),
                "ip_address": rng.uniform(1e7, 4e9, size=n_samples),
            }
        )
        featured = engineer_features(demo_df, dataset_type="fraud_data")
        X = featured.select_dtypes(include=[np.number])
    else:
        # Match numeric + engineered columns from engineer_features(..., "creditcard")
        is_fraud = rng.binomial(1, 0.10, size=n_samples)
        data = {
            "Time": rng.uniform(0, 172800, size=n_samples),
            "Amount": np.where(
                is_fraud == 1,
                rng.uniform(100, 1500, size=n_samples),
                rng.uniform(1, 200, size=n_samples),
            ),
        }
        for i in range(1, 29):
            shift = -1.5 if (is_fraud.any() and i in (4, 11, 14, 17)) else 0.0
            data[f"V{i}"] = rng.normal(0, 1, size=n_samples) + (is_fraud * shift)
        demo_df = pd.DataFrame(data)
        featured = engineer_features(demo_df, dataset_type="creditcard")
        X = featured.select_dtypes(include=[np.number])

    clf = RandomForestClassifier(
        n_estimators=50,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X, is_fraud)
    return clf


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


def render_sidebar() -> tuple[object, str, float]:
    """Render sidebar controls for model selection, upload, and threshold tuning."""
    st.sidebar.title("🛡️ Fraud Detection")
    st.sidebar.markdown("Configure model and scoring threshold.")

    model_files = list_saved_models()
    uploaded_model = st.sidebar.file_uploader(
        "Upload Trained Model (.pkl / .joblib)",
        type=["pkl", "joblib"],
        help="Optional: upload a model saved by scripts/train_fraud_models.py",
    )

    model = None
    model_source = ""

    if uploaded_model is not None:
        model = joblib.load(uploaded_model)
        model_source = f"Uploaded: {uploaded_model.name}"
        st.sidebar.success(f"Using uploaded model: `{uploaded_model.name}`")
    elif model_files:
        model_names = [m.name for m in model_files]
        selected_name = st.sidebar.selectbox("Trained Model (`models/`)", model_names)
        model = load_model(str(MODELS_DIR / selected_name))
        model_source = f"Saved: {selected_name}"
        st.sidebar.success(f"Loaded `models/{selected_name}`")
    else:
        demo_choice = st.sidebar.selectbox(
            "Model Source (Demo Mode)",
            [
                "Demo: E-commerce Fraud (Synthetic)",
                "Demo: Credit Card Fraud (Synthetic)",
            ],
        )
        domain = "fraud_data" if "E-commerce" in demo_choice else "creditcard"
        model = build_demo_model(domain)
        model_source = demo_choice
        st.sidebar.info(
            "Running with a **synthetic demo model** because `models/` has no `.pkl` files yet. "
            "Upload a `.pkl` above or run `python scripts/train_fraud_models.py` locally and commit it to `models/`."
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
    return model, model_source, threshold


def render_single_transaction_tab(model, model_source: str, threshold: float):
    """Render single-transaction scoring forms for E-commerce and Credit Card."""
    st.subheader("Score a Single Transaction")
    st.caption(f"Active model: **{model_source}**")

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


def render_batch_tab(model, model_source: str, threshold: float):
    """Render batch CSV upload and scoring."""
    st.subheader("Batch Transaction Scoring (CSV)")
    st.caption(f"Active model: **{model_source}**")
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


def render_about_tab():
    """Render an About section describing the project, pipeline, and datasets."""
    st.subheader("About This Project")
    st.markdown(
        """
        ###  Business Objective
        Built for **Adey Innovations Inc.**, this system detects fraudulent transactions across two domains
        while minimizing false positives (customer friction) and handling severe class imbalance:

        1. **E-commerce Transactions (`Fraud_Data.csv`)**: Identifies suspicious online purchases using
           user behavior, device/browser/traffic source metadata, purchase timing, and IP-to-country geolocation.
        2. **Bank Credit Card Transactions (`creditcard.csv`)**: Detects fraudulent card payments using
           28 anonymized PCA features (`V1`–`V28`), transaction `Amount`, and elapsed `Time`.

        ---

        ###  How the Pipeline Works
        1. **Data Loading & Cleaning (`src/data_loading.py`, `src/data_cleaning.py`)**:
           Standardizes timestamps and numeric types, removes duplicates, and filters invalid ages or negative amounts.
        2. **Feature Engineering (`src/feature_engineering.py`)**:
           - *E-commerce*: Maps IP addresses to countries (`IpAddress_to_Country.csv`) and engineers
             `hour_of_day`, `day_of_week`, `is_weekend`, `is_night`, `time_since_signup`,
             `quick_purchase` (< 5 min), `transaction_count`, and `rapid_transactions` (< 1 hr).
           - *Credit Card*: Computes row-wise `V1`–`V28` statistics (`features_mean`, `features_std`,
             `features_min`, `features_max`), `log_amount`, and cyclical time encodings (`hour_sin`, `hour_cos`).
        3. **Preprocessing & Imbalance Handling (`src/preprocessing.py`)**:
           Stratified 80/20 train-test split, `StandardScaler`/`MinMaxScaler` fit on training data only,
           one-hot encoding, and **SMOTE** oversampling on the training set.
        4. **Model Training & Evaluation (`scripts/train_fraud_models.py`)**:
           Trains **Logistic Regression** (baseline) and **XGBoost** (ensemble) with 5-fold stratified
           cross-validation, evaluating ROC-AUC, PR-AUC, F1, precision, and recall.
        5. **Explainability (`scripts/shap_model_explainability.py`)**:
           Uses **SHAP** to explain global feature importance and individual fraud predictions.

        ---

        ###  Using This Dashboard
        - **Single Transaction**: Score an individual e-commerce or credit card transaction and inspect engineered features.
        - **Batch CSV Scoring**: Upload a CSV file, optionally run feature engineering, adjust the decision threshold, and download `fraud_predictions.csv`.
        - **Charts & Visuals**: Browse EDA and evaluation plots from `temp_charts/`.
        - **Sidebar Model Source**: Uses `.pkl`/`.joblib` models from `models/`, an uploaded `.pkl` file, or the built-in **synthetic demo model** when no trained `.pkl` is present.

        ---

        ### 📬 Contact
        Have questions, inquiries, or feedback?
        📧 Email: [natnael.yilma27@gmail.com](mailto:natnael.yilma27@gmail.com?subject=Question%20about%20Fraud%20Detection) ([Gmail](https://mail.google.com/mail/?view=cm&fs=1&to=natnael.yilma27@gmail.com&su=Question%20about%20Fraud%20Detection)) • 📞 Phone: +251 929 709 562
        """
    )


def main():
    model, model_source, threshold = render_sidebar()

    st.title("🛡️ Fraud Detection for E-commerce & Bank Transactions")
    st.markdown(
        "Interactive Streamlit interface for scoring transactions, adjusting decision thresholds, "
        "and inspecting EDA/model visualizations."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔍 Single Transaction", "📂 Batch CSV Scoring", "📊 Charts & Visuals", "ℹ️ About"]
    )
    with tab1:
        render_single_transaction_tab(model, model_source, threshold)
    with tab2:
        render_batch_tab(model, model_source, threshold)
    with tab3:
        render_charts_tab()
    with tab4:
        render_about_tab()

    st.markdown("---")
    st.caption(
        "📬 Have questions, inquiries, or feedback? "
        "📧 Email: [natnael.yilma27@gmail.com](mailto:natnael.yilma27@gmail.com?subject=Question%20about%20Fraud%20Detection) "
        "([Gmail](https://mail.google.com/mail/?view=cm&fs=1&to=natnael.yilma27@gmail.com&su=Question%20about%20Fraud%20Detection)) "
        "• 📞 Phone: +251 929 709 562"
    )


if __name__ == "__main__":
    main()
