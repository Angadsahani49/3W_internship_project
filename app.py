"""Streamlit UI for predicting laptop prices from laptops.csv."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import prepare_features
from train_model import DATA_PATH, METADATA_PATH, MODEL_PATH, train_and_save

st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
)


@st.cache_resource
def load_model_and_metadata():
    """Load persisted model and metadata, training first if missing."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        train_and_save()
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    """Load and clean the raw laptops dataset for exploration."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def main() -> None:
    st.title("Laptop Price Prediction App")
    st.caption("Predict laptop prices using a machine learning pipeline trained on `laptops.csv`.")

    model, metadata = load_model_and_metadata()
    options = metadata["options"]

    tab_predict, tab_metrics, tab_explore = st.tabs(
        ["Predict Price", "Model Performance", "Dataset Explorer"]
    )

    with tab_predict:
        st.subheader("Configure Laptop Specifications")
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                company = st.selectbox("Company Name", options["CompanyName"])
                laptop_type = st.selectbox("Type of Laptop", options["TypeOfLaptop"])
                opsys = st.selectbox("Operating System", options["OpSys"])
                inches = st.slider(
                    "Screen Size (Inches)",
                    min_value=float(options["Inches_min"]),
                    max_value=float(options["Inches_max"]),
                    value=float(options["Inches_default"]),
                    step=0.1,
                )

            with col2:
                cpu = st.selectbox("CPU", options["Cpu"])
                ram = st.selectbox("RAM", options["Ram"])
                memory = st.selectbox("Memory / Storage", options["Memory"])
                weight = st.slider(
                    "Weight (kg)",
                    min_value=float(options["Weight_min"]),
                    max_value=float(options["Weight_max"]),
                    value=float(options["Weight_default"]),
                    step=0.05,
                )

            with col3:
                gpu = st.selectbox("GPU", options["Gpu"])
                resolution = st.selectbox("Screen Resolution", options["ScreenResolution"])
                st.markdown("---")
                st.markdown(f"**Active Model:** `{metadata['best_model']}`")
                st.markdown(
                    f"**Dataset Range:** ₹{options['Price_min']:,.0f} – ₹{options['Price_max']:,.0f}"
                )

            submitted = st.form_submit_button("Predict Price", type="primary", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame(
                [
                    {
                        "CompanyName": company,
                        "TypeOfLaptop": laptop_type,
                        "Inches": inches,
                        "ScreenResolution": resolution,
                        "Cpu": cpu,
                        "Ram": ram,
                        "Memory": memory,
                        "Gpu": gpu,
                        "OpSys": opsys,
                        "Weight": weight,
                    }
                ]
            )
            features_df = prepare_features(input_df)
            predicted_price = float(model.predict(features_df)[0])
            avg_price = float(options["Price_mean"])
            delta_pct = ((predicted_price - avg_price) / avg_price) * 100

            st.success("Prediction complete!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated Price", f"₹{predicted_price:,.2f}")
            m2.metric("Dataset Average Price", f"₹{avg_price:,.2f}")
            m3.metric("Difference vs Average", f"{delta_pct:+.1f}%")

            with st.expander("Selected Configuration Summary"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)

    with tab_metrics:
        st.subheader("Model Evaluation & Comparison")
        st.info(
            f"Best model selected by 5-fold cross-validation RMSE: **{metadata['best_model']}** "
            f"(trained on {metadata['dataset_rows']} records)."
        )

        metrics_df = pd.DataFrame(metadata["model_comparison"])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Test RMSE (Lower is Better)**")
            st.bar_chart(metrics_df.set_index("model")["test_rmse"])
        with chart_col2:
            st.markdown("**Test R² Score (Higher is Better)**")
            st.bar_chart(metrics_df.set_index("model")["test_r2"])

        if st.button("Retrain Model"):
            with st.spinner("Retraining models on laptops.csv..."):
                train_and_save()
                st.cache_resource.clear()
            st.success("Model retrained successfully. Refreshing...")
            st.rerun()

    with tab_explore:
        st.subheader("Dataset Overview (`laptops.csv`)")
        df = load_dataset(DATA_PATH)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Laptops", len(df))
        c2.metric("Brands", df["CompanyName"].nunique())
        c3.metric("Min Price", f"₹{df['Price'].min():,.0f}")
        c4.metric("Max Price", f"₹{df['Price'].max():,.0f}")

        st.markdown("**Average Price by Brand**")
        brand_avg = df.groupby("CompanyName")["Price"].mean().sort_values(ascending=False)
        st.bar_chart(brand_avg)

        st.markdown("**Sample Records**")
        st.dataframe(df.head(25), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
