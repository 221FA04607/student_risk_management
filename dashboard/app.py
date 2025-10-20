import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from joblib import load

st.set_page_config(page_title="🎓 AI Early Warning System", layout="wide")
st.title("🎓 AI Early Warning System for At-Risk Students")

uploaded = st.file_uploader("Upload CSV", type=["csv"]) 

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.subheader("Preview")
    st.dataframe(df.head())

    try:
        bundle = load("outputs/risk_model.pkl")
        model = bundle["model"]
        preprocessor = bundle["preprocessor"]

        X = df.drop(columns=[c for c in ["at_risk"] if c in df.columns])
        X_t = preprocessor.transform(X)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_t)[:, 1]
        else:
            raw = model.predict(X_t)
            if raw.ndim > 1:
                raw = raw[:, 0]
            proba = (raw - np.min(raw)) / (np.max(raw) - np.min(raw) + 1e-8)

        out = df.copy()
        out["risk_score"] = proba
        out["risk_percent"] = (proba * 100).round(0).astype(int)

        st.subheader("Predicted Risk Scores")
        st.dataframe(out)

        # Risk distribution
        st.subheader("Risk Distribution")
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.histplot(out["risk_score"], bins=10, kde=True, ax=ax)
        st.pyplot(fig)

        # Filter
        with st.expander("Filters"):
            min_risk = st.slider("Minimum risk", 0, 100, 0)
            filtered = out[out["risk_percent"] >= min_risk]
            st.dataframe(filtered)

        # Download
        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions CSV", csv, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Model not available or error during prediction: {e}")
else:
    st.info("Upload a CSV file to see predictions and charts.")
