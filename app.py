"""Streamlit mini-app: paste a URL or upload a CSV of URLs.

Launch from the project root::

    streamlit run app.py

The app never downloads the submitted pages. Predictions use URL-string
features only, via the same ``extract_features`` function as training.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.predict import load_bundle, predict_url, predict_urls

st.set_page_config(page_title="Phishing URL detection", layout="centered")
st.title("Phishing URL detection")
st.caption(
    "URL-string features only. The submitted page is not fetched. "
    "This is a coursework classifier, not a security product."
)


@st.cache_resource
def _bundle():
    return load_bundle()


try:
    bundle = _bundle()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.write(f"Model: **{bundle.get('model_name')}**")
st.sidebar.write("Positive class: phishing")
st.sidebar.write("Selection rule: highest test F1")

url = st.text_input("URL", placeholder="https://example.com/login")
if st.button("Predict", type="primary"):
    if not url.strip():
        st.warning("Paste a URL first.")
    else:
        rec = predict_url(url.strip(), bundle=bundle)
        label = rec["prediction"]
        prob = rec["phishing_probability"]
        if label == "phishing":
            st.error(f"Prediction: **phishing**  \nP(phishing) = {prob:.3f}")
        else:
            st.success(f"Prediction: **legitimate**  \nP(phishing) = {prob:.3f}")
        if rec["suspicious"]:
            st.write("Flags from the URL string:")
            for item in rec["suspicious"]:
                st.write(f"- {item}")
        else:
            st.write(
                "No heuristic flags (https present, no @ / IP host / "
                "shortener / listed tokens)."
            )
        with st.expander("Feature vector"):
            st.json(rec["features"])

st.divider()
st.subheader("Optional CSV upload")
st.write("The file must contain a column named ``url``.")
uploaded = st.file_uploader("CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    if "url" not in df.columns:
        st.error("No ``url`` column in the uploaded file.")
    else:
        out = predict_urls(df["url"].astype(str).tolist(), bundle=bundle)
        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Download predictions CSV",
            out.to_csv(index=False).encode("utf-8"),
            file_name="url_predictions.csv",
            mime="text/csv",
        )
