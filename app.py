"""Step 2: Simple web interface.  Run:  streamlit run app.py"""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Disease Prediction System", page_icon="🩺")


@st.cache_resource
def load():
    model = joblib.load("model.joblib")
    with open("model_meta.json") as f:
        meta = json.load(f)
    return model, meta


st.title("🩺 Disease Prediction System")
st.caption("Educational machine learning project - Breast Cancer Wisconsin (Diagnostic) public dataset")

st.warning(
    "**Disclaimer:** This tool is for learning and demonstration only. Its predictions are "
    "**not a medical diagnosis** and must not be used to make health decisions. "
    "Please consult a qualified doctor for any medical concern."
)

try:
    model, meta = load()
except FileNotFoundError:
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

st.write(f"Model: **{meta['model_name']}** | Test accuracy: **{meta['accuracy'] * 100:.1f}%**")
st.subheader("Enter tumour measurements")

values = {}
cols = st.columns(2)
for i, (feat, r) in enumerate(meta["features"].items()):
    with cols[i % 2]:
        values[feat] = st.number_input(
            feat.title(), min_value=0.0, max_value=r["max"] * 2, value=round(r["mean"], 4), format="%.4f"
        )

if st.button("Predict"):
    X = pd.DataFrame([values])
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    label = "Benign (non-cancerous)" if pred == 1 else "Malignant (cancerous)"
    confidence = proba[pred] * 100
    (st.success if pred == 1 else st.error)(f"Model prediction: **{label}** - confidence {confidence:.1f}%")
    st.progress(float(proba[1]), text=f"Probability benign: {proba[1] * 100:.1f}%")
    st.info("Reminder: this is a statistical model output, not a medical diagnosis.")