import streamlit as st
import numpy as np
import joblib

# ────────────────────────────────────────────────
# Load model & scaler
# ────────────────────────────────────────────────
model = joblib.load("model/breast_cancer_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# ────────────────────────────────────────────────
# Page config + disclaimer
# ────────────────────────────────────────────────
st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")
st.title("Breast Cancer Tumor Prediction")
st.markdown("**Logistic Regression • 5 selected features**")
st.caption("Owolabi David • 22CG031945 • CSC415 Project")

st.warning("""
**Important Disclaimer**  
This is an **educational demonstration only**.  
It is **NOT** a medical diagnostic tool and should **never** be used for real medical decisions.  
Always consult a qualified healthcare professional.
""")

# ────────────────────────────────────────────────
# Input form
# ────────────────────────────────────────────────
st.subheader("Enter Tumor Measurement Features")

col1, col2 = st.columns(2)

with col1:
    radius_mean    = st.number_input("Radius Mean", 5.0, 30.0, 12.0, step=0.1)
    texture_mean   = st.number_input("Texture Mean", 5.0, 40.0, 18.0, step=0.1)
    perimeter_mean = st.number_input("Perimeter Mean", 40.0, 200.0, 90.0, step=1.0)

with col2:
    area_mean      = st.number_input("Area Mean", 100.0, 2500.0, 650.0, step=10.0)
    smoothness_mean = st.number_input("Smoothness Mean", 0.05, 0.2, 0.1, step=0.001)

# ────────────────────────────────────────────────
# Predict button
# ────────────────────────────────────────────────
if st.button("Predict Tumor Type", type="primary"):
    # Prepare input in correct order
    input_data = np.array([[
        radius_mean,
        texture_mean,
        perimeter_mean,
        area_mean,
        smoothness_mean
    ]])

    # Scale using the same scaler used in training
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]  # probability of malignant (class 1)

    result = "Malignant (Cancerous)" if prediction == 1 else "Benign (Non-Cancerous)"
    confidence = prob if prediction == 1 else (1 - prob)

    if prediction == 1:
        st.error(f"**Prediction: {result}** (Confidence: {confidence:.1%})")
    else:
        st.success(f"**Prediction: {result}** (Confidence: {confidence:.1%})")

    st.info("This is for educational purposes only. Consult a doctor for real diagnosis.")