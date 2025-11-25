import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib

# ================================
# Load Model and Scaler
# ================================

def load_fetal_model():
    return load_model("C:/Users/RouaAcheche/Text/fetal_model__vf.keras")


def load_scaler():
    return joblib.load("C:/Users/RouaAcheche/Text/src/scaler.pkl")

model = load_fetal_model()
scaler = load_scaler()

# ================================
# Streamlit UI
# ================================
st.title(" Fetal Health Classification App")
st.markdown("Predict fetal health based on cardiotocogram (CTG) features.")

st.header("Enter the CTG Features")

# --- all 16 features (CTG standard dataset) ---
features = {
    "baseline_value": st.number_input("Baseline Value", 80.0, 200.0, 120.0),
    "accelerations": st.number_input("Accelerations", 0.0, 1.0, 0.003, step=0.001),
    "fetal_movement": st.number_input("Fetal Movement", 0.0, 1.0, 0.01, step=0.01),
    "uterine_contractions": st.number_input("Uterine Contractions", 0.0, 1.0, 0.005, step=0.001),
    "light_decelerations": st.number_input("Light Decelerations", 0.0, 1.0, 0.0, step=0.001),
    "severe_decelerations": st.number_input("Severe Decelerations", 0.0, 1.0, 0.0, step=0.001),
    "prolonged_decelerations": st.number_input("Prolonged Decelerations", 0.0, 1.0, 0.0, step=0.001),
    "abnormal_short_term_variability": st.number_input("Abnormal Short Term Variability", 0.0, 100.0, 15.0),
    "mean_value_of_short_term_variability": st.number_input("Mean STV", 0.0, 10.0, 1.5),
    "percentage_of_time_with_abnormal_long_term_variability": st.number_input("Percentage of Time with Abnormal LTV", 0.0, 100.0, 20.0),
    "mean_value_of_long_term_variability": st.number_input("Mean LTV", 0.0, 50.0, 10.0),
    "histogram_width": st.number_input("Histogram Width", 0.0, 200.0, 60.0),
    "histogram_min": st.number_input("Histogram Min", 50.0, 200.0, 100.0),
    "histogram_max": st.number_input("Histogram Max", 50.0, 200.0, 160.0),
    "histogram_number_of_peaks": st.number_input("Histogram Peaks", 0.0, 10.0, 2.0),
    "histogram_number_of_zeroes": st.number_input("Histogram Zeroes", 0.0, 20.0, 5.0),
}

# Convert to DataFrame
input_df = pd.DataFrame([features])


# Prediction

if st.button(" Predict Fetal Health"):
    # Apply the same scaling used during training
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)
    predicted_class = np.argmax(prediction, axis=1)[0] + 1  # adjust if model output 0-indexed

    # Label mapping
    labels = {1: "Normal", 2: "Suspect", 3: "Pathological"}

    st.success(f"**Predicted Fetal Health:** {labels.get(predicted_class, 'Unknown')}")
