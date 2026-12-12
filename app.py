import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path

# ---------------------------------------------------------
# EduPredict - Student Academic Outcome Prediction
# Uses the saved ANN model, StandardScaler and LabelEncoder.
# Keep these three files in the same GitHub repository:
# edupredict_model1.keras, scaler.pkl, label_encoder.pkl
# ---------------------------------------------------------

st.set_page_config(
    page_title="EduPredict | Student Outcome Prediction",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(110deg, #101b65, #2456a6);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin: 0;}
    .hero p {color: #e7edff; margin-bottom: 0;}
    .result {
        padding: 1.2rem;
        border-radius: 12px;
        background: white;
        border: 1px solid #e1e7f0;
        text-align: center;
    }
    .small-note {color: #64748b; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "edupredict_model1.keras"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

FEATURES = [
    "Marital Status",
    "Application order",
    "Daytime/evening attendance",
    "Previous qualification (grade)",
    "Admission grade",
    "Educational special needs",
    "Scholarship holder",
    "Course",
    "Previous qualification",
    "Father's qualification",
    "Displaced",
    "Debtor",
    "Gender",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]

@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH, ENCODER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing project file(s): " + ", ".join(missing) +
            ". Upload all three model files to the same GitHub repository as app.py."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder

st.markdown("""
<div class="hero">
  <h1>🎓 EduPredict</h1>
  <p>Student Academic Outcome Prediction using an Artificial Neural Network</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the student's personal, admission and first-semester academic "
    "information to estimate the likely academic outcome."
)
