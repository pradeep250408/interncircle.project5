import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

MODEL_PATH = "titanic_model.pkl"

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file '{path}' was not found. Make sure it is uploaded in the same folder as app.py.")
    return joblib.load(path)

st.title("🚢 Titanic Survival Prediction App")
st.write("Adjust the passenger details below to get a **real-time survival prediction** from our trained Decision Tree model.")

# Friendly message if model file is missing or corrupted
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError as e:
    st.error(f"⚠️ **Missing File:** {e}")
    st.stop()
except Exception:
    st.error("⚠️ **Error Loading Model:** The model file appears corrupted or incompatible. Please re-train and re-upload `titanic_model.pkl`.")
    st.stop()

st.divider()

# Inputs with sensible limits
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}[x])
    sex_label = st.radio("Gender", ["Male", "Female"], horizontal=True)
    sex = 0 if sex_label == "Male" else 1
    age = st.slider("Age (Years)", min_value=1, max_value=80, value=28)

with col2:
    sibsp = st.slider("Siblings / Spouses Aboard", min_value=0, max_value=8, value=0)
    parch = st.slider("Parents / Children Aboard", min_value=0, max_value=6, value=0)
    fare = st.slider("Ticket Fare ($)", min_value=0.0, max_value=300.0, value=32.0, step=1.0)

# Validate bad inputs safely
if age <= 0 or fare < 0:
    st.warning("⚠️ Please enter a positive age and a non-negative ticket fare.")
    st.stop()

input_data = pd.DataFrame([{
    "pclass": pclass,
    "sex": sex,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": fare
}])

st.divider()

# Prediction with friendly error handling
try:
    prediction = model.predict(input_data)[0]
    survival_prob = model.predict_proba(input_data)[0][1] * 100

    if prediction == 1:
        st.success(f"### Prediction: **Survived** ({survival_prob:.1f}% probability)")
    else:
        st.error(f"### Prediction: **Did Not Survive** ({survival_prob:.1f}% survival probability)")

    st.progress(int(survival_prob))
    st.caption("Model: Scikit-Learn Decision Tree Classifier (max_depth=4) loaded from titanic_model.pkl via joblib.")
except Exception:
    st.error("⚠️ Could not generate a prediction for the given input. Please check your values and try again.")
