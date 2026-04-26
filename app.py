import streamlit as st
import numpy as np
import joblib

st.title("👩‍💼 Employee Attrition Prediction")

st.write("This app predicts whether an employee will leave or stay.")

# Debug
st.write("✅ App loaded")

# Load model safely
try:
    model = joblib.load("model.pkl")
    st.write("✅ Model loaded")
except Exception as e:
    st.error(f"Model loading error: {e}")

# Inputs
age = st.number_input("Age", 18, 60, 30)
distance = st.number_input("Distance From Home", 0, 50, 10)
income = st.number_input("Monthly Income", 1000, 20000, 5000)
years = st.number_input("Total Working Years", 0, 40, 5)
job_sat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
work_life = st.slider("Work Life Balance (1-4)", 1, 4, 3)

# Prediction
if st.button("Predict"):
    data = [age, 800, distance, 3, 3, 60, 3, 2, job_sat, income,
            2, 15, 3, 3, 1, years, 2, work_life, 5, 3, 1, 3]

    try:
        prediction = model.predict([data])[0]

        if prediction == 1:
            st.error("⚠️ Employee is likely to leave")
        else:
            st.success("✅ Employee is likely to stay")

    except Exception as e:
        st.error(f"Prediction error: {e}")
