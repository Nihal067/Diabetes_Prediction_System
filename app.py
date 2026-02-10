import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("diabetes_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Diabetes Prediction", layout="centered")

st.title("🩺 Diabetes Prediction App")
st.write("Enter patient medical details to predict diabetes risk.")

# Gender input
gender = st.selectbox("Gender", ["Select...", "Male", "Female"])

if gender != "Select...":
    gender_encoded = 1 if gender == "Male" else 0
    
    # Common fields for both
    glucose = st.number_input("Glucose", min_value=0)
    blood_pressure = st.number_input("Blood Pressure", min_value=0)
    insulin = st.number_input("Insulin", min_value=0)
    bmi = st.number_input("BMI", min_value=0.0, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
    age = st.number_input("Age", min_value=0)
    skin_thickness = st.number_input("Skin Thickness", min_value=0)
    
    # Gender-specific questions
    if gender == "Female":
        st.subheader("Female-Specific Information")
        pregnancies = st.number_input("Number of Pregnancies", min_value=0)
    else:  # Male
        st.subheader("Male-Specific Information")
        pregnancies = 0  # Not applicable for males

    if st.button("Predict"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        st.write("---")
        st.subheader("📋 Prediction Result")
        
        if prediction[0] == 1:
            st.error("🚨 Patient HAS Diabetes")
            st.write("Based on the medical details provided, this patient likely has diabetes.")
        else:
            st.success("✅ Patient DOES NOT have Diabetes")
            st.write("Based on the medical details provided, this patient does not appear to have diabetes.")

st.write("---")
st.caption("This tool assists prediction and is not a medical diagnosis.")
