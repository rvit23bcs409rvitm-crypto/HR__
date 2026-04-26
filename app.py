import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 1. Load the model and scaler
# Make sure these files are uploaded to the same folder on GitHub
try:
    model = pickle.load(open("hr_model.pkl", "rb"))
    scaler = pickle.load(open("hr_scaler.pkl", "rb"))
except FileNotFoundError:
    st.error("Missing Files: Please ensure 'hr_model.pkl' and 'hr_scaler.pkl' are in your GitHub repo.")

st.set_page_config(page_title="HR Attrition Predictor", layout="wide")

st.title("📊 HR Employee Attrition Predictor")
st.write("Fill in the employee details below to predict the likelihood of attrition.")

# 2. Input Fields - Organized into columns
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 65, 30)
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000)
    distance = st.number_input("Distance From Home (km)", 1, 50, 10)
    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5], index=1)

with col2:
    job_sat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    env_sat = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    work_life = st.slider("Work Life Balance (1-4)", 1, 4, 3)
    stock = st.slider("Stock Option Level (0-3)", 0, 3, 1)

with col3:
    years_at_co = st.number_input("Years at Company", 0, 40, 5)
    training = st.number_input("Training Times Last Year", 0, 6, 2)
    overtime = st.selectbox("Overtime", ["Yes", "No"])

# 3. Prediction Logic
if st.button("Run Attrition Analysis"):
    # CREATE THE 34-FEATURE ARRAY
    # This MUST be 34 to match your training data and scaler
    features = np.zeros(34)
    
    # Fill specific indices based on standard IBM dataset features
    features[0] = age
    features[4] = distance
    features[10] = env_sat
    features[13] = job_level
    features[15] = job_sat
    features[17] = monthly_income
    features[22] = 1 if overtime == "Yes" else 0  # Overtime encoding
    features[24] = stock
    features[26] = work_life
    features[27] = training
    features[30] = years_at_co

    # Prepare for model
    input_data = features.reshape(1, -1)
    
    try:
        # Scale the 34-feature input
        scaled_data = scaler.transform(input_data)
        
        # Predict
        prediction = model.predict(scaled_data)
        probability = model.predict_proba(scaled_data)

        st.markdown("---")
        if prediction[0] == 1:
            st.error(f"### ⚠️ High Risk: Employee is likely to leave.")
            st.write(f"Certainty: {probability[0][1]*100:.2f}%")
        else:
            st.success(f"### ✅ Low Risk: Employee is likely to stay.")
            st.write(f"Certainty: {probability[0][0]*100:.2f}%")
            
    except ValueError as e:
        st.warning("Feature Mismatch: Ensure you saved the HR scaler, not the Laptop scaler!")
        st.write(f"Technical Error: {e}")