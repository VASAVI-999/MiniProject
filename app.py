# streamlit_vehicle_prediction.py
import streamlit as st
import numpy as np
import joblib

# Load the saved RandomForestRegressor model
model = joblib.load("vehicle_count_model.pkl")

st.title("🚗 Vehicle Count Prediction App")
st.write("Enter the feature values below to predict the number of vehicles:")

# Feature names from your dataset
feature_names = [
    'season',
    'weather',
    'temp',
    'humidity',
    'windspeed',
    'casual',
    'day',
    'month',
    'year',
    'weekday',
    'am_or_pm',
    'holidays'
]

# Collect user input dynamically
user_input = []
for feature in feature_names:
    # Determine input type
    if feature in ['season', 'weather', 'weekday', 'am_or_pm', 'holidays']:
        value = st.number_input(f"{feature}", min_value=0, step=1)
    elif feature in ['temp', 'humidity', 'windspeed']:
        value = st.number_input(f"{feature}", min_value=0.0)
    else:
        value = st.number_input(f"{feature}", min_value=0)
    user_input.append(value)

# Prediction button
if st.button("Predict Vehicles"):
    # Convert input to numpy array and reshape
    X_input = np.array(user_input).reshape(1, -1)

    # Predict
    prediction = model.predict(X_input)
    st.success(f"🚘 Predicted Number of Vehicles: {round(prediction[0], 2)}")
