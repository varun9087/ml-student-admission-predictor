import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("models/logistic_model.pkl", "rb"))

st.set_page_config(page_title="Student Admission Predictor", layout="centered")

st.title("🎓 Student Admission Prediction System")
st.write("Predict the probability of university admission using Machine Learning.")

st.divider()

# Input fields
gre = st.slider("GRE Score", 260, 340, 300)
toefl = st.slider("TOEFL Score", 80, 120, 100)
rating = st.slider("University Rating", 1, 5, 3)
sop = st.slider("SOP Strength", 1.0, 5.0, 3.0)
lor = st.slider("LOR Strength", 1.0, 5.0, 3.0)
cgpa = st.slider("CGPA", 6.0, 10.0, 8.0)
research = st.selectbox("Research Experience", [0,1])

st.divider()

if st.button("Predict Admission"):

    features = np.array([[gre, toefl, rating, sop, lor, cgpa, research]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("🎉 High Chance of Admission!")
    else:
        st.error("❌ Low Chance of Admission")

st.divider()

st.caption("Machine Learning Model: Logistic Regression")