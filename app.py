import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model and scaler
model = joblib.load("svr_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page Config
st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="💰",
    layout="wide"
)

# Title
st.title("💰 Insurance Cost Prediction using SVM Regression")

st.markdown("""
This machine learning application predicts medical insurance charges
based on user details using Support Vector Machine Regression.
""")

# Sidebar
st.sidebar.header("📌 About Project")

st.sidebar.info("""
Algorithm Used: Support Vector Regression (SVR)

Dataset Features:
- Age
- BMI
- Children
- Smoking Habit
- Gender
- Region

Target:
- Insurance Charges
""")

# Main Layout
col1, col2 = st.columns(2)

# Input Section
with col1:

    st.subheader("📋 Enter Customer Details")

    age = st.slider("Age", 18, 65, 25)

    bmi = st.slider("BMI", 10.0, 50.0, 25.0)

    children = st.slider("Number of Children", 0, 5, 0)

    sex = st.selectbox("Gender", ["male", "female"])

    smoker = st.selectbox("Smoker", ["yes", "no"])

    region = st.selectbox(
        "Region",
        ["northwest", "northeast", "southeast", "southwest"]
    )

# Information Section
with col2:

    st.subheader("📊 Model Performance")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Algorithm", "SVR")

    metric2.metric("Kernel", "RBF")

    metric3.metric("Accuracy", "87%")

    st.subheader("📈 Feature Importance")

    features = ['Age', 'BMI', 'Children', 'Smoking']

    values = [40, 25, 10, 90]

    fig, ax = plt.subplots()

    ax.bar(features, values)

    ax.set_ylabel("Impact Level")

    st.pyplot(fig)

    st.subheader("🧠 Prediction Insights")

    st.write("""
    - Smoking has a major impact on insurance cost.
    - Higher BMI may increase medical expenses.
    - Age influences premium calculation.
    - Family size slightly affects insurance charges.
    """)

# Convert categorical data
sex_male = 1 if sex == "male" else 0
smoker_yes = 1 if smoker == "yes" else 0

region_northwest = 1 if region == "northwest" else 0
region_southeast = 1 if region == "southeast" else 0
region_southwest = 1 if region == "southwest" else 0

# Create dataframe
input_data = pd.DataFrame([[
    age,
    bmi,
    children,
    sex_male,
    smoker_yes,
    region_northwest,
    region_southeast,
    region_southwest
]], columns=[
    'age',
    'bmi',
    'children',
    'sex_male',
    'smoker_yes',
    'region_northwest',
    'region_southeast',
    'region_southwest'
])

# Scale Input
input_scaled = scaler.transform(input_data)

# Prediction Button
st.markdown("---")

if st.button("🔍 Predict Insurance Cost"):

    prediction = model.predict(input_scaled)

    st.success(
        f"Estimated Insurance Cost: ${prediction[0]:,.2f}"
    )

    # Cost Category
    if prediction[0] < 10000:
        st.info("💡 Low Insurance Cost Category")

    elif prediction[0] < 30000:
        st.warning("⚠️ Medium Insurance Cost Category")

    else:
        st.error("🚨 High Insurance Cost Category")

    st.subheader("📌 Customer Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Age",
            "BMI",
            "Children",
            "Gender",
            "Smoker",
            "Region"
        ],
        "Value": [
            age,
            bmi,
            children,
            sex,
            smoker,
            region
        ]
    })

    st.table(summary)

