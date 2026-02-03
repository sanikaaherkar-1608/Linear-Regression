import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="CGPA to Package Predictor",
    page_icon="🎓",
    layout="centered"
)

# Load model
model = joblib.load("regression_model.joblib")

# Title & description
st.title("🎓 CGPA to Package Prediction App")
st.markdown(
    """
    Predict your *expected placement package (LPA)* based on CGPA  
    using a *Linear Regression ML model*.
    """
)

st.divider()

# Sidebar
st.sidebar.header("📊 Input Section")
cgpa = st.sidebar.slider(
    "Select your CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)

# Prediction
if st.sidebar.button("🚀 Predict Package"):
    cgpa_array = np.array([[cgpa]])
    prediction = model.predict(cgpa_array)
    predicted_package = prediction[0][0]

    # Result
    st.success(f"💰 *Predicted Package:* {predicted_package:.2f} LPA")

    st.divider()

    # ---------------- GRAPH SECTION ----------------
    st.subheader("📈 CGPA vs Package Trend")

    # Generate sample CGPA values
    cgpa_values = np.linspace(0, 10, 50).reshape(-1, 1)
    package_values = model.predict(cgpa_values)

    df = pd.DataFrame({
        "CGPA": cgpa_values.flatten(),
        "Package": package_values.flatten()
    })

    # Plot
    fig, ax = plt.subplots()
    ax.plot(df["CGPA"], df["Package"], label="Model Prediction")
    ax.scatter(cgpa, predicted_package, color="red", label="Your CGPA", zorder=5)

    ax.set_xlabel("CGPA")
    ax.set_ylabel("Package (LPA)")
    ax.set_title("CGPA vs Predicted Package")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ---------------- METRICS ----------------
    st.subheader("📌 Prediction Summary")

    col1, col2 = st.columns(2)
    col1.metric("Your CGPA", f"{cgpa}")
    col2.metric("Expected Package", f"{predicted_package:.2f} LPA")


    