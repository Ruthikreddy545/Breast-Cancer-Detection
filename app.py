import streamlit as st
import pandas as pd
import joblib
import base64

def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url(data:image/png;base64,{encoded});
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("bg.png")

# Load models
log_reg_model = joblib.load("model/logistic_regression.joblib")
rf_model = joblib.load("model/random_forest.joblib")

st.set_page_config(page_title="Breast Cancer Prediction", layout="centered")
st.markdown("<h1 style='color:#000000; font-weight:bold;'>🔍 Breast Cancer Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='color:#000000; font-weight:bold;'>Enter the tumor measurements below to predict if it's Malignant (M) or Benign (B).</h3>", unsafe_allow_html=True)


# ------------------- Single Input ------------------- #
st.subheader("Enter Measurements")
st.markdown("<span style='color:#000000; font-weight:bold;'>Radius Mean:</span>", unsafe_allow_html=True)
radius_mean = st.number_input("", min_value=0.0, step=0.1, key="radius_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Texture Mean:</span>", unsafe_allow_html=True)
texture_mean = st.number_input("", min_value=0.0, step=0.1, key="texture_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Perimeter Mean:</span>", unsafe_allow_html=True)
perimeter_mean = st.number_input("", min_value=0.0, step=0.1, key="perimeter_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Area Mean:</span>", unsafe_allow_html=True)
area_mean = st.number_input("", min_value=0.0, step=0.1, key="area_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Smoothness Mean:</span>", unsafe_allow_html=True)
smoothness_mean = st.number_input("", min_value=0.0, step=0.001, format="%.5f", key="smoothness_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Compactness Mean:</span>", unsafe_allow_html=True)
compactness_mean = st.number_input("", min_value=0.0, step=0.001, format="%.5f", key="compactness_mean")

st.markdown("<span style='color:#000000; font-weight:bold;'>Concavity Mean:</span>", unsafe_allow_html=True)
concavity_mean = st.number_input("", min_value=0.0, step=0.001, format="%.5f", key="concavity_mean")


features = pd.DataFrame([[radius_mean, texture_mean, perimeter_mean, area_mean,
                          smoothness_mean, compactness_mean, concavity_mean]],
                        columns=['radius_mean','texture_mean','perimeter_mean',
                                 'area_mean','smoothness_mean','compactness_mean','concavity_mean'])

if st.button("Predict"):
    log_reg_pred = log_reg_model.predict(features)[0]
    rf_pred = rf_model.predict(features)[0]
    st.markdown("<h4 style='color:#000000; font-weight:bold;'>Prediction Results</h4>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#000000; font-weight:bold;'>Logistic Regression: {'Malignant (M)' if log_reg_pred == 1 else 'Benign (B)'}</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#000000; font-weight:bold;'>Random Forest: {'Malignant (M)' if rf_pred == 1 else 'Benign (B)'}</p>", unsafe_allow_html=True)

# ------------------- Batch CSV Prediction ------------------- #
st.markdown("<h4 style='color:#000000; font-weight:bold;'>📁 Batch CSV Prediction</h4>", unsafe_allow_html=True)
st.markdown("<p style='color:#000000; font-weight:bold;'>Upload a CSV file with columns: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, compactness_mean, concavity_mean</p>", unsafe_allow_html=True)

# Always define uploaded_file at top-level
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    try:
        batch_data = pd.read_csv(uploaded_file)

        # Rename columns automatically if they match old names
        column_map = {
            'mean radius':'radius_mean',
            'mean texture':'texture_mean',
            'mean perimeter':'perimeter_mean',
            'mean area':'area_mean',
            'mean smoothness':'smoothness_mean',
            'mean compactness':'compactness_mean',
            'mean concavity':'concavity_mean'
        }
        batch_data.rename(columns=column_map, inplace=True)

        required_cols = ['radius_mean','texture_mean','perimeter_mean','area_mean',
                         'smoothness_mean','compactness_mean','concavity_mean']

        if all(col in batch_data.columns for col in required_cols):
            X_batch = batch_data[required_cols]

            batch_data['Logistic_Regression_Prediction'] = pd.Series(log_reg_model.predict(X_batch)).map({1:'M',0:'B'})
            batch_data['Random_Forest_Prediction'] = pd.Series(rf_model.predict(X_batch)).map({1:'M',0:'B'})

            st.subheader("Batch Prediction Results")
            st.dataframe(batch_data)

            csv = batch_data.to_csv(index=False)
            st.download_button(
                label="Download Predictions as CSV",
                data=csv,
                file_name="batch_predictions.csv",
                mime="text/csv"
            )
        else:
            st.error("CSV is missing some required columns.")
    except Exception as e:
        st.error(f"Error reading the file: {e}")
