import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Shale Soil CBR Predictor", page_icon="🧱", layout="centered")

bundle = joblib.load("best_cbr_model_85.pkl")
model = bundle["model"]
features = bundle["features"]
medians = bundle["feature_medians"]
equation = bundle["equation"]

st.title("Shale Soil CBR Machine Learning Predictor")
st.markdown(
    "Enter the 5 laboratory geotechnical index and compaction properties below to estimate soaked **California Bearing Ratio (CBR %)** "
    "using our validated **Ridge Regression** model (Validation R² = 0.8722, Adjusted R² = 0.8403)."
)

with st.expander("View Validated Model Equation"):
    st.code(equation, language="text")

col1, col2 = st.columns(2)
with col1:
    sg = st.number_input("Specific Gravity (SG)", value=float(round(medians["Specify Gravity"], 3)), step=0.01)
    pl = st.number_input("Plastic Limit (PL, %)", value=float(round(medians["Plastic Limit"], 3)), step=0.1)
    pi = st.number_input("Plasticity Index (PI, %)", value=float(round(medians["Plasticity index"], 3)), step=0.1)
with col2:
    omc = st.number_input("Optimum Moisture Content (OMC, %)", value=float(round(medians["OMC"], 3)), step=0.1)
    mdd = st.number_input("Maximum Dry Density (MDD, g/cm³)", value=float(round(medians["MDD"], 3)), step=0.01)

if st.button("Predict Soaked CBR (%)", type="primary", use_container_width=True):
    input_df = pd.DataFrame([[sg, pl, pi, omc, mdd]], columns=features)
    pred_cbr = float(np.ravel(model.predict(input_df))[0])

    st.success(f"### Predicted Soaked CBR: {pred_cbr:.2f} %")
    if pred_cbr < 2.0:
        st.warning("**Engineering Assessment:** Very Poor Shale Subgrade (< 2.0%) — Unsuitable without lime/cement stabilization or subgrade replacement.")
    elif pred_cbr < 3.0:
        st.info("**Engineering Assessment:** Poor Shale Subgrade (2.0% – 3.0%) — Typical weathered shale; chemical stabilization (lime/cement/pozzolan) recommended.")
    else:
        st.success("**Engineering Assessment:** Marginal / Fair Subgrade (> 3.0%) — Verify swelling potential before pavement construction.")
