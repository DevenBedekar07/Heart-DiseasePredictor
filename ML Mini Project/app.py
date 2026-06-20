import streamlit as st
import pandas as pd
import joblib
from datetime import datetime


st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="wide")


model = joblib.load("knn_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")


st.title("❤️ Heart Disease Risk Predictor")
st.caption("A simple screening tool using your trained KNN model. (Not a medical diagnosis)")

with st.expander("ℹ️ How to use", expanded=False):
    st.write(
        "Enter the patient details, click **Predict**, and the app will estimate risk based on the trained model. "
        "For uncertain cases, always consult a doctor."
    )


st.sidebar.header("👤 Patient Profile")

name = st.sidebar.text_input("Patient Name (optional)", value="")
age = st.sidebar.slider("Age", 18, 100, 40)
sex = st.sidebar.selectbox("Sex", ["M", "F"])

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ App Options")
show_probability = st.sidebar.toggle("Show probability (if available)", value=True)
download_report = st.sidebar.toggle("Enable report download", value=True)


col1, col2 = st.columns(2)

with col1:
    st.subheader("🩺 Symptoms & ECG")
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, 0.1)

with col2:
    st.subheader("🧪 Vitals & Lab")
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 120)
    cholesterol = st.number_input("Cholesterol (mg/dL)", 80, 700, 200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)


warnings = []
if cholesterol >= 500:
    warnings.append("Cholesterol looks extremely high (≥ 500). Please re-check entry.")
if resting_bp >= 200:
    warnings.append("Resting BP is very high (≥ 200). Please re-check entry.")
if max_hr < 80 and age < 40:
    warnings.append("MaxHR seems low for a young age. Please re-check entry.")

if warnings:
    st.warning("⚠️ Input check:\n- " + "\n- ".join(warnings))

predict = st.button("🔍 Predict Risk", use_container_width=True)

if predict:
    # Build raw input dict exactly like your training columns style
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1,
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    pred = int(model.predict(scaled_input)[0])

    prob = None
    if show_probability and hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(scaled_input)[0][1])  # probability of class 1

   
    st.markdown("---")
    st.subheader("📌 Result")

    if pred == 1:
        st.error("⚠️ **High Risk of Heart Disease**")
    else:
        st.success("✅ **Low Risk of Heart Disease**")

    if prob is not None:
        st.metric("Estimated Risk Probability", f"{prob*100:.1f}%")

        # Risk band
        if prob < 0.33:
            band = "Low"
        elif prob < 0.66:
            band = "Medium"
        else:
            band = "High"
        st.info(f"Risk Band: **{band}** (for screening purpose)")

    st.markdown("### 🧾 Suggested Next Steps (Screening Guidance)")
    if pred == 1:
        st.write(
            "- Consider consulting a doctor/cardiologist.\n"
            "- Recommended: ECG/Stress test & blood profile (as advised by doctor).\n"
            "- If chest pain, breathlessness, or dizziness is present → seek urgent medical advice."
        )
    else:
        st.write(
            "- Maintain healthy lifestyle (diet, activity, sleep).\n"
            "- If symptoms exist despite low risk, consult a doctor.\n"
            "- Regular checkups are recommended."
        )

    st.caption("Disclaimer: This tool is for educational screening only and is not a medical diagnosis.")

    if download_report:
        report = {
            "Generated At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Patient Name": name if name.strip() else "N/A",
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope,
            "Prediction": "High Risk" if pred == 1 else "Low Risk",
        }
        if prob is not None:
            report["Risk Probability"] = f"{prob*100:.1f}%"

        report_df = pd.DataFrame([report])
        csv_data = report_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Report (CSV)",
            data=csv_data,
            file_name="heart_risk_report.csv",
            mime="text/csv",
            use_container_width=True
        )
