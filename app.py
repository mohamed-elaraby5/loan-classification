import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Default Prediction", layout="centered")
st.title("Loan Default Prediction")
st.write("Enter applicant and loan details to estimate default risk.")

# Load trained pipeline
model = joblib.load("code/MODEL.joblib")

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        person_age = st.number_input("person_age", min_value=18, max_value=100, value=25, step=1)
        person_income = st.number_input("person_income", min_value=0.0, value=50000.0, step=1000.0)
        person_home_ownership = st.selectbox(
            "person_home_ownership",
            options=["RENT", "MORTGAGE", "OWN", "OTHER"]
        )
        person_emp_length = st.number_input("person_emp_length", min_value=0.0, max_value=60.0, value=5.0, step=0.5)
        loan_intent = st.selectbox(
            "loan_intent",
            options=["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
        )
        loan_grade = st.selectbox(
            "loan_grade",
            options=["A", "B", "C", "D", "E", "F", "G"]
        )

    with col2:
        loan_amnt = st.number_input("loan_amnt", min_value=0.0, value=10000.0, step=500.0)
        loan_int_rate = st.number_input("loan_int_rate", min_value=0.0, max_value=50.0, value=11.0, step=0.1)
        loan_percent_income = st.number_input("loan_percent_income", min_value=0.0, max_value=1.5, value=0.20, step=0.01)
        cb_person_default_on_file = st.selectbox(
            "cb_person_default_on_file",
            options=["N", "Y"]
        )
        cb_person_cred_hist_length = st.number_input("cb_person_cred_hist_length", min_value=0, max_value=50, value=5, step=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    input_df = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }])

    pred = int(model.predict(input_df)[0])
    proba = float(model.predict_proba(input_df)[0, 1])

    st.subheader("Result")
    if pred == 1:
        st.error(f"High Default Risk (Class 1) — Probability: {proba:.2%}")
    else:
        st.success(f"Low Default Risk (Class 0) — Default Probability: {proba:.2%}")