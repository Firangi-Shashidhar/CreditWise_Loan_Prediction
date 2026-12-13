import streamlit as st
import pandas as pd
import joblib

# Load trained Machine Learning pipeline
model = joblib.load("loan_approval_pipeline.pkl")

# Feature Engineering
def engineer_features(input_data):
    input_data = input_data.copy()

    input_data["DTI_Ratio_Square"] = input_data["DTI_Ratio"] ** 2
    input_data["Credit_Score_Square"] = input_data["Credit_Score"] ** 2

    input_data = input_data.drop(
        columns=["Applicant_ID", "DTI_Ratio", "Credit_Score"],
        errors="ignore"
    )

    return input_data

# Page configuration
st.set_page_config(
    page_title="CreditWise - Loan Prediction",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS Styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7fa;
    }

    h1 {
        color: #1f4e79;
        text-align: center;
    }

    h2, h3 {
        color: #1f4e79;
    }

    div.stButton > button {
        background-color: #1f4e79;
        color: white;
        border-radius: 8px;
        height: 45px;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Application title
st.title("🏦 CreditWise - Loan Approval Prediction")

# Welcome message
st.write(
    "Welcome to CreditWise! "
    "Enter your applicant details to predict loan approval."
)
st.markdown("""
### About CreditWise

CreditWise is a Machine Learning-based Loan Approval Prediction System.

It uses applicant financial, personal, and employment details
to estimate the likelihood of loan approval.

**Model Used:** Logistic Regression

**Technology:** Python, Pandas, Scikit-learn, Streamlit
""")

st.divider()
st.divider()

st.header("Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:
    applicant_income = st.number_input(
        "Applicant Income",
        min_value=2009,
        max_value=19988,
        value=10000
    )

with col2:
    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=1,
        max_value=9996,
        value=5000
    )

with col3:
    age = st.number_input(
        "Age",
        min_value=21,
        max_value=59,
        value=30
    )

col1, col2, col3 = st.columns(3)

with col1:
    dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=3,
        value=1
    )

with col2:
    credit_score = st.number_input(
        "Credit Score",
        min_value=550,
        max_value=799,
        value=700
    )

with col3:
    existing_loans = st.number_input(
        "Existing Loans",
        min_value=0,
        max_value=4,
        value=1
    )

col1, col2, col3 = st.columns(3)

with col1:
    dti_ratio = st.number_input(
        "DTI Ratio",
        min_value=0.10,
        max_value=0.60,
        value=0.35,
        step=0.01
    )

with col2:
    savings = st.number_input(
        "Savings",
        min_value=73,
        max_value=19996,
        value=10000
    )

with col3:
    collateral_value = st.number_input(
        "Collateral Value",
        min_value=36,
        max_value=49954,
        value=20000
    )

col1, col2 = st.columns(2)

with col1:
    loan_amount = st.number_input(
        "Loan Amount",
        min_value=1015,
        max_value=39995,
        value=20000
    )

with col2:
    loan_term = st.number_input(
        "Loan Term (Months)",
        min_value=12,
        max_value=84,
        value=48,
        step=12
    )

st.divider()

st.header("Employment & Personal Information")

col1, col2 = st.columns(2)

with col1:
    employment_status = st.selectbox(
        "Employment Status",
        ["Salaried", "Self-employed", "Contract", "Unemployed"]
    )

with col2:
    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Single"]
    )

col1, col2 = st.columns(2)

with col1:
    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Personal", "Car", "Business", "Home", "Education"]
    )

with col2:
    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

col1, col2 = st.columns(2)

with col1:
    education_level = st.selectbox(
        "Education Level",
        ["Not Graduate", "Graduate"]
    )

with col2:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

employer_category = st.selectbox(
    "Employer Category",
    ["Private", "Government", "Unemployed", "MNC", "Business"]
)

st.divider()

# Prediction Button
if st.button("Predict Loan Approval"):

    # Collect applicant details
    input_data = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment_status,
        "Age": age,
        "Marital_Status": marital_status,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education_level,
        "Gender": gender,
        "Employer_Category": employer_category
    }])

    # Apply feature engineering
    processed_input = engineer_features(input_data)

        # Make prediction
    prediction = model.predict(processed_input)[0]

    # Calculate approval probability
    probabilities = model.predict_proba(processed_input)[0]

    yes_index = list(model.classes_).index("Yes")
    approval_probability = probabilities[yes_index] * 100

    # Display result
    if prediction == "Yes":
        st.success("Congratulations! Your loan is predicted to be APPROVED.")
    else:
        st.warning("Your loan is predicted to be NOT APPROVED.")

    # Display approval probability
    st.subheader("Loan Approval Probability")

    st.metric(
        label="Estimated Approval Probability",
        value=f"{approval_probability:.2f}%"
    )

    st.progress(float(approval_probability / 100))

    # Model Performance
st.divider()
st.header("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "90.00%")
col2.metric("Precision", "87.50%")
col3.metric("Recall", "80.33%")
col4.metric("F1-Score", "83.76%")