# 🏦 CreditWise – Loan Approval Prediction System

## 📌 Project Overview

CreditWise is a Machine Learning-based Loan Approval Prediction System that predicts whether a loan application is likely to be approved based on an applicant's financial, personal, and employment information.

The project uses Logistic Regression and a Streamlit web application to provide loan approval predictions and estimated approval probabilities.

## 🎯 Objectives

- Understand and analyze loan applicant data.
- Perform data preprocessing and feature engineering.
- Train and evaluate multiple Machine Learning models.
- Select a suitable model based on evaluation metrics.
- Develop and deploy an interactive web application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- GitHub

## 📊 Machine Learning Workflow

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Handling Missing Values
5. Feature Engineering
6. Train-Test Split
7. Data Preprocessing
8. Model Training
9. Model Evaluation
10. Model Selection
11. Model Deployment

## 🤖 Models Evaluated

The following Machine Learning models were evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes

**Selected Model:** Logistic Regression

It achieved the highest F1-score and tied for the highest accuracy among the evaluated models.

## 📈 Model Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 90.00% |
| Precision | 87.50% |
| Recall | 80.33% |
| F1-Score | 83.76% |

*These results are based on the test dataset.*

## 🌐 Live Application

Try the deployed application:

https://creditwiseloanprediction-4mflwpynxhsgt5gj48pwpp.streamlit.app/

## 📸 Application Screenshots

### 1. Application Homepage
![CreditWise Homepage](creditwise_homepage.png)

### 2. Applicant Information
![Applicant Information](creditwise_applicant_information.png)

### 3. Employment & Personal Information
![Personal Information](creditwise_personal_information.png)

### 4. Loan Prediction Result
![Prediction Result](creditwise_prediction_result.png)

### 5. Model Performance
![Model Performance](creditwise_model_performance.png)

## 💻 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Firangi-Shashidhar/CreditWise_Loan_Prediction.git
```

### 2. Navigate to the project folder

```bash
cd CreditWise_Loan_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
CreditWise_Loan_Prediction/
│
├── app.py
├── loan_approval_pipeline.pkl
├── requirements.txt
└── README.md
```

## ⚠️ Disclaimer

This application is developed for educational and demonstration purposes. Predictions are based on a trained Machine Learning model and should not be considered actual financial or lending decisions.

## 👨‍💻 Author

**Shashidhar Firangi**

Machine Learning | Python | Java | Spring Boot
