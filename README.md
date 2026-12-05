# Customer Churn Prediction & Analytics

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses Machine Learning to predict which customers are likely to leave a telecom service and provides an interactive dashboard to explore customer behavior and churn risk.

The project uses the IBM Telco Customer Churn dataset, containing 7,043 customer records.

## Objectives

- Analyze customer data to understand churn patterns.
- Build Machine Learning models to predict customer churn.
- Identify customers who may be at high risk of leaving.
- Present insights through an interactive Streamlit dashboard.

## Technologies Used

- **Python** – Programming language
- **Pandas & NumPy** – Data cleaning and analysis
- **Scikit-learn** – Machine Learning
- **Streamlit** – Interactive dashboard
- **Plotly** – Data visualization
- **Joblib** – Model saving and loading

## Machine Learning Models

Two classification models were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier

### Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 76.01% |
| Precision | 50.4% | 53.6% |
| Recall | 78.3% | 71.4% |
| F1-Score | 61.4% | 61.2% |

**Final Model:** Logistic Regression was selected based on its slightly higher F1-score and better recall.

## Dashboard Features

- Customer churn overview and key metrics
- Customer explorer and filtering
- Customer churn risk analysis
- High-risk customer identification
- Business insights and visualizations
- Model performance information
- CSV download functionality

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
└── models/
    └── churn_model.joblib
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Customer-Churn-Prediction-Analytics.git
```

### 2. Open the project folder

```bash
cd Customer-Churn-Prediction-Analytics
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information such as:
- Demographics
- Services subscribed
- Contract details
- Payment methods
- Monthly and total charges
- Customer churn status

## Key Learning Outcomes

- Data preprocessing and exploratory data analysis
- Building and evaluating classification models
- Comparing machine learning model performance
- Saving and loading trained ML pipelines
- Developing interactive dashboards using Streamlit
- Communicating machine learning results through business insights

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Explore additional machine learning algorithms.
- Add more detailed customer retention recommendations.
- Deploy the dashboard online.

---

**Project:** Customer Churn Prediction & Analytics  
**Domain:** Machine Learning | Data Analytics | Customer Retention
