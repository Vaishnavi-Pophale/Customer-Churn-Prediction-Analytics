# Customer Churn Prediction & Analytics

An end-to-end Machine Learning project that predicts customer churn and provides business insights through an interactive Streamlit dashboard.

## Project Overview

Customer churn occurs when customers stop using a company's services. This project uses Machine Learning to identify customers who are likely to leave and helps businesses take preventive actions.

## Features

- Customer churn prediction
- Logistic Regression and Random Forest model comparison
- Customer risk segmentation (Low, Medium, High)
- Interactive analytics dashboard
- Customer search and filtering
- Revenue-at-risk estimation
- Contract and tenure analysis
- Customer retention recommendations
- Downloadable prediction reports

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Machine Learning Models

1. Logistic Regression
2. Random Forest Classifier

Logistic Regression was selected based on the F1-score comparison.

## Model Performance

| Metric | Logistic Regression |
|---|---:|
| Accuracy | 73.81% |
| Precision | 50.4% |
| Recall | 78.3% |
| F1 Score | 61.4% |

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── train_model.py
├── churn_model.joblib
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

4. Upload a compatible customer CSV dataset.

## Future Improvements

- Deploy the application online.
- Improve prediction performance.
- Add customer retention cost analysis.
- Integrate real-time customer data.

## Author

Vaishnavi Pophale

Machine Learning | Python | Data Analytics
