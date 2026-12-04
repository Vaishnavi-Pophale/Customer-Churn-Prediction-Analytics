
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("data/customer_churn.csv")
print("Available columns:")
print(df.columns.tolist())

print(df.head())

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Clean column values
df.columns = df.columns.str.strip()

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Remove customer ID because it is not predictive
df = df.drop(columns=["customerID"], errors="ignore")

# Remove rows with missing target values
df = df.dropna(subset=["Churn"])

# Convert target into binary values
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# 3. Exploratory Data Analysis
print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# 4. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# 5. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 7. Define ML models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42
    )
}

best_model = None
best_f1 = -1
best_model_name = ""

# 8. Train and compare models
for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("\n------------------------------")
    print("Model:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name

# 9. Save best model
os.makedirs("models", exist_ok=True)

bundle = {
    "model": best_model,
    "feature_columns": X.columns.tolist(),
    "model_name": best_model_name,
    "f1_score": best_f1
}

joblib.dump(bundle, "models/churn_model.joblib")

# 10. Final evaluation
final_predictions = best_model.predict(X_test)

print("\n========== BEST MODEL ==========")
print("Selected model:", best_model_name)

print("\nClassification Report:")
print(classification_report(
    y_test,
    final_predictions,
    target_names=["No Churn", "Churn"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_predictions))

print("\nModel saved successfully!")
print("Location: models/churn_model.joblib")
