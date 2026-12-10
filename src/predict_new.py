
import pandas as pd
import numpy as np
import joblib
import argparse
from pathlib import Path


# --------------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best_churn_model.joblib"

REPORTS_DIR = PROJECT_DIR / "reports"


# --------------------------------------------------
# 2. FEATURE ENGINEERING FUNCTION
# --------------------------------------------------

def create_features(data):

    data = data.copy()

    # Convert TotalCharges into numeric format
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    # Feature 1: Tenure Group
    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 36, np.inf],
        labels=["New", "Medium", "Long"]
    )

    # Feature 2: Average Monthly Spending
    data["AverageMonthlySpend"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    # Feature 3: Total Services
    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["TotalServices"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    # Feature 4: Multiple Services Indicator
    data["HasMultipleServices"] = (
        data["TotalServices"] > 1
    ).astype(int)

    # Feature 5: Month-to-Month Contract Indicator
    data["IsMonthToMonth"] = (
        data["Contract"] == "Month-to-month"
    ).astype(int)

    return data


# --------------------------------------------------
# 3. PREDICT NEW CUSTOMERS
# --------------------------------------------------

def predict_new_customers(input_file):

    # Check whether the saved model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}\n"
            "Please run the model-saving cell in your notebook first."
        )

    # Check whether input CSV exists
    input_path = Path(input_file)

    if not input_path.is_absolute():
        input_path = PROJECT_DIR / input_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    # Load saved model and threshold
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = bundle["threshold"]

    print("Model loaded successfully!")
    print("Selected model:", bundle["model_name"])
    print("Prediction threshold:", threshold)

    # Read new customer data
    new_data = pd.read_csv(input_path)

    print("\nInput dataset shape:", new_data.shape)

    # Preserve customer IDs
    if "customerID" in new_data.columns:

        customer_ids = new_data["customerID"]

    else:

        customer_ids = pd.Series(
            range(1, len(new_data) + 1),
            name="customerID"
        )

    # Apply feature engineering
    new_data = create_features(new_data)

    # Remove customerID because it is not a model feature
    new_data = new_data.drop(
        columns=["customerID"],
        errors="ignore"
    )

    # Generate churn probabilities
    probabilities = model.predict_proba(
        new_data
    )[:, 1]

    # Apply selected threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Create prediction results
    results = pd.DataFrame({

        "customerID": customer_ids,

        "churn_probability": probabilities,

        "predicted_churn": predictions

    })

    # Convert numerical predictions into labels
    results["predicted_churn"] = (
        results["predicted_churn"]
        .map({
            0: "No",
            1: "Yes"
        })
    )

    # Save predictions
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = REPORTS_DIR / "predictions.csv"

    results.to_csv(
        output_path,
        index=False
    )

    # Display results
    print("\nPREDICTIONS GENERATED SUCCESSFULLY!")

    print("\nFirst five predictions:")

    print(results.head())

    print("\nTotal customers predicted:", len(results))

    print("\nChurn prediction counts:")

    print(results["predicted_churn"].value_counts())

    print("\nPredictions saved to:")
    print(output_path)


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction"
    )

    parser.add_argument(
        "input_file",
        help="Path to the new customer CSV file"
    )

    args = parser.parse_args()

    predict_new_customers(args.input_file)
