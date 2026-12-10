# Customer Churn Prediction Using Machine Learning

## Project Overview

This project develops an end-to-end Machine Learning pipeline to predict customer churn using the IBM Telco Customer Churn dataset.

The objective is to identify customers who are likely to leave a telecommunications company so that businesses can take proactive retention measures.

## Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Original columns: 21
- Target variable: `Churn`
- Target classes: Yes (1) and No (0)

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Jupyter Notebook

## Project Structure

```text
Customer_Churn_Project/
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
├── .gitignore
├── requirements.txt
└── README.md
```

## Project Workflow

1. Data loading and exploration
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Feature engineering
5. Train-test splitting
6. Model training and cross-validation
7. Hyperparameter tuning
8. Model comparison
9. Decision threshold selection
10. Final model evaluation
11. SHAP explainability
12. New customer churn prediction

## Machine Learning Models

The following classification algorithms were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected as the final model.

## Final Model Performance

| Metric | Result |
|---|---:|
| Model | XGBoost |
| Accuracy | 76.93% |
| Precision | 54.70% |
| Recall | 76.20% |
| F1-score | 63.69% |
| ROC-AUC | 0.8471 |
| Decision Threshold | 55.19% |

The model achieved 76.2% recall, identifying approximately 76% of actual churn customers in the held-out test set.

## Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) was used to explain individual predictions.

Three customer records were analyzed to understand which features increased or decreased their predicted churn scores.

## Predicting New Customers

The trained model is saved using Joblib.

To generate predictions for new customers, run:

```bash
python src/predict_new.py data/new_customers.csv
```

The prediction results are saved to:

```text
reports/predictions.csv
```

## Installation and Setup

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Customer_Churn_Project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the prediction script:

```bash
python src/predict_new.py data/new_customers.csv
```

## Future Improvements

- Deploy the model using Flask or FastAPI.
- Build an interactive dashboard.
- Monitor model performance on new customer data.
- Improve recall while balancing precision and business costs.

## Conclusion

This project demonstrates an end-to-end customer churn prediction workflow, from raw data preprocessing to model development, evaluation, explainability, and prediction on new customer records.