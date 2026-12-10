# Customer Churn Prediction — Final Project Report

## 1. Problem Statement
The objective of this project is to predict whether a telecom customer is likely to leave the company. Early identification of potential churners helps the business take preventive retention actions and reduce customer loss.

## 2. Dataset
The IBM Telco Customer Churn dataset was used.

- Total records: 7,043
- Original columns: 21
- Input features: 20
- Target variable: Churn (Yes/No)
- Training records: 5,634 (80%)
- Testing records: 1,409 (20%)

## 3. Methodology
The dataset was inspected, cleaned, and explored using visualizations. Five new features were engineered: TenureGroup, AverageMonthlySpend, TotalServices, HasMultipleServices, and IsMonthToMonth.

A preprocessing pipeline was built using SimpleImputer, StandardScaler, OneHotEncoder, and ColumnTransformer.

Logistic Regression, Random Forest, and XGBoost were evaluated. Hyperparameter tuning was performed using RandomizedSearchCV with ROC-AUC scoring. XGBoost was selected as the final model. A classification threshold of 0.5519 was selected using training data to target at least 75% churn recall.

## 4. Final Test Results

**Selected Model:** XGBoost  
**Selected Threshold:** 0.5519

| Metric | Test Result |
|---|---:|
| Accuracy | 76.93% |
| Precision | 54.70% |
| Recall | 76.20% |
| F1-score | 0.6369 |
| ROC-AUC | 0.8471 |

**Confusion Matrix**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 799 | 236 |
| Actual Churn | 89 | 285 |

The model correctly identified 285 actual churners out of 374, achieving 76.2% recall.

## 5. Limitations
The model is based on historical customer data and may not capture future changes in customer behaviour. Some customers predicted to churn may actually stay, resulting in unnecessary retention efforts. Model performance may also change when applied to new customer populations.

## 6. Business Recommendations
The business can use churn probabilities to prioritize customers for retention campaigns. Customers with higher predicted churn risk can be offered suitable discounts, improved customer support, or alternative contract options.

The model should be monitored regularly and retrained when new customer data becomes available. Retention campaign effectiveness should also be measured to assess whether these interventions reduce churn.


### SHAP Explainability Analysis (Bonus Challenge)

SHAP (SHapley Additive exPlanations) was used to understand how individual features influence the XGBoost model's churn predictions. Three individual customer predictions were analyzed using SHAP TreeExplainer and waterfall plots.

**Customer 1 – Predicted No Churn (5.67%)**

The strongest factors reducing churn prediction included customer tenure, the engineered IsMonthToMonth feature, and a two-year contract. Although average monthly spending and monthly charges increased the churn score, the overall prediction remained low.

**Customer 2 – Predicted Churn (87.39%)**

The strongest visible factors increasing churn prediction included the month-to-month contract indicator, tenure, average monthly spending, fiber-optic internet service, and monthly charges. These contributions pushed the prediction above the selected decision threshold.

**Customer 3 – Predicted No Churn (16.56%)**

Most of the strongest feature contributions reduced the churn prediction. These included the month-to-month contract indicator, online security feature, tenure, and internet service. A one-year contract feature contributed positively, but the overall prediction remained below the decision threshold.

**Conclusion:** SHAP helped explain individual model predictions by identifying which features increased or decreased the model's churn score. This makes the model more interpretable and helps identify customers who may need retention attention.

*Note: SHAP values represent contributions to the model's raw output, not direct changes in churn probability. Feature contributions indicate model associations, not causation.*