# Telco Customer Churn Prediction (XGBoost & SHAP)

Machine learning pipeline for predicting customer churn in a telecommunications dataset. The project covers exploratory data analysis, data cleaning, hyperparameter tuning with Optuna, model interpretation using SHAP, threshold optimization, and benchmarking against baseline models.

## Project Structure

```text
telco-churn-prediction/
├── data/
│   └── Telco_customer_churn.xlsx
├── notebooks/
│   └── telco_churn_xgboost_shap.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Tech Stack
* **Data Analysis & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Modeling:** `xgboost` (native categorical support, `tree_method='hist'`), `scikit-learn` (`Pipeline`, `ColumnTransformer`)
* **Hyperparameter Tuning:** `optuna` (5-fold stratified cross-validation)
* **Interpretability:** `shap` (global summary plots & local waterfall plots)

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/AlonaBezotosna/telco-churn-prediction.git
   cd telco-churn-prediction
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Run `notebooks/telco_churn_xgboost_shap.ipynb`.

## Model Comparison

Because the target class is imbalanced (`73.5%` retained vs. `26.5%` churned), models were evaluated primarily by **PR-AUC** on a stratified holdout test set.

| Model | Train PR-AUC | Test PR-AUC | Test ROC-AUC | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost (Tuned with Optuna)** | **0.7550** | **0.6623** | **0.8525** | Best generalization; lowest train-test gap (`0.0927`) |
| **Random Forest (Baseline)** | 0.8010 | 0.6607 | 0.8505 | Competitive test score, moderate overfitting |
| **Logistic Regression (Baseline)** | 0.6936 | 0.6315 | 0.8408 | Underfits raw features without manual interaction terms |
| **XGBoost (Base)** | 0.9675 | 0.6187 | 0.8226 | Severely overfitted to high-cardinality features (`City`, `Zip_Code`) |

## Key Findings

* **Regularization & Overfitting Control:** Tuning tree depth (`max_depth=4`) and `min_child_weight` via Optuna reduced splits on noisy high-cardinality features (`City` dropped from 200 to 45 splits; `Zip_Code` from 118 to 30) and cut the train-test PR-AUC gap from `0.3488` to `0.0927`.
* **Decision Threshold Tuning:** Lowering the classification threshold from `0.50` to `0.36` improved **F1-Score from `0.59` to `0.64`**, identifying **72.2% of churning customers** (`270 / 374`) at **57.4% precision**.
* **Main Churn Drivers (SHAP & EDA):**
  * **Contract type:** Month-to-month contracts carry the highest attrition risk; 1-year and 2-year plans strongly retain customers.
  * **Tenure:** Customers in their first 1–6 months have the highest churn rate.
  * **Dependents:** Customers without dependents leave more frequently than those with families.
  * **Services & Billing:** Fiber optic users, higher monthly charges, and lack of *Online Security* or *Tech Support* correlate with higher churn.

## Next Steps
* Export the trained XGBoost model and categorical feature mappings.
* Build a REST API for inference using **FastAPI** and package the service with **Docker**.
