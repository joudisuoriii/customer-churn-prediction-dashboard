# Customer Churn Prediction Dashboard

An interactive dashboard for predicting customer churn in banking. It estimates the churn risk of individual customers and explains each prediction with SHAP.

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/joudisuoriii/customer-churn-prediction-dashboard.git
cd customer-churn-prediction-dashboard
```

### 2. Set up the environment
Requirements: Python 3.12 and pip. Developed locally with Python 3.12.2; a fresh installation has not been re-tested here.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Provide the dataset
Download the **Bank Customer Churn Prediction** dataset from Kaggle and place the file `Churn_Modelling.csv` at `data/Churn_Modelling.csv`. The CSV file is not stored in the repository. More details: `data/README.md`.

### 4. Create the model and start the dashboard
Run the commands from the repository root:

```bash
python save_final_model.py
streamlit run prototype/app.py
```

The first script creates `prototype/model/` if needed and saves the required model files there. If the dataset or the generated model files are missing, the dashboard cannot start.

## How the Dashboard Works

1. Enter a bank customer's data, for example age, credit score, balance, number of products and activity status.
2. Click **"Calculate churn risk"**.
3. The dashboard shows the predicted churn probability, a risk category and a local SHAP explanation for that customer.

Risk categories in the prototype:
- **Low:** below 30%
- **Medium:** 30% to below 60%
- **High:** 60% and above

The application supports decision-making. It does not trigger any automatic retention actions (human-in-the-loop).

## Dataset

The public Kaggle dataset "Bank Customer Churn Prediction" by Murilo Zangari is used. It contains 10,000 records:

- 7,963 customers who stayed (79.63%)
- 2,037 customers who churned (20.37%)

Source: Kaggle – Bank Customer Churn Prediction

## Models and Results

The project covers the following steps:

1. Exploratory data analysis (EDA) and preprocessing
2. Stratified train-test split: 70% training, 30% test
3. SMOTE applied to the training data only
4. Training and comparison of logistic regression, Random Forest and XGBoost
5. Model evaluation and integration of the SHAP analysis into the dashboard

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7257 | 0.4013 | 0.7054 | 0.5116 | 0.7912 |
| Random Forest | 0.8510 | 0.6507 | 0.5794 | 0.6130 | 0.8628 |
| XGBoost | 0.8610 | 0.6830 | 0.5925 | 0.6345 | 0.8807 |

XGBoost achieves the highest accuracy, precision, F1-score and ROC-AUC and was selected for the prototype. Logistic regression has the highest recall, but a clearly lower precision and F1-score.

## SHAP Explanations

SHAP (SHapley Additive exPlanations) makes the model's predictions easier to understand:

- **Global:** Which features matter most across all customers?
- **Local:** Which features drive the prediction for one individual customer?

Global results are stored in `shap_results/`. The local SHAP explanation is shown in the dashboard.

## Installation and Execution

All commands in this section are run from the repository root. After setting up the environment and placing the dataset, the analysis and evaluation scripts can be run in this order:

```bash
python churn_analysis.py
python ml_comparison.py
python save_final_model.py
python evaluate_model.py
python shap_analysis.py
```

`save_final_model.py` reads `data/Churn_Modelling.csv` and creates `prototype/model/` if needed. `evaluate_model.py` and `shap_analysis.py` require the model files created by `save_final_model.py`.

To start the dashboard:

```bash
streamlit run prototype/app.py
```

The dashboard uses these files in `prototype/model/`:
- `final_xgboost.pkl`
- `final_transformer.pkl`
- `final_feature_names.pkl`

## What Do the Scripts Do?

| Script | Purpose | Output |
|---|---|---|
| `churn_analysis.py` | Exploratory data analysis | Charts in `eda_results/`, e.g. `01_churn_verteilung.png` to `05_kontostand_vs_churn.png` |
| `ml_comparison.py` | Train and compare models | `ml_results/modell_vergleich.csv` and confusion matrices in `ml_results/` |
| `save_final_model.py` | Save the final XGBoost model and preprocessing | `prototype/model/final_xgboost.pkl`, `final_transformer.pkl`, `final_feature_names.pkl` |
| `evaluate_model.py` | Evaluate the final model | `prototype/confusion_matrix.png`, `prototype/roc_curve.png` |
| `shap_analysis.py` | Global and local SHAP analysis | Charts and values in `shap_results/`, including `shap_summary.png`, `shap_feature_importance.png` and `shap_werte_testdatensatz.csv` |

## Project Structure

```
.
├── churn_analysis.py
├── ml_comparison.py
├── save_final_model.py
├── evaluate_model.py
├── shap_analysis.py
├── requirements.txt
├── data/
│   └── README.md                 # Instructions for the local dataset
├── eda_results/                  # Exploratory data analysis results
├── ml_results/                   # Model comparison results
├── shap_results/                 # SHAP charts and values
└── prototype/
    ├── app.py                    # Streamlit dashboard
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── model/                    # Locally generated model files
```

The data file `data/Churn_Modelling.csv` and the generated `.pkl` files are not versioned in the repository.

## Status

The technical prototype covers data analysis, model comparison, XGBoost training, evaluation, SHAP analysis and the Streamlit dashboard. It was developed as part of a bachelor thesis.
