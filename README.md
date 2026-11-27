# Loan Approval Prediction System

An educational end-to-end machine-learning project demonstrating a reusable scikit-learn preprocessing and classification pipeline, model comparison, evaluation, persistence, and inference.

> **Important:** The included dataset is synthetic. The model is for learning and demonstration only. It must not be used to approve, reject, price, or otherwise make real credit decisions.

## Pipeline architecture

```text
Loan application data
        |
        v
Train/test split (80/20, stratified)
        |
        +------------------------------+
        |                              |
        v                              v
Training data                    Held-out test data
        |                              |
        v                              |
Feature engineering                  |
        |                              |
        v                              |
ColumnTransformer                    |
  - Numeric: median imputation        |
    + standard scaling                |
  - Categorical: mode imputation      |
    + one-hot encoding                 |
        |                              |
        v                              |
Classifier                            |
  - Random Forest                     |
  - Gradient Boosting                 |
  - Logistic Regression               |
        |                              |
        +----------> Evaluation <------+
                     Accuracy, precision,
                     recall, F1, ROC-AUC
                          |
                          v
                Select by ROC-AUC
                          |
                          v
             Save complete pipeline with joblib
                          |
                          v
               Reuse for new applications
```

Preprocessing is part of each scikit-learn `Pipeline`. It is fitted only on the training data, preventing test-set information from leaking into preprocessing.

## Project structure

```text
loan-approval-prediction/
├── src/
│   ├── model.py          # Dataset generator, feature engineering and ML pipelines
│   ├── train.py          # Train, compare, evaluate and save pipelines
│   └── predict.py        # Load saved pipelines and predict
├── models/               # Created after training; saved model artifacts
├── web/                  # Existing static GitHub Pages frontend
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.9+
- NumPy
- Pandas
- Scikit-learn
- Joblib

TensorFlow is not required for this scikit-learn pipeline.

## Run locally (Windows)

Open Command Prompt in the repository root:

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

Training generates 10,240 synthetic examples by default, splits them into training and test sets, trains three complete pipelines, compares their held-out metrics, and saves the artifacts under `models/`.

## Saved artifacts

After training, the `models/` directory contains:

- `random_forest_pipeline.joblib`
- `gradient_boosting_pipeline.joblib`
- `logistic_regression_pipeline.joblib`
- `best_pipeline.joblib`
- `results.json`

Each Joblib artifact includes feature engineering, imputers, encoders, scaling, and the fitted estimator. Use only trusted model files when loading Joblib artifacts.

## Input features

| Feature | Description |
|---|---|
| `annual_income` | Applicant's annual income |
| `loan_amount` | Requested loan amount |
| `credit_score` | Credit score (300-850 in generated data) |
| `employment_length` | Employment duration in years |
| `debt_to_income` | Debt-to-income percentage |
| `home_ownership` | `rent`, `mortgage`, or `own` |
| `loan_purpose` | Loan purpose category |
| `previous_defaults` | Number of previous defaults |
| `interest_rate` | Assumed annual interest rate |

Derived features include loan-to-income ratio, estimated monthly payment, and payment-to-income ratio.

## Use the trained model in Python

```python
from src.model import LoanApprovalModel

model = LoanApprovalModel(models_dir="models")
model.load_models()

application = {
    "annual_income": 75000,
    "loan_amount": 20000,
    "credit_score": 720,
    "employment_length": 5,
    "debt_to_income": 25.0,
    "home_ownership": "mortgage",
    "loan_purpose": "debt_consolidation",
    "previous_defaults": 0,
    "interest_rate": 10.5,
}

predictions = model.predict(application)
print(predictions["selected_model"])
```

## GitHub Pages frontend

The existing `web/` frontend remains a static site. GitHub Pages can serve HTML, CSS, and JavaScript, but it cannot run Python or load these Joblib model files. Connecting the page to live predictions requires deploying a Python API separately and configuring the frontend to call that API.

## Limitations

- The generated labels are produced by a simulated rule, not real historical lending outcomes.
- A high test score on synthetic data does not demonstrate real-world creditworthiness or fairness.
- The probability output is a model score and is not necessarily calibrated.
- Real deployment would require representative, lawfully obtained data, validation, bias/fairness assessment, calibration, security, monitoring, and human governance.
