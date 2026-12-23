"""
End-to-end loan approval ML pipeline.

Preprocessing is fitted only on the training split through a single
scikit-learn Pipeline, preventing preprocessing leakage.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
NUMERIC_FEATURES = [
    "annual_income", "loan_amount", "credit_score", "employment_length",
    "debt_to_income", "previous_defaults", "interest_rate",
    "loan_to_income_ratio", "monthly_payment", "payment_to_income",
]
CATEGORICAL_FEATURES = ["home_ownership", "loan_purpose"]
INPUT_FEATURES = [
    "annual_income", "loan_amount", "credit_score", "employment_length",
    "debt_to_income", "home_ownership", "loan_purpose",
    "previous_defaults", "interest_rate",
]


class DataGenerator:
    """Create a reproducible synthetic dataset for demonstration/testing."""

    @staticmethod
    def generate(n_samples: int = 10240, save_path=None) -> pd.DataFrame:
        rng = np.random.default_rng(RANDOM_STATE)
        data = {
            "annual_income": rng.lognormal(11.1, 0.4, n_samples).astype(int),
            "loan_amount": rng.lognormal(9.5, 0.5, n_samples).astype(int),
            "credit_score": np.clip(rng.normal(692, 65, n_samples), 300, 850).astype(int),
            "employment_length": rng.choice(
                np.arange(31), size=n_samples,
                p=np.exp(-np.arange(31) / 8) / np.exp(-np.arange(31) / 8).sum(),
            ),
            "debt_to_income": np.clip(rng.beta(2, 5, n_samples) * 80, 0, 60).round(2),
            "home_ownership": rng.choice(
                ["rent", "mortgage", "own"], size=n_samples, p=[0.35, 0.50, 0.15]
            ),
            "loan_purpose": rng.choice(
                ["debt_consolidation", "home_improvement", "medical",
                 "education", "business", "other"],
                size=n_samples, p=[0.42, 0.18, 0.14, 0.12, 0.09, 0.05],
            ),
            "previous_defaults": rng.choice([0, 1, 2], size=n_samples, p=[0.75, 0.18, 0.07]),
            "interest_rate": np.clip(rng.normal(12.5, 4.2, n_samples), 3, 30).round(2),
        }
        df = pd.DataFrame(data)
        risk_score = (
            (df["credit_score"] - 600) / 500 * 35
            + (df["annual_income"] - 50000) / 100000 * 20
            - (df["loan_amount"] - 15000) / 50000 * 15
            - (df["debt_to_income"] - 20) / 60 * 20
            + (df["employment_length"] / 30) * 8
            + df["home_ownership"].map({"rent": 0, "mortgage": 3, "own": 5})
            - df["previous_defaults"] * 12
            + df["loan_purpose"].map({
                "debt_consolidation": 2, "home_improvement": 3, "medical": 1,
                "education": 2, "business": -2, "other": 0,
            })
        )
        risk_score += rng.normal(0, 5, n_samples)
        df["loan_approved"] = (risk_score > 5).astype(int)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_path, index=False)
        return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add derived financial ratios while retaining raw input columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        income = pd.to_numeric(frame["annual_income"], errors="coerce").clip(lower=1)
        amount = pd.to_numeric(frame["loan_amount"], errors="coerce").clip(lower=0)
        rate = pd.to_numeric(frame["interest_rate"], errors="coerce").clip(lower=0, upper=100)
        monthly_rate = rate / 1200
        months = 60
        factor = (1 + monthly_rate) ** months
        payment = np.where(
            monthly_rate > 0,
            amount * monthly_rate * factor / (factor - 1),
            amount / months,
        )
        frame["loan_to_income_ratio"] = amount / income
        frame["monthly_payment"] = payment
        frame["payment_to_income"] = payment / (income / 12)
        return frame


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_model_pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("feature_engineering", FeatureEngineer()),
        ("preprocessing", build_preprocessor()),
        ("classifier", estimator),
    ])


class LoanApprovalModel:
    """Train, evaluate, persist, and serve complete preprocessing/model pipelines."""

    def __init__(self, models_dir="models"):
        project_root = Path(__file__).resolve().parent.parent
        requested = Path(models_dir)
        self.models_dir = requested if requested.is_absolute() else project_root / requested
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_pipeline = None
        self.df = None

    def load_data(self, csv_path=None, n_samples=10240):
        if csv_path and Path(csv_path).exists():
            self.df = pd.read_csv(csv_path)
        else:
            self.df = DataGenerator.generate(n_samples=n_samples)
        missing = set(INPUT_FEATURES + ["loan_approved"]) - set(self.df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        self.df = self.df.dropna(subset=["loan_approved"]).copy()
        if self.df.empty:
            raise ValueError("Dataset contains no rows with a loan_approved target.")
        numeric_target = pd.to_numeric(self.df["loan_approved"], errors="coerce")
        if numeric_target.isna().any() or not numeric_target.isin([0, 1]).all():
            raise ValueError("loan_approved must contain only binary labels 0 and 1.")
        self.df["loan_approved"] = numeric_target.astype(int)
        if self.df["loan_approved"].nunique() != 2:
            raise ValueError("Dataset must contain both loan_approved classes (0 and 1).")
        print(f"Loaded {len(self.df):,} records | Approval rate: {self.df['loan_approved'].mean():.1%}")
        return self

    def preprocess(self, test_size=0.2):
        if self.df is None:
            raise RuntimeError("Call load_data() before preprocess().")
        X = self.df[INPUT_FEATURES].copy()
        y = self.df["loan_approved"].copy()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
        )
        print(f"Training rows: {len(self.X_train):,} | Test rows: {len(self.X_test):,}")
        print("Preprocessing will be fitted inside each model using training data only.")
        return self

    def train_all(self):
        candidates = {
            "random_forest": RandomForestClassifier(
                n_estimators=250, max_depth=15, min_samples_split=5,
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=150, max_depth=3, learning_rate=0.08,
                random_state=RANDOM_STATE,
            ),
            "logistic_regression": LogisticRegression(
                max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE,
            ),
        }
        for name, estimator in candidates.items():
            print(f"Training {name.replace('_', ' ').title()}...")
            pipeline = build_model_pipeline(estimator)
            pipeline.fit(self.X_train, self.y_train)
            self.models[name] = pipeline
        return self

    def evaluate(self):
        if not self.models:
            raise RuntimeError("Train the models before evaluation.")
        for name, pipeline in self.models.items():
            predictions = pipeline.predict(self.X_test)
            probabilities = pipeline.predict_proba(self.X_test)[:, 1]
            self.results[name] = {
                "accuracy": float(accuracy_score(self.y_test, predictions)),
                "precision": float(precision_score(self.y_test, predictions, zero_division=0)),
                "recall": float(recall_score(self.y_test, predictions, zero_division=0)),
                "f1": float(f1_score(self.y_test, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(self.y_test, probabilities)),
            }
        self.best_model_name = max(self.results, key=lambda name: self.results[name]["roc_auc"])
        self.best_pipeline = self.models[self.best_model_name]
        print("\nModel comparison (held-out test set):")
        for name, metrics in self.results.items():
            print(
                f"{name:22s} accuracy={metrics['accuracy']:.3f} "
                f"precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} "
                f"F1={metrics['f1']:.3f} AUC={metrics['roc_auc']:.3f}"
            )
        print(f"Selected model by ROC-AUC: {self.best_model_name}")
        return self

    def save_models(self):
        if not self.models or not self.results:
            raise RuntimeError("Train and evaluate before saving.")
        for name, pipeline in self.models.items():
            joblib.dump(pipeline, self.models_dir / f"{name}_pipeline.joblib")
        joblib.dump(self.best_pipeline, self.models_dir / "best_pipeline.joblib")
        summary = {
            "selection_metric": "roc_auc",
            "best_model": self.best_model_name,
            "models": self.results,
            "dataset": "synthetic" if self.df is not None else "unknown",
            "warning": "Demonstration model trained on synthetic data; not for real credit decisions.",
        }
        (self.models_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved complete pipelines and metrics to: {self.models_dir}")
        return self

    def load_models(self):
        self.models = {}
        for path in self.models_dir.glob("*_pipeline.joblib"):
            if path.name == "best_pipeline.joblib":
                continue
            name = path.name.removesuffix("_pipeline.joblib")
            self.models[name] = joblib.load(path)
        best_path = self.models_dir / "best_pipeline.joblib"
        if best_path.exists():
            self.best_pipeline = joblib.load(best_path)
        if not self.models:
            raise FileNotFoundError(
                f"No trained pipelines found in {self.models_dir}. Run python src/train.py first."
            )
        if self.best_pipeline is None:
            self.best_model_name = next(iter(self.models))
            self.best_pipeline = self.models[self.best_model_name]
        else:
            try:
                summary = json.loads((self.models_dir / "results.json").read_text(encoding="utf-8"))
                self.best_model_name = summary.get("best_model")
            except (OSError, json.JSONDecodeError):
                self.best_model_name = "best_pipeline"
        print(f"Loaded {len(self.models)} model pipelines.")
        return self

    def predict(self, input_dict):
        if not self.models and self.best_pipeline is None:
            raise RuntimeError("Load trained models before predicting.")
        missing = set(INPUT_FEATURES) - set(input_dict)
        if missing:
            raise ValueError(f"Application is missing fields: {sorted(missing)}")
        row = pd.DataFrame([{key: input_dict[key] for key in INPUT_FEATURES}])
        results = {}
        for name, pipeline in self.models.items():
            probability = float(pipeline.predict_proba(row)[0, 1])
            results[name] = {
                "approved": probability >= 0.5,
                "probability": round(probability, 4),
                "confidence": round(max(probability, 1 - probability), 4),
            }
        if self.best_pipeline is not None:
            probability = float(self.best_pipeline.predict_proba(row)[0, 1])
            results["selected_model"] = {
                "approved": probability >= 0.5,
                "probability": round(probability, 4),
                "confidence": round(max(probability, 1 - probability), 4),
                "model_name": self.best_model_name,
            }
        return results
