#!/usr/bin/env python3
"""Load saved pipelines and predict a sample loan application.

Run from the repository root:
    python src/predict.py
"""
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import LoanApprovalModel

SAMPLE_APPLICATION = {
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


def main():
    pipeline = LoanApprovalModel(models_dir=PROJECT_ROOT / "models")
    pipeline.load_models()
    results = pipeline.predict(SAMPLE_APPLICATION)

    print("Sample application:")
    print(json.dumps(SAMPLE_APPLICATION, indent=2))
    print("\nPrediction results:")
    for model_name, result in results.items():
        status = "APPROVED" if result["approved"] else "NOT APPROVED"
        print(
            f"{model_name:22s}: {status:14s} "
            f"(estimated probability: {result['probability']:.1%}, "
            f"confidence: {result['confidence']:.1%})"
        )

    print(
        "\nNote: This is an educational demonstration trained on synthetic data, "
        "not a real lending decision."
    )


if __name__ == "__main__":
    main()
