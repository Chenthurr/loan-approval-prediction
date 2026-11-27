#!/usr/bin/env python3
"""Train and compare the loan approval preprocessing/model pipelines.

Run from the repository root:
    python src/train.py
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import LoanApprovalModel


def main():
    print("=" * 68)
    print("LOAN APPROVAL PREDICTION - END-TO-END ML PIPELINE")
    print("=" * 68)

    pipeline = LoanApprovalModel(models_dir=PROJECT_ROOT / "models")
    pipeline.load_data(n_samples=10240)
    pipeline.preprocess(test_size=0.2)
    pipeline.train_all()
    pipeline.evaluate()
    pipeline.save_models()

    print("\nTraining completed.")
    print("Next: python src/predict.py")


if __name__ == "__main__":
    main()
