import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import DataGenerator, LoanApprovalModel


def test_generator_is_reproducible_and_has_expected_schema():
    first = DataGenerator.generate(n_samples=32)
    second = DataGenerator.generate(n_samples=32)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 32
    assert "loan_approved" in first.columns
    assert set(first["loan_approved"].unique()).issubset({0, 1})


def test_generator_respects_sample_count():
    dataset = DataGenerator.generate(n_samples=7)
    assert dataset.shape == (7, 10)


def test_load_data_rejects_non_binary_targets(tmp_path):
    data = DataGenerator.generate(n_samples=20)
    data.loc[data.index[0], "loan_approved"] = 2
    path = tmp_path / "invalid-target.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="only binary labels 0 and 1"):
        LoanApprovalModel(models_dir=tmp_path / "models").load_data(path)


def test_load_data_rejects_single_class_targets(tmp_path):
    data = DataGenerator.generate(n_samples=20)
    data["loan_approved"] = 1
    path = tmp_path / "single-class.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="both loan_approved classes"):
        LoanApprovalModel(models_dir=tmp_path / "models").load_data(path)


def test_load_data_rejects_empty_target_dataset(tmp_path):
    data = DataGenerator.generate(n_samples=20)
    data["loan_approved"] = float("nan")
    path = tmp_path / "empty-target.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="no rows with a loan_approved target"):
        LoanApprovalModel(models_dir=tmp_path / "models").load_data(path)
