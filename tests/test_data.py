"""
Data Pipeline Tests
===================
Tests for data ingestion and preprocessing modules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingest import load_data, validate_data
from src.data.preprocess import (
    drop_columns,
    encode_features,
    scale_features,
    select_features,
    split_data,
)


# -------- Fixtures --------

@pytest.fixture
def sample_raw_df():
    """Create a sample raw DataFrame matching the expected schema."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "CustomerID": range(1, n + 1),
        "Name": [f"Customer_{i}" for i in range(n)],
        "Age": np.random.randint(18, 70, n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "Location": np.random.choice(
            ["Houston", "Los Angeles", "Miami", "Chicago", "New York"], n
        ),
        "Subscription_Length_Months": np.random.randint(1, 24, n),
        "Monthly_Bill": np.random.uniform(30, 100, n).round(2),
        "Total_Usage_GB": np.random.randint(50, 500, n),
        "Churn": np.random.choice([0, 1], n),
    })


@pytest.fixture
def sample_clean_df(sample_raw_df):
    """Create a cleaned DataFrame (no ID/Name columns)."""
    return sample_raw_df.drop(columns=["CustomerID", "Name"])


# -------- Data Ingestion Tests --------

class TestDataIngestion:
    def test_load_nonexistent_file(self):
        """Should raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent_file.xlsx")

    def test_load_unsupported_format(self, tmp_path):
        """Should raise ValueError for unsupported formats."""
        bad_file = tmp_path / "data.json"
        bad_file.write_text("{}")
        with pytest.raises(ValueError, match="Unsupported file format"):
            load_data(str(bad_file))

    def test_validate_data_success(self, sample_raw_df):
        """Should pass validation on correct data."""
        result = validate_data(sample_raw_df)
        assert len(result) == len(sample_raw_df)

    def test_validate_data_missing_columns(self, sample_raw_df):
        """Should raise ValueError when required columns are missing."""
        df = sample_raw_df.drop(columns=["Churn"])
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_data(df)

    def test_validate_data_invalid_target(self, sample_raw_df):
        """Should raise ValueError when target has unexpected values."""
        sample_raw_df.loc[0, "Churn"] = 5
        with pytest.raises(ValueError, match="unexpected values"):
            validate_data(sample_raw_df)


# -------- Preprocessing Tests --------

class TestPreprocessing:
    def test_drop_columns(self, sample_raw_df):
        """Should remove specified columns."""
        result = drop_columns(sample_raw_df, ["CustomerID", "Name"])
        assert "CustomerID" not in result.columns
        assert "Name" not in result.columns
        assert "Age" in result.columns

    def test_drop_nonexistent_column(self, sample_raw_df):
        """Should handle missing column names gracefully."""
        result = drop_columns(sample_raw_df, ["NonExistent"])
        assert len(result.columns) == len(sample_raw_df.columns)

    def test_encode_features(self, sample_clean_df):
        """Should one-hot encode categorical columns."""
        result = encode_features(sample_clean_df, ["Gender", "Location"])
        assert "Gender" not in result.columns
        assert "Location" not in result.columns
        # With drop_first=True: Gender_Male, Location_* (4 of 5)
        assert "Gender_Male" in result.columns

    def test_select_features(self, sample_clean_df):
        """Should select correct features and target."""
        features = ["Age", "Monthly_Bill", "Total_Usage_GB", "Subscription_Length_Months"]
        X, y = select_features(sample_clean_df, features, "Churn")
        assert list(X.columns) == features
        assert len(y) == len(sample_clean_df)

    def test_split_data(self, sample_clean_df):
        """Should split data with correct ratios."""
        features = ["Age", "Monthly_Bill"]
        X = sample_clean_df[features]
        y = sample_clean_df["Churn"]

        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)

        assert len(X_train) == 70
        assert len(X_test) == 30
        assert len(y_train) == 70
        assert len(y_test) == 30

    def test_scale_features(self, sample_clean_df):
        """Should scale features to [0, 1] range."""
        features = ["Age", "Monthly_Bill", "Total_Usage_GB", "Subscription_Length_Months"]
        X = sample_clean_df[features]
        X_train, X_test, _, _ = split_data(X, sample_clean_df["Churn"])

        X_train_scaled, X_test_scaled, scaler = scale_features(
            X_train, X_test, features
        )

        # Training data should be in [0, 1]
        assert X_train_scaled[features].min().min() >= -0.01  # small tolerance
        assert X_train_scaled[features].max().max() <= 1.01
