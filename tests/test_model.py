"""
Model Pipeline Tests
====================
Tests for model training, evaluation, and prediction modules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.train import train_model
from src.model.evaluate import evaluate_model, evaluate_full, get_confusion_matrix
from src.model.predict import preprocess_input, predict


# -------- Fixtures --------

@pytest.fixture
def training_data():
    """Create small training dataset."""
    np.random.seed(42)
    n = 200
    X_train = pd.DataFrame({
        "Monthly_Bill": np.random.uniform(30, 100, n),
        "Total_Usage_GB": np.random.randint(50, 500, n),
        "Age": np.random.randint(18, 70, n),
        "Subscription_Length_Months": np.random.randint(1, 24, n),
    })
    y_train = pd.Series(np.random.choice([0, 1], n), name="Churn")
    return X_train, y_train


@pytest.fixture
def test_data():
    """Create small test dataset."""
    np.random.seed(123)
    n = 50
    X_test = pd.DataFrame({
        "Monthly_Bill": np.random.uniform(30, 100, n),
        "Total_Usage_GB": np.random.randint(50, 500, n),
        "Age": np.random.randint(18, 70, n),
        "Subscription_Length_Months": np.random.randint(1, 24, n),
    })
    y_test = pd.Series(np.random.choice([0, 1], n), name="Churn")
    return X_test, y_test


@pytest.fixture
def trained_model(training_data):
    """Train a model for testing."""
    X_train, y_train = training_data
    params = {"objective": "binary:logistic", "random_state": 42, "n_estimators": 10}
    return train_model(X_train, y_train, params)


# -------- Training Tests --------

class TestModelTraining:
    def test_train_model_returns_model(self, training_data):
        """Should return a trained XGBClassifier."""
        X_train, y_train = training_data
        params = {"objective": "binary:logistic", "random_state": 42, "n_estimators": 10}
        model = train_model(X_train, y_train, params)
        assert model is not None
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_train_model_makes_predictions(self, training_data):
        """Should produce binary predictions."""
        X_train, y_train = training_data
        params = {"objective": "binary:logistic", "random_state": 42, "n_estimators": 10}
        model = train_model(X_train, y_train, params)
        preds = model.predict(X_train)
        assert set(preds).issubset({0, 1})

    def test_train_model_save(self, training_data, tmp_path):
        """Should save model to disk."""
        X_train, y_train = training_data
        params = {"objective": "binary:logistic", "random_state": 42, "n_estimators": 10}
        save_path = str(tmp_path / "model.pkl")
        train_model(X_train, y_train, params, model_save_path=save_path)
        assert Path(save_path).exists()


# -------- Evaluation Tests --------

class TestModelEvaluation:
    def test_evaluate_returns_metrics(self, trained_model, test_data):
        """Should return dict with all expected metric keys."""
        X_test, y_test = test_data
        metrics = evaluate_model(trained_model, X_test, y_test, "test")

        assert "test_accuracy" in metrics
        assert "test_precision" in metrics
        assert "test_recall" in metrics
        assert "test_f1_score" in metrics
        assert "test_roc_auc" in metrics

    def test_metrics_in_valid_range(self, trained_model, test_data):
        """All metrics should be between 0 and 1."""
        X_test, y_test = test_data
        metrics = evaluate_model(trained_model, X_test, y_test, "test")

        for name, value in metrics.items():
            assert 0.0 <= value <= 1.0, f"{name} = {value} is out of range"

    def test_confusion_matrix_shape(self, trained_model, test_data):
        """Confusion matrix should be 2x2."""
        X_test, y_test = test_data
        cm = get_confusion_matrix(trained_model, X_test, y_test)
        assert cm.shape == (2, 2)

    def test_full_evaluation(self, trained_model, training_data, test_data):
        """Full evaluation should return train + test metrics."""
        X_train, y_train = training_data
        X_test, y_test = test_data
        metrics = evaluate_full(trained_model, X_train, y_train, X_test, y_test)

        assert "train_accuracy" in metrics
        assert "test_accuracy" in metrics


# -------- Prediction Tests --------

class TestPrediction:
    def test_predict_returns_expected_keys(self, trained_model):
        """Prediction should return churn, probability, and risk level."""
        from sklearn.preprocessing import MinMaxScaler

        # Create and fit a scaler
        scaler = MinMaxScaler()
        dummy_data = pd.DataFrame({
            "Age": [18, 70],
            "Subscription_Length_Months": [1, 24],
            "Monthly_Bill": [30, 100],
            "Total_Usage_GB": [50, 500],
        })
        scaler.fit(dummy_data)

        input_data = {
            "Age": 35,
            "Gender": "Male",
            "Location": "Houston",
            "Subscription_Length_Months": 12,
            "Monthly_Bill": 65.50,
            "Total_Usage_GB": 250,
        }

        result = predict(trained_model, scaler, input_data)

        assert "churn" in result
        assert "churn_probability" in result
        assert "risk_level" in result
        assert isinstance(result["churn"], bool)
        assert 0.0 <= result["churn_probability"] <= 1.0
        assert result["risk_level"] in ["Low", "Medium", "High"]
