"""
Prediction Module
=================
Loads a saved model and scaler to run inference on new data.
"""

import logging
from typing import Dict, List, Optional, Union
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


# Feature configuration — matches the training pipeline
FEATURE_ORDER = ["Monthly_Bill", "Total_Usage_GB", "Age", "Subscription_Length_Months"]
SCALING_COLUMNS = ["Age", "Subscription_Length_Months", "Monthly_Bill", "Total_Usage_GB"]

# Valid categories for input validation
VALID_GENDERS = ["Male", "Female"]
VALID_LOCATIONS = ["Houston", "Los Angeles", "Miami", "Chicago", "New York"]


def load_model(model_path: str) -> XGBClassifier:
    """Load a trained model from disk."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
    return model


def load_scaler(scaler_path: str) -> MinMaxScaler:
    """Load a fitted scaler from disk."""
    if not Path(scaler_path).exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    scaler = joblib.load(scaler_path)
    logger.info(f"Scaler loaded from {scaler_path}")
    return scaler


def preprocess_input(
    data: Dict[str, Union[str, int, float]],
    scaler: MinMaxScaler
) -> pd.DataFrame:
    """
    Preprocess a single customer input for prediction.

    Applies the same transformations as the training pipeline:
    - Selects the 4 important features (Gender/Location not used by final model)
    - Scales numerical features using the saved scaler

    Args:
        data: Dictionary with customer attributes.
        scaler: Fitted MinMaxScaler.

    Returns:
        Preprocessed DataFrame ready for prediction.
    """
    # Extract the 4 features the model uses
    row = {
        "Monthly_Bill": float(data["Monthly_Bill"]),
        "Total_Usage_GB": float(data["Total_Usage_GB"]),
        "Age": float(data["Age"]),
        "Subscription_Length_Months": float(data["Subscription_Length_Months"]),
    }

    df = pd.DataFrame([row])[FEATURE_ORDER]

    # Scale using saved scaler
    cols_to_scale = [c for c in SCALING_COLUMNS if c in df.columns]
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df


def predict(
    model: XGBClassifier,
    scaler: MinMaxScaler,
    data: Dict[str, Union[str, int, float]]
) -> Dict:
    """
    Make a churn prediction for a single customer.

    Args:
        model: Trained XGBClassifier.
        scaler: Fitted MinMaxScaler.
        data: Customer data dictionary.

    Returns:
        Dictionary with prediction, probability, and risk level.
    """
    X = preprocess_input(data, scaler)
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    # Determine risk level
    if probability < 0.3:
        risk_level = "Low"
    elif probability < 0.6:
        risk_level = "Medium"
    else:
        risk_level = "High"

    result = {
        "churn": bool(prediction),
        "churn_probability": round(probability, 4),
        "risk_level": risk_level,
    }

    logger.info(f"Prediction: {result}")
    return result


def predict_batch(
    model: XGBClassifier,
    scaler: MinMaxScaler,
    data_list: List[Dict]
) -> List[Dict]:
    """
    Make churn predictions for multiple customers.

    Args:
        model: Trained XGBClassifier.
        scaler: Fitted MinMaxScaler.
        data_list: List of customer data dictionaries.

    Returns:
        List of prediction results.
    """
    results = [predict(model, scaler, data) for data in data_list]
    logger.info(f"Batch prediction completed for {len(results)} customers")
    return results
