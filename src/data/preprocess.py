"""
Data Preprocessing Module
=========================
Handles feature engineering, encoding, scaling, and train/test splitting.
"""

import logging
from typing import Tuple, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Drop irrelevant columns from the DataFrame.

    Args:
        df: Input DataFrame.
        columns: List of column names to drop.

    Returns:
        DataFrame with specified columns removed.
    """
    existing_cols = [c for c in columns if c in df.columns]
    if existing_cols:
        df = df.drop(columns=existing_cols, axis=1)
        logger.info(f"Dropped columns: {existing_cols}")
    return df


def encode_features(df: pd.DataFrame, categorical_columns: List[str]) -> pd.DataFrame:
    """
    One-hot encode categorical features.

    Uses drop_first=True to avoid multicollinearity.

    Args:
        df: Input DataFrame.
        categorical_columns: List of categorical column names to encode.

    Returns:
        DataFrame with encoded features.
    """
    existing_cats = [c for c in categorical_columns if c in df.columns]
    if existing_cats:
        df = pd.get_dummies(df, columns=existing_cats, drop_first=True)
        logger.info(f"One-hot encoded columns: {existing_cats}")
    return df


def select_features(
    df: pd.DataFrame,
    feature_list: List[str],
    target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Select specific features and separate target variable.

    Args:
        df: Input DataFrame with all features.
        feature_list: List of feature column names to keep.
        target_column: Name of the target column.

    Returns:
        Tuple of (X, y) where X contains selected features.
    """
    X = df[feature_list].copy()
    y = df[target_column].copy()
    logger.info(f"Selected {len(feature_list)} features: {feature_list}")
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of data for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        f"Split data: train={len(X_train)} samples, test={len(X_test)} samples "
        f"(test_size={test_size})"
    )
    return X_train, X_test, y_train, y_test


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    columns: List[str],
    scaler_path: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Scale numerical features using MinMaxScaler.

    Fits on training data only and transforms both train and test sets.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.
        columns: Columns to scale.
        scaler_path: Optional path to save the fitted scaler.

    Returns:
        Tuple of (scaled_X_train, scaled_X_test, fitted_scaler).
    """
    scaler = MinMaxScaler()

    cols_to_scale = [c for c in columns if c in X_train.columns]
    if cols_to_scale:
        X_train = X_train.copy()
        X_test = X_test.copy()
        X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
        X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
        logger.info(f"Scaled columns: {cols_to_scale}")

    if scaler_path:
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")

    return X_train, X_test, scaler


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, MinMaxScaler]:
    """
    Run the full preprocessing pipeline.

    Steps:
        1. Drop irrelevant columns (CustomerID, Name)
        2. One-hot encode categorical features (Gender, Location)
        3. Select important features
        4. Split into train/test
        5. Scale numerical features

    Args:
        df: Raw DataFrame.
        config: Configuration dictionary with data/split/model keys.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler).
    """
    logger.info("=" * 50)
    logger.info("Starting preprocessing pipeline")
    logger.info("=" * 50)

    # Step 1: Drop columns
    df = drop_columns(df, config["data"]["drop_columns"])

    # Step 2: Encode categorical features
    df = encode_features(df, config["data"]["categorical_columns"])

    # Step 3: Split features and target
    # After encoding we need the selected features that exist
    available_features = [f for f in config["data"]["selected_features"] if f in df.columns]
    X, y = select_features(df, available_features, config["data"]["target_column"])

    # Step 4: Train/test split
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"]
    )

    # Step 5: Scale features
    X_train, X_test, scaler = scale_features(
        X_train, X_test,
        columns=config["data"]["scaling_columns"],
        scaler_path=config["model"].get("scaler_path")
    )

    logger.info("Preprocessing pipeline completed")
    logger.info(f"  X_train shape: {X_train.shape}")
    logger.info(f"  X_test shape:  {X_test.shape}")
    logger.info(f"  y_train distribution: {dict(y_train.value_counts())}")

    return X_train, X_test, y_train, y_test, scaler
