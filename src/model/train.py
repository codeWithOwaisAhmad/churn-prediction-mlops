"""
Model Training Module
=====================
Trains an XGBoost classifier with MLflow experiment tracking.
"""

import logging
from typing import Optional
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import pandas as pd
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict,
    model_save_path: Optional[str] = None
) -> XGBClassifier:
    """
    Train an XGBoost classifier.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        params: XGBoost hyperparameters.
        model_save_path: Optional path to save the trained model.

    Returns:
        Trained XGBClassifier.
    """
    logger.info("=" * 50)
    logger.info("Starting model training")
    logger.info("=" * 50)
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Parameters: {params}")

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    logger.info("Model training completed")

    if model_save_path:
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_save_path)
        logger.info(f"Model saved to {model_save_path}")

    return model


def train_with_mlflow(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict,
    config: dict,
    metrics: Optional[dict] = None,
    model_save_path: Optional[str] = None
) -> XGBClassifier:
    """
    Train an XGBoost classifier with MLflow experiment tracking.

    Logs parameters, metrics, model artifact, and feature names.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        params: XGBoost hyperparameters.
        config: MLflow configuration dict.
        metrics: Optional dict of metrics to log.
        model_save_path: Optional path to save the model.

    Returns:
        Trained XGBClassifier.
    """
    mlflow_config = config.get("mlflow", {})

    # Set tracking URI
    tracking_uri = mlflow_config.get("tracking_uri", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    # Set experiment
    experiment_name = mlflow_config.get("experiment_name", "churn-prediction")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="xgboost-training") as run:
        logger.info(f"MLflow Run ID: {run.info.run_id}")

        # Log parameters
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_training_samples", X_train.shape[0])
        mlflow.log_param("feature_names", list(X_train.columns))

        # Train model
        model = train_model(X_train, y_train, params, model_save_path)

        # Log metrics if provided
        if metrics:
            mlflow.log_metrics(metrics)

        # Log model artifact
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=mlflow_config.get("registered_model_name")
        )

        # Log feature importances
        feature_importance = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        logger.info("Feature importances:")
        for _, row in feature_importance.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        logger.info(f"MLflow experiment '{experiment_name}' logged successfully")

    return model
