"""
Model Evaluation Module
=======================
Computes classification metrics and generates evaluation artifacts.
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def evaluate_model(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "test"
) -> Dict[str, float]:
    """
    Evaluate model performance on a given dataset.

    Args:
        model: Trained XGBClassifier.
        X: Feature matrix.
        y: True labels.
        dataset_name: Name for logging (e.g., 'train', 'test').

    Returns:
        Dictionary of evaluation metrics.
    """
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        f"{dataset_name}_accuracy": accuracy_score(y, y_pred),
        f"{dataset_name}_precision": precision_score(y, y_pred, average="macro"),
        f"{dataset_name}_recall": recall_score(y, y_pred, average="macro"),
        f"{dataset_name}_f1_score": f1_score(y, y_pred, average="macro"),
        f"{dataset_name}_roc_auc": roc_auc_score(y, y_prob),
    }

    logger.info(f"\n{'=' * 50}")
    logger.info(f"  {dataset_name.upper()} SET METRICS")
    logger.info(f"{'=' * 50}")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value:.4f}")

    return metrics


def get_classification_report(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
) -> str:
    """
    Generate a full classification report.

    Args:
        model: Trained XGBClassifier.
        X: Feature matrix.
        y: True labels.

    Returns:
        Classification report string.
    """
    y_pred = model.predict(X)
    report = classification_report(
        y, y_pred,
        target_names=["Not Churned", "Churned"]
    )
    logger.info(f"\nClassification Report:\n{report}")
    return report


def get_confusion_matrix(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
) -> np.ndarray:
    """
    Compute the confusion matrix.

    Args:
        model: Trained XGBClassifier.
        X: Feature matrix.
        y: True labels.

    Returns:
        Confusion matrix as numpy array.
    """
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)

    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  TN={cm[0][0]}  FP={cm[0][1]}")
    logger.info(f"  FN={cm[1][0]}  TP={cm[1][1]}")

    return cm


def evaluate_full(
    model: XGBClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Run full evaluation on both train and test sets.

    Returns combined metrics dict suitable for MLflow logging.

    Args:
        model: Trained XGBClassifier.
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Combined dictionary of all metrics.
    """
    logger.info("\n" + "=" * 60)
    logger.info("  FULL MODEL EVALUATION")
    logger.info("=" * 60)

    # Train metrics
    train_metrics = evaluate_model(model, X_train, y_train, "train")

    # Test metrics
    test_metrics = evaluate_model(model, X_test, y_test, "test")

    # Classification report (test set)
    get_classification_report(model, X_test, y_test)

    # Confusion matrix (test set)
    get_confusion_matrix(model, X_test, y_test)

    # Combine all metrics
    all_metrics = {**train_metrics, **test_metrics}

    return all_metrics
