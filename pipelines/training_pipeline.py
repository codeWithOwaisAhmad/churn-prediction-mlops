"""
Training Pipeline
=================
Orchestrates the end-to-end model training workflow:
    Ingest → Preprocess → Train → Evaluate → Log to MLflow
"""

import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingest import load_data, validate_data
from src.data.preprocess import run_preprocessing_pipeline
from src.model.train import train_with_mlflow
from src.model.evaluate import evaluate_full

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_training_pipeline(config_path: str = None):
    """
    Execute the complete training pipeline.

    Steps:
        1. Load configuration
        2. Ingest raw data
        3. Validate data quality
        4. Preprocess (encode, scale, split)
        5. Train XGBoost model with MLflow tracking
        6. Evaluate on train & test sets
        7. Save model and scaler artifacts
    """
    logger.info("=" * 60)
    logger.info("  CHURN PREDICTION — TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Load config
    config = load_config(config_path)
    logger.info("Configuration loaded")

    # Ensure model directory exists
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Resolve data path relative to project root
    data_path = PROJECT_ROOT / config["data"]["raw_path"]

    # Also check if the data file is at the project root level
    if not data_path.exists():
        alt_path = PROJECT_ROOT / "customer_churn_large_dataset.xlsx"
        if alt_path.exists():
            data_path = alt_path
            logger.info(f"Using data file from project root: {data_path}")

    # Update model paths to be absolute
    config["model"]["save_path"] = str(model_dir / "model.pkl")
    config["model"]["scaler_path"] = str(model_dir / "scaler.pkl")

    # Step 2: Ingest data
    logger.info("\n📥 Step 1/5: Data Ingestion")
    df = load_data(str(data_path))

    # Step 3: Validate data
    logger.info("\n✅ Step 2/5: Data Validation")
    df = validate_data(df)

    # Step 4: Preprocess
    logger.info("\n⚙️  Step 3/5: Data Preprocessing")
    X_train, X_test, y_train, y_test, scaler = run_preprocessing_pipeline(df, config)

    # Step 5: Evaluate first to get metrics for MLflow logging
    # We need to train first, then evaluate
    logger.info("\n🤖 Step 4/5: Model Training")
    from src.model.train import train_model
    model = train_model(
        X_train, y_train,
        params=config["model"]["params"],
        model_save_path=config["model"]["save_path"]
    )

    # Step 6: Evaluate
    logger.info("\n📊 Step 5/5: Model Evaluation")
    metrics = evaluate_full(model, X_train, y_train, X_test, y_test)

    # Step 7: Log to MLflow
    logger.info("\n📝 Logging to MLflow...")
    import mlflow
    mlflow_config = config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_config.get("experiment_name", "churn-prediction"))

    with mlflow.start_run(run_name="training-pipeline"):
        mlflow.log_params(config["model"]["params"])
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_training_samples", X_train.shape[0])
        mlflow.log_param("n_test_samples", X_test.shape[0])
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=mlflow_config.get("registered_model_name")
        )

    logger.info("\n" + "=" * 60)
    logger.info("  ✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 60)
    logger.info(f"  Model saved to: {config['model']['save_path']}")
    logger.info(f"  Scaler saved to: {config['model']['scaler_path']}")
    logger.info(f"  Test Accuracy:  {metrics.get('test_accuracy', 'N/A'):.4f}")
    logger.info(f"  Test Recall:    {metrics.get('test_recall', 'N/A'):.4f}")
    logger.info(f"  Test F1 Score:  {metrics.get('test_f1_score', 'N/A'):.4f}")
    logger.info(f"  Test ROC-AUC:   {metrics.get('test_roc_auc', 'N/A'):.4f}")

    return model, metrics


if __name__ == "__main__":
    run_training_pipeline()
