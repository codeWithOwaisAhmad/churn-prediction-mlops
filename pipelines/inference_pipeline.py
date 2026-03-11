"""
Inference Pipeline
==================
Loads saved model artifacts and performs predictions on new data.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Union

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.predict import load_model, load_scaler, predict, predict_batch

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


def run_inference_pipeline(
    input_data: Union[Dict, List[Dict]],
    config_path: str = None,
) -> Union[Dict, List[Dict]]:
    """
    Run the inference pipeline on new customer data.

    Args:
        input_data: Single customer dict or list of customer dicts.
            Each dict should contain: Age, Gender, Location,
            Subscription_Length_Months, Monthly_Bill, Total_Usage_GB.
        config_path: Path to config YAML.

    Returns:
        Prediction result(s) with churn probability and risk level.
    """
    config = load_config(config_path)

    model_path = str(PROJECT_ROOT / config["model"]["save_path"])
    scaler_path = str(PROJECT_ROOT / config["model"]["scaler_path"])

    model = load_model(model_path)
    scaler = load_scaler(scaler_path)

    if isinstance(input_data, list):
        return predict_batch(model, scaler, input_data)
    else:
        return predict(model, scaler, input_data)


if __name__ == "__main__":
    # Example usage
    sample_customer = {
        "Age": 35,
        "Gender": "Male",
        "Location": "Houston",
        "Subscription_Length_Months": 12,
        "Monthly_Bill": 65.50,
        "Total_Usage_GB": 250,
    }

    sample_batch = [
        sample_customer,
        {
            "Age": 55,
            "Gender": "Female",
            "Location": "New York",
            "Subscription_Length_Months": 3,
            "Monthly_Bill": 95.00,
            "Total_Usage_GB": 450,
        },
    ]

    print("\n🔮 Single Prediction:")
    result = run_inference_pipeline(sample_customer)
    print(f"   {result}")

    print("\n🔮 Batch Prediction:")
    results = run_inference_pipeline(sample_batch)
    for i, r in enumerate(results):
        print(f"   Customer {i + 1}: {r}")
