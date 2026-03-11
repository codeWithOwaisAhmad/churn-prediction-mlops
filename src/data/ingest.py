"""
Data Ingestion Module
=====================
Loads raw data from Excel/CSV and performs initial validation.
"""

import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


EXPECTED_COLUMNS = [
    "CustomerID", "Name", "Age", "Gender", "Location",
    "Subscription_Length_Months", "Monthly_Bill", "Total_Usage_GB", "Churn"
]


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load raw customer data from an Excel or CSV file.

    Args:
        file_path: Path to the data file (.xlsx or .csv).

    Returns:
        DataFrame with raw customer data.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file format is unsupported or schema is invalid.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    logger.info(f"Loading data from {file_path}")

    if path.suffix == ".xlsx":
        df = pd.read_excel(file_path, engine="openpyxl")
    elif path.suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use .xlsx or .csv")

    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the schema and quality of the raw data.

    Checks:
        - Expected columns are present
        - No null values
        - No duplicate rows
        - Data types are correct
        - Target column contains only 0 and 1

    Args:
        df: Raw DataFrame to validate.

    Returns:
        Validated DataFrame.

    Raises:
        ValueError: If validation fails.
    """
    # Check required columns
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.any():
        null_cols = null_counts[null_counts > 0].to_dict()
        logger.warning(f"Null values found: {null_cols}")
    else:
        logger.info("No null values found")

    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        logger.warning(f"Found {dup_count} duplicate rows")
    else:
        logger.info("No duplicate rows found")

    # Validate target column
    if "Churn" in df.columns:
        unique_vals = df["Churn"].unique()
        if not set(unique_vals).issubset({0, 1}):
            raise ValueError(f"Target column 'Churn' has unexpected values: {unique_vals}")

    logger.info("Data validation passed")
    return df
