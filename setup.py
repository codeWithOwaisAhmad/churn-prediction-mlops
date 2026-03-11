from setuptools import setup, find_packages

setup(
    name="churn-prediction-mlops",
    version="1.0.0",
    description="End-to-End MLOps Pipeline for Customer Churn Prediction",
    author="Owais",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "openpyxl>=3.1.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "mlflow>=2.9.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.5.0",
        "pyyaml>=6.0",
        "joblib>=1.3.0",
    ],
)
