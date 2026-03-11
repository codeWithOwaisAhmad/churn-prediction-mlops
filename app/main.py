"""
FastAPI Prediction Service
==========================
REST API for real-time customer churn prediction.

Endpoints:
    POST /predict         — Single customer prediction
    POST /predict/batch   — Batch predictions (up to 1000)
    GET  /health          — Health check
    GET  /model/info      — Model metadata
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.schemas import (
    CustomerData,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)
from src.model.predict import load_model, load_scaler, predict, predict_batch

logger = logging.getLogger(__name__)

# Global model state
model = None
scaler = None
config = None


def load_config():
    """Load configuration."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and scaler on startup."""
    global model, scaler, config

    config = load_config()

    model_path = PROJECT_ROOT / config["model"]["save_path"]
    scaler_path = PROJECT_ROOT / config["model"]["scaler_path"]

    try:
        model = load_model(str(model_path))
        scaler = load_scaler(str(scaler_path))
        logger.info("✅ Model and scaler loaded successfully")
    except FileNotFoundError as e:
        logger.warning(f"⚠️  {e}. Run the training pipeline first.")

    yield

    logger.info("Shutting down API server")


# Create FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "🔮 Predict customer churn using an XGBoost model trained on "
        "100K customer records. Features: Age, Subscription Length, "
        "Monthly Bill, and Total Usage."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API and model health status."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        version="1.0.0",
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get model metadata and feature information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfoResponse(
        model_name="XGBClassifier",
        version="1.0.0",
        features=[
            "Monthly_Bill",
            "Total_Usage_GB",
            "Age",
            "Subscription_Length_Months",
        ],
        n_features=4,
        description=(
            "XGBoost binary classifier for customer churn prediction. "
            "Trained on 100K customer records with MinMax-scaled features."
        ),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_single(customer: CustomerData):
    """
    Predict churn for a single customer.

    Returns the churn prediction, probability, and risk level.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    try:
        result = predict(model, scaler, customer.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
async def predict_batch_endpoint(request: BatchPredictionRequest):
    """
    Predict churn for multiple customers (max 1000).

    Returns predictions with probabilities and risk levels for each customer.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    try:
        data_list = [c.model_dump() for c in request.customers]
        results = predict_batch(model, scaler, data_list)
        predictions = [PredictionResponse(**r) for r in results]
        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
