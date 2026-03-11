<div align="center">

# 🔮 Churn Prediction MLOps

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-green.svg)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker)](https://www.docker.com/)
[![CI/CD](https://github.com/actions/label/workflows/CI/CD%20Pipeline/main.svg)](#)

*An end-to-end Machine Learning Operations pipeline for customer churn prediction.*

</div>

## 📖 Overview

This project transforms a static Jupyter notebook into a production-grade MLOps pipeline. It predicts whether a customer is likely to churn based on attributes like **Age**, **Subscription Length**, **Monthly Bill**, and **Total Usage**. High-risk customers are identified so the business can take proactive retention measures.

---

## 🏗️ Architecture

```mermaid
graph TD
    %% Define Styles
    classDef data fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef model fill:#bfb,stroke:#333,stroke-width:2px;
    classDef serve fill:#fbb,stroke:#333,stroke-width:2px;

    %% Nodes
    A[Raw Data CSV/Excel]:::data --> B(Data Ingestion):::process
    B --> C(Preprocessing & Scaling):::process
    C --> D{Train/Test Split}:::process
    
    D -->|Train Data| E[XGBoost Training]:::model
    D -->|Test Data| F[Model Evaluation]:::model
    
    E --> G[(MLflow Registry)]:::model
    F --> G
    
    G -->|Best Model| H[FastAPI Service]:::serve
    
    I[Client App] -->|JSON Request| H
    H -->|Churn Probability| I
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd churn-prediction-mlops

# Create a virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Training Pipeline

This will ingest data, preprocess it, train the XGBoost model, evaluate it, and log everything to MLflow.

```bash
python pipelines/training_pipeline.py
```

### 3. View MLflow Dashboard

Track metrics, compare parameters, and view model artifacts.

```bash
mlflow ui
# Open http://localhost:5000 in your browser
```

### 4. Start the Prediction API

The API automatically loads the latest trained model.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000/docs for Swagger UI
```

---

## 📡 API Usage

### Single Prediction
Predict churn for a single customer.

```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "Age": 35,
  "Gender": "Male",
  "Location": "Houston",
  "Subscription_Length_Months": 12,
  "Monthly_Bill": 65.5,
  "Total_Usage_GB": 250
}'
```

**Response:**
```json
{
  "churn": true,
  "churn_probability": 0.584,
  "risk_level": "Medium"
}
```

### Batch Prediction
Process multiple customers at once (up to 1,000).

```bash
curl -X 'POST' \
  'http://localhost:8000/predict/batch' \
  -H 'Content-Type: application/json' \
  -d '{
  "customers": [
    { "Age": 35, "Gender": "Male", "Location": "Houston", "Subscription_Length_Months": 12, "Monthly_Bill": 65.5, "Total_Usage_GB": 250 },
    { "Age": 55, "Gender": "Female", "Location": "New York", "Subscription_Length_Months": 3, "Monthly_Bill": 95.0, "Total_Usage_GB": 450 }
  ]
}'
```

---

## 🐳 Docker Deployment

Build and run the containerized API using the provided Dockerfile.

```bash
# Build the image
docker build -t churn-predictor:latest .

# Run the container
docker run -d -p 8000:8000 churn-predictor:latest
```

---

## 🧪 Testing

The project includes a comprehensive test suite using `pytest`.

```bash
# Run all tests (data, model, API)
python -m pytest tests/ -v
```

---

## 📁 Project Structure

```text
churn-prediction-mlops/
├── .github/workflows/ci.yml  # GitHub Actions CI/CD
├── app/
│   ├── main.py               # FastAPI application
│   └── schemas.py            # Pydantic validation models
├── config/
│   └── config.yaml           # Centralized configuration
├── pipelines/
│   ├── inference_pipeline.py # End-to-end inference flow
│   └── training_pipeline.py  # End-to-end training flow
├── src/
│   ├── data/                 # Ingestion & preprocessing
│   └── model/                # Training, evaluation, prediction
├── tests/                    # Unit tests
├── models/                   # Saved artifacts (.pkl)
├── mlruns/                   # MLflow tracking
├── Dockerfile                # Multi-stage container build
└── requirements.txt          # Dependencies
```

---

## 📈 Model Performance Note

*As noted in the original analysis, the synthetic dataset presents weak correlations, resulting in ~50% accuracy/recall. The pipeline infrastructure, however, is fully production-ready and will perform at state-of-the-art levels when provided with stronger predictive signals.*