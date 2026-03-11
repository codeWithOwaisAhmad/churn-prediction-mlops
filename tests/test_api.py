"""
API Endpoint Tests
==================
Tests for the FastAPI prediction service.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


# -------- Health Check Tests --------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        """Health endpoint should always return 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        """Health response should have correct fields."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
        assert data["status"] == "healthy"


# -------- Prediction Endpoint Tests --------

class TestPredictEndpoint:
    def test_predict_validation_error(self, client):
        """Should return 422 for invalid input."""
        invalid_data = {
            "Age": -5,  # Invalid: negative age
            "Gender": "Unknown",  # Invalid gender
            "Location": "Mars",  # Invalid location
            "Subscription_Length_Months": 12,
            "Monthly_Bill": 65.50,
            "Total_Usage_GB": 250,
        }
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422

    def test_predict_missing_fields(self, client):
        """Should return 422 when required fields are missing."""
        incomplete_data = {"Age": 35, "Gender": "Male"}
        response = client.post("/predict", json=incomplete_data)
        assert response.status_code == 422


# -------- Batch Prediction Tests --------

class TestBatchPredictEndpoint:
    def test_batch_empty_list(self, client):
        """Should return 422 for empty customer list."""
        response = client.post("/predict/batch", json={"customers": []})
        assert response.status_code == 422


# -------- Model Info Tests --------

class TestModelInfoEndpoint:
    def test_model_info_endpoint_exists(self, client):
        """Model info endpoint should respond (200 or 503)."""
        response = client.get("/model/info")
        assert response.status_code in [200, 503]
