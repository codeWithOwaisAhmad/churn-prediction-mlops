"""
API Schemas
===========
Pydantic models for request/response validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class CustomerData(BaseModel):
    """Input schema for customer churn prediction."""

    Age: int = Field(..., ge=18, le=100, description="Customer age (18-100)")
    Gender: str = Field(..., description="Customer gender (Male/Female)")
    Location: str = Field(
        ...,
        description="Customer location (Houston, Los Angeles, Miami, Chicago, New York)"
    )
    Subscription_Length_Months: int = Field(
        ..., ge=1, le=100,
        description="Subscription length in months"
    )
    Monthly_Bill: float = Field(
        ..., ge=0,
        description="Monthly bill amount in USD"
    )
    Total_Usage_GB: float = Field(
        ..., ge=0,
        description="Total data usage in GB"
    )

    @field_validator("Gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        valid = ["Male", "Female"]
        if v not in valid:
            raise ValueError(f"Gender must be one of {valid}")
        return v

    @field_validator("Location")
    @classmethod
    def validate_location(cls, v: str) -> str:
        valid = ["Houston", "Los Angeles", "Miami", "Chicago", "New York"]
        if v not in valid:
            raise ValueError(f"Location must be one of {valid}")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Age": 35,
                    "Gender": "Male",
                    "Location": "Houston",
                    "Subscription_Length_Months": 12,
                    "Monthly_Bill": 65.50,
                    "Total_Usage_GB": 250.0,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Output schema for a single prediction."""

    churn: bool = Field(..., description="Whether the customer is predicted to churn")
    churn_probability: float = Field(
        ..., ge=0, le=1,
        description="Probability of churning (0-1)"
    )
    risk_level: str = Field(
        ...,
        description="Risk level: Low (<0.3), Medium (0.3-0.6), High (>0.6)"
    )


class BatchPredictionRequest(BaseModel):
    """Input schema for batch predictions."""

    customers: List[CustomerData] = Field(
        ..., min_length=1, max_length=1000,
        description="List of customers (max 1000)"
    )


class BatchPredictionResponse(BaseModel):
    """Output schema for batch predictions."""

    predictions: List[PredictionResponse]
    total: int = Field(..., description="Total number of predictions")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    model_loaded: bool = False
    version: str = "1.0.0"


class ModelInfoResponse(BaseModel):
    """Model metadata response."""

    model_name: str
    version: str
    features: List[str]
    n_features: int
    description: str
