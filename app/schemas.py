"""Pydantic v2 request and response schemas for Predictify."""

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


def _validate_finite_vector(values: list[float]) -> list[float]:
    """Ensure a feature vector is non-empty and contains only finite numbers."""
    if not values:
        raise ValueError("features must contain at least one numeric value")
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"feature at index {idx} must be a finite number")
    return values


class HealthResponse(BaseModel):
    """Response schema for GET /health and GET /ready."""

    status: str = Field(..., examples=["ok"])
    model_version: str = Field(..., examples=["v2.0"])
    uptime_seconds: float = Field(default=0.0, ge=0.0)


class PredictRequest(BaseModel):
    """Request schema for POST /predict."""

    features: list[float] = Field(
        ...,
        min_length=1,
        description="Ordered numeric feature vector matching /model/info features.",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.05,
        le=0.95,
        description="Decision threshold applied to the positive class probability.",
    )

    @field_validator("features")
    @classmethod
    def check_finite_features(cls, value: list[float]) -> list[float]:
        return _validate_finite_vector(value)


class NamedPredictRequest(BaseModel):
    """Request schema for POST /predict/named using feature_name -> value pairs."""

    features: dict[str, float] = Field(
        ...,
        min_length=1,
        description="Mapping of feature names from /model/info to finite numeric values.",
    )
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)

    @field_validator("features")
    @classmethod
    def check_finite_mapping(cls, value: dict[str, float]) -> dict[str, float]:
        for name, num in value.items():
            if not math.isfinite(num):
                raise ValueError(f"feature '{name}' must be a finite number")
        return value


class PredictionItem(BaseModel):
    """Single prediction output."""

    label: str = Field(..., examples=["Low Risk"])
    probability: float = Field(..., ge=0.0, le=1.0, examples=[0.8732])
    positive_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_tier: str = Field(default="low", examples=["low", "medium", "high"])
    class_probabilities: dict[str, float] = Field(default_factory=dict)


class PredictResponse(PredictionItem):
    """Response schema for POST /predict and POST /predict/named."""

    model_version: str = Field(..., examples=["v2.0"])
    threshold: float = Field(default=0.5)
    latency_ms: float = Field(..., ge=0.0, examples=[4.12])


class BatchPredictRequest(BaseModel):
    """Request schema for POST /predict/batch."""

    rows: list[list[float]] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of feature vectors (1 to 500 rows).",
    )
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)

    @field_validator("rows")
    @classmethod
    def check_finite_rows(cls, rows: list[list[float]]) -> list[list[float]]:
        for row_idx, row in enumerate(rows):
            if not row:
                raise ValueError(f"row {row_idx} must contain at least one numeric value")
            for col_idx, val in enumerate(row):
                if not math.isfinite(val):
                    raise ValueError(
                        f"value at row {row_idx}, index {col_idx} must be a finite number"
                    )
        return rows


class BatchPredictResponse(BaseModel):
    """Response schema for POST /predict/batch."""

    predictions: list[PredictionItem]
    count: int = Field(..., ge=1)
    high_risk_count: int = Field(default=0, ge=0)
    avg_positive_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    model_version: str
    threshold: float = Field(default=0.5)
    latency_ms: float = Field(..., ge=0.0)


class SensitivityRequest(BaseModel):
    """Request schema for POST /model/sensitivity what-if feature sweep."""

    base_features: list[float] = Field(..., min_length=1)
    feature_name: str = Field(..., min_length=1)
    steps: int = Field(default=15, ge=5, le=50)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)

    @field_validator("base_features")
    @classmethod
    def check_finite_base(cls, value: list[float]) -> list[float]:
        return _validate_finite_vector(value)


class SensitivityPoint(BaseModel):
    """Single step on a feature sensitivity curve."""

    value: float
    positive_probability: float
    label: str


class SensitivityResponse(BaseModel):
    """Response schema for POST /model/sensitivity."""

    feature_name: str
    feature_label: str
    group: str
    min_value: float
    max_value: float
    points: list[SensitivityPoint]
    latency_ms: float


class ModelInfoResponse(BaseModel):
    """Response schema for GET /model/info."""

    model_version: str
    algorithm: str
    metrics: dict[str, Any]
    features: list[str]
    feature_specs: list[dict[str, Any]] = Field(default_factory=list)
    feature_importances: list[dict[str, Any]] = Field(default_factory=list)
    presets: dict[str, list[float]] = Field(default_factory=dict)
    classes: list[str]
    n_samples: int
    trained_at: str
