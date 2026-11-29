"""Pydantic models = input validation + JSON response shape."""
from pydantic import BaseModel, ConfigDict, Field


class IrisFeatures(BaseModel):
    """One flower measurement. All values are in centimetres and must be > 0."""

    model_config = ConfigDict(
        extra="forbid",  # reject unknown fields instead of silently ignoring them
        json_schema_extra={
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        },
    )

    sepal_length: float = Field(..., gt=0, le=10, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, le=10, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, le=10, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, le=10, description="Petal width in cm")


class PredictionResponse(BaseModel):
    predicted_class: str
    class_index: int
    probabilities: dict[str, float]


class BatchRequest(BaseModel):
    instances: list[IrisFeatures] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]
