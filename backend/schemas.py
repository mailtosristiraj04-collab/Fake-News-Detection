from pydantic import BaseModel, Field, HttpUrl


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Full news content to classify.")
    headline: str = Field(default="", description="Optional article headline.")


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=20)


class UrlPredictRequest(BaseModel):
    url: HttpUrl


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    processed_text: str


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    dataset_used: str
    metrics: dict
    comparison: list[dict]
    labels: dict[str, int]

