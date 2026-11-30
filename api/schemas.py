"""API schemas. Owner: Adarsh Kumar."""
from pydantic import BaseModel
class PredictionItem(BaseModel): label: str; confidence: float
class PredictionResponse(BaseModel): predictions: list[PredictionItem]
class HealthResponse(BaseModel): status: str; model: str; owner: str
class TextRequest(BaseModel): text: str
class TextResponse(BaseModel): label: str; confidence: float
