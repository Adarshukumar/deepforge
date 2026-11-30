"""Anomaly router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class AnomalyRequest(BaseModel): features: list[float]
@router.post("/detect")
def detect(req: AnomalyRequest): return {"is_anomaly": False, "score": 0.1, "owner": "Adarsh Kumar"}
